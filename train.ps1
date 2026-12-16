<#
.SYNOPSIS
  Train an openWakeWord model on an Azure spot GPU VM, end to end.

.DESCRIPTION
  1. Deploys infra/main.bicep into -ResourceGroup: a storage account + "runs"
     container (stage outputs, so a run survives evictions) and a spot GPU VM
     whose NSG allows SSH only from this machine's public IP, with an
     auto-shutdown backstop. Tries each "size@region" in -Candidates until one
     deploys.
  2. Copies this repo (and -RealData, if given) to the VM over SSH with a
     temporary key pair, runs scripts/setup.sh, then scripts/pipeline.sh in the
     background, and polls it.
  3. If the VM is evicted, redeploys it (up to -MaxEvictions per candidate,
     then the next candidate); pipeline.sh resumes after the last finished stage.
  4. Downloads out/ (model, sha256, config, eval report) to .work/<run>/out
     and, with -Publish, creates the GitHub release named in bdh.release_tag.
  5. Always (finally) deletes every resource this invocation created - found by
     its own wakeword-run tag (plus its uniquely named OS disk, and only the
     deployment records it created; see infra/ownership.ps1) - and never the
     resource group, other runs' resources or anything released. -KeepInfra skips
     that, for debugging only, and saves the run's tag in .work/.runstate.json
     for the next run or -Teardown.

  The run id (stage outputs in blob and on the VM) is a hash of the config, its
  held-out manifest, scripts/ and infra/ and the input zips (scripts/run_plan.py),
  so a changed input never resumes from stale clips, features or models.

  Requires: PowerShell 7.4+, Python 3 with PyYAML, az (logged in), gh (for
  -Publish), OpenSSH client, tar.

.EXAMPLE
  ./train.ps1 -Config configs/hey_juniper.yaml -Smoke -KeepInfra   # test the pipeline (~30 min)
  ./train.ps1 -Config configs/hey_juniper.yaml -Publish            # real run + GitHub release
  ./train.ps1 -Config configs/hey_juniper.yaml -RealData .\voice-dataset.zip -Publish
#>
[CmdletBinding()]
param(
    [string] $Config,
    [string] $Subscription = "9e09ebcd-8a09-4696-86c5-6385299f1113",
    [string] $ResourceGroup = "agoragw-cms-dev-rg",
    [string] $StorageLocation = "westus2",
    # "size@region", in order of preference. Spot only: these families have no regular quota.
    [string[]] $Candidates = @(
        "Standard_NC40ads_H100_v5@westus2",
        "Standard_NC40ads_H100_v5@westus3",
        "Standard_NC40ads_H100_v5@eastus",
        "Standard_NC40ads_H100_v5@southcentralus",
        "Standard_NC24ads_A100_v4@westus3",
        "Standard_NC24ads_A100_v4@southcentralus",
        "Standard_NV36ads_A10_v5@westus2",
        "Standard_NC8as_T4_v3@westus2"
    ),
    [int] $MaxEvictions = 3,
    [double] $MaxVmHours = 4.0,
    [string] $Repo = "blackdiamondhub/bdh-wakeword",
    # A dataset zip from the voice app ("Download dataset"): positive/ negative/ unlabelled/ + metadata.jsonl.
    [string] $RealData,
    # Extra synthetic clips (positive/ negative/ WAVs, e.g. scripts/gen_azure_tts.py's azure_tts.zip),
    # used by the config's arms with "extra: true".
    [string] $ExtraClips,
    [switch] $Smoke,
    [switch] $Publish,
    [switch] $KeepInfra,
    # Only delete the wakeword resources (e.g. after -KeepInfra).
    [switch] $Teardown
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$PSNativeCommandUseErrorActionPreference = $false
$User = "azureuser"
$Tag = "wakeword-training"

$root = $PSScriptRoot
if (-not $Config) {
    if (-not $Teardown) { throw "-Config is required" }
    $Config = Get-ChildItem (Join-Path $root "configs") -Filter *.yaml | Select-Object -First 1 -ExpandProperty FullName
}
$cfgPath = (Resolve-Path $Config).Path
$cfgRel = [IO.Path]::GetRelativePath($root, $cfgPath).Replace("\", "/")
. (Join-Path $root "infra\ownership.ps1")
# The first interpreter that really runs and has PyYAML (Windows' "python" may be a Store stub).
$python = @("python3", "python", "py") | Where-Object {
    (Get-Command $_ -CommandType Application -ErrorAction SilentlyContinue) -and
    $(& $_ -c "import yaml" 2>$null; -not $LASTEXITCODE)
} | Select-Object -First 1
if (-not $python) { throw "Python 3 (with PyYAML) is required" }
$planArgs = @("info", $cfgPath)
if ($Smoke) { $planArgs += "--smoke" }
if ($RealData) { $RealData = (Resolve-Path $RealData).Path; $planArgs += "--real", $RealData }
if ($ExtraClips) { $ExtraClips = (Resolve-Path $ExtraClips).Path; $planArgs += "--extra", $ExtraClips }
$planJson = & $python (Join-Path $root "scripts\run_plan.py") @planArgs
if ($LASTEXITCODE) { throw "scripts/run_plan.py failed on $cfgRel" }
$plan = $planJson | ConvertFrom-Json
$model = $plan.model_name
$releaseTag = $plan.release_tag
$runId = $plan.run_id
if ($Smoke -and $Publish) { throw "-Smoke models are useless; not publishing" }
if ($Publish) {
    if ($plan.publishable) { throw "-Publish refused: $($plan.publishable)" }
    gh release view $releaseTag -R $Repo --json tagName 2>$null | Out-Null
    if (-not $LASTEXITCODE) { throw "-Publish refused: release $releaseTag already exists; give the new model a new bdh.release_tag" }
}
$work = Join-Path $root ".work\$runId"
New-Item -ItemType Directory -Force $work | Out-Null
# Temporary SSH key pair in a temp dir, deleted in finally (kept, and reused by the
# next run, only with -KeepInfra: an existing VM keeps the key it was made with).
$keyDirFile = Join-Path $root ".work\.keydir"
# This invocation's ownership record: run tag, OS disk name, deployment records,
# subscription and resource group (infra/ownership.ps1). Saved before the first deploy
# and kept until a cleanup confirms nothing of the run is left. A record from a
# -KeepInfra run is reused (this run then owns, and deletes, those resources); any other
# record means an earlier cleanup did not finish, and only -Teardown may proceed.
$stateFile = Join-Path $root ".work\.runstate.json"
$state = Read-RunState $stateFile
if ($Teardown -and -not $state) { throw "-Teardown: no $stateFile; nothing recorded to tear down (check the subscription by hand)" }
if ($state -and -not $Teardown -and -not $state.keptInfra) {
    throw "an earlier run's cleanup was not confirmed ($stateFile, run tag $($state.runTag)); run ./train.ps1 -Teardown first"
}
if ($state) {
    if ($state.subscription -ne $Subscription -or $state.resourceGroup -ne $ResourceGroup) {
        Write-Host "using the recorded subscription/resource group: $($state.subscription) / $($state.resourceGroup)"
    }
    $Subscription = $state.subscription
    $ResourceGroup = $state.resourceGroup
}
$suffix = [guid]::NewGuid().ToString("N").Substring(0, 8)
$runTag = if ($state) { $state.runTag } else { "$runId-$suffix" }
$osDisk = if ($state) { $state.osDisk } else { "wakeword-vm-osdisk-$suffix" }
$deployments = [System.Collections.Generic.List[string]]::new()
if ($state) { foreach ($d in @($state.deployments)) { if ($d) { $deployments.Add($d) } } }
$tmp = if (Test-Path $keyDirFile) { (Get-Content $keyDirFile -Raw).Trim() } else { "" }
if (-not $tmp -or -not (Test-Path (Join-Path $tmp "id_ed25519"))) {
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("bdh-wakeword-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
}
New-Item -ItemType Directory -Force $tmp | Out-Null
$key = Join-Path $tmp "id_ed25519"
$knownHosts = Join-Path $tmp "known_hosts"
$sshOpts = @("-i", $key, "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=$knownHosts",
    "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4", "-o", "LogLevel=ERROR")

function Log($msg) { Write-Host ("{0:HH:mm:ss} {1}" -f (Get-Date), $msg) }
function AzCli {
    # az with the subscription; returns stdout, throws with the first error line on failure.
    $out = az @args --subscription $Subscription --only-show-errors 2>&1
    $rc = $LASTEXITCODE
    $text = ($out | ForEach-Object { "$_" }) -join "`n"
    if ($text -match "AADSTS50078|AADSTS50076|AADSTS70043|interaction_required|az login") {
        throw "STOP: Azure CLI sign-in expired or needs MFA; run 'az login' and retry. ($(($text -split "`n")[0]))"
    }
    if ($rc) { throw "az $($args[0..2] -join ' ') failed: $(($text -split "`n" | Where-Object { $_ -match '\S' } | Select-Object -First 3) -join ' ')" }
    return ($out | Where-Object { $_ -isnot [System.Management.Automation.ErrorRecord] })
}
function Ssh($ip) { ssh.exe @sshOpts "$User@$ip" @args }
function VmState {
    # (JMESPath filters are mangled by az's cmd wrapper on Windows, so filter here.)
    $v = az vm get-instance-view -g $ResourceGroup -n wakeword-vm --subscription $Subscription -o json 2>$null
    if ($LASTEXITCODE) { return "" }
    return "$(($v | ConvertFrom-Json).instanceView.statuses.code | Where-Object { $_ -like 'PowerState*' } | Select-Object -First 1)"
}

function Save-State {
    Save-RunState $stateFile @{ runTag = $runTag; osDisk = $osDisk; runId = $runId; subscription = $Subscription
        resourceGroup = $ResourceGroup; deployments = @($deployments); keptInfra = [bool]($KeepInfra -and -not $Teardown) }
}
function Remove-Training([switch] $Storage) {
    # Delete what this invocation's deployments created (Select-RunResources: its run tag,
    # or its exact OS disk name), and with -Storage also its storage account (the real hub
    # audio and features) and deployment records. Never the resource group or anything
    # else. Returns Invoke-RunCleanup's result: Clean only if a fresh listing finds nothing.
    Log ("teardown: deleting this run's resources ($runTag)" + ($(if ($Storage) { " including storage" } else { " (keeping storage)" })))
    $r = Invoke-RunCleanup -State @{ runTag = $runTag; osDisk = $osDisk; deployments = @($deployments) } `
        -KeepStorage:(-not $Storage) -Log { param($m) Log $m } `
        -ListResources { AzCli resource list -g $ResourceGroup -o json | ConvertFrom-Json } `
        -DeleteIds { param($ids) $null = AzCli resource delete --ids @ids -o none } `
        -ListDeployments { AzCli deployment group list -g $ResourceGroup -o json | ConvertFrom-Json | ForEach-Object name } `
        -DeleteDeployment { param($d) $null = AzCli deployment group delete -g $ResourceGroup -n $d }
    foreach ($e in $r.Errors) { Log "  error: $e" }
    foreach ($n in $r.Remaining) { Log "  WARNING: still present: $n" }
    return $r
}

$vmSeconds = 0.0
$ok = $false
$evictionsTotal = 0
$used = $null
try {
    $null = AzCli account show -o none
    if ($Teardown) { return }
    $foreign = Select-ForeignTraining (AzCli resource list -g $ResourceGroup -o json | ConvertFrom-Json) $runTag
    if ($foreign) {
        $runTag = $null   # nothing to tear down in finally: none of it is ours
        throw "another run's training resources exist ($(($foreign | ForEach-Object name) -join ', ')); not deploying over them"
    }
    Save-State   # before anything exists, so even a crash mid-deploy leaves a record for -Teardown
    $myIp = (Invoke-RestMethod https://api.ipify.org).Trim()
    if (-not (Test-Path $key)) {
        # 'Standard' so the empty passphrase reaches ssh-keygen (Windows mode drops it and it prompts).
        & { $PSNativeCommandArgumentPassing = "Standard"; ssh-keygen -q -t ed25519 -N "" -C "bdh-wakeword" -f $key | Out-Null }
        if (-not (Test-Path $key)) { throw "ssh-keygen failed" }
    }
    $pub = (Get-Content "$key.pub" -Raw).Trim()
    $bicep = Join-Path $root "infra\main.bicep"
    $bicepParams = Join-Path $root "infra\main.bicepparam"
    $sasUrl = $null

    $ci = 0
    $evictions = 0
    while ($ci -lt $Candidates.Count -and -not $ok) {
        $left = $MaxVmHours - $vmSeconds / 3600
        if ($left -le 0.1) { throw "VM time budget of $MaxVmHours h used up" }
        $size, $region = $Candidates[$ci] -split "@"
        $nv = $size -like "Standard_NV*"
        $img = if ($nv) { @("Canonical", "0001-com-ubuntu-server-jammy", "22_04-lts-gen2") } else { @("microsoft-dsvm", "ubuntu-hpc", "2204") }
        $deployment = "wakeword-" + (Get-Date).ToUniversalTime().ToString("yyyyMMddHHmmss")
        Log "deploying spot $size in $region ($deployment)"
        $deployments.Add($deployment)
        Save-State
        $started = Get-Date
        try {
            $outputs = AzCli deployment group create -g $ResourceGroup -n $deployment `
                --template-file $bicep --parameters $bicepParams `
                --parameters location=$region storageLocation=$StorageLocation vmSize=$size `
                imagePublisher=$($img[0]) imageOffer=$($img[1]) imageSku=$($img[2]) `
                installGridDriver=$($nv.ToString().ToLower()) `
                "sshPublicKey=$pub" "allowedSshSource=$myIp/32" "runTag=$runTag" "osDiskName=$osDisk" `
                shutdownAfterMinutes=$([int][Math]::Ceiling(($left + 0.25) * 60)) `
                --query properties.outputs -o json | ConvertFrom-Json
        }
        catch {
            if ("$_" -like "STOP:*") { throw }
            Log "  deploy failed: $("$_".Substring(0, [Math]::Min(400, "$_".Length)))"
            $vmSeconds += ((Get-Date) - $started).TotalSeconds
            $null = Remove-Training
            $ci++; $evictions = 0
            continue
        }
        $used = "$size@$region"
        $ip = $outputs.publicIpAddress.value
        $account = $outputs.storageAccountName.value
        if (-not $sasUrl) {
            $accountKey = AzCli storage account keys list -g $ResourceGroup -n $account --query "[0].value" -o tsv
            $expiry = (Get-Date).ToUniversalTime().AddHours($MaxVmHours + 4).ToString("yyyy-MM-ddTHH:mmZ")
            $sas = AzCli storage container generate-sas --account-name $account --account-key $accountKey -n runs `
                --permissions racwdl --expiry $expiry --https-only -o tsv
            $sasUrl = "https://$account.blob.core.windows.net/runs?$sas"
            Remove-Variable accountKey, sas
        }
        Log "VM up at $ip (auto-shutdown $($outputs.shutdownTimeUtc.value) UTC); waiting for SSH"
        Remove-Item $knownHosts -ErrorAction SilentlyContinue
        for ($i = 0; $i -lt 40; $i++) {
            Ssh $ip "true" 2>$null
            if (-not $LASTEXITCODE) { break }
            Start-Sleep 15
        }

        $evicted = $false
        try {
            Ssh $ip "rm -rf ~/bdh && mkdir -p ~/bdh ~/runs/$runId"
            Push-Location $root
            try {
                git ls-files -co --exclude-standard | Where-Object { $_ -notlike ".work/*" } | tar -cf - -T - |
                    ssh.exe @sshOpts "$User@$ip" "tar -xf - -C ~/bdh && find ~/bdh -type f \( -name '*.sh' -o -name '*.py' -o -name '*.yaml' \) -exec sed -i 's/\r$//' {} +"
            }
            finally { Pop-Location }
            if ($LASTEXITCODE) { throw "copying the repo failed" }
            $sasUrl | ssh.exe @sshOpts "$User@$ip" "umask 077; tr -d '\r\n' > ~/.bdh_sas"
            $realEnv = ""
            if ($RealData) {
                scp @sshOpts $RealData "${User}@${ip}:real.zip"
                if ($LASTEXITCODE) { throw "copying the real-recordings zip failed" }
                $realEnv = "BDH_REAL=`$HOME/real.zip"
            }
            if ($ExtraClips) {
                scp @sshOpts $ExtraClips "${User}@${ip}:extra.zip"
                if ($LASTEXITCODE) { throw "copying the extra-clips zip failed" }
                $realEnv += " BDH_EXTRA=`$HOME/extra.zip"
            }
            Log "running setup.sh"
            Ssh $ip "bash ~/bdh/scripts/setup.sh > ~/setup.log 2>&1; rc=`$?; tail -n 4 ~/setup.log; exit `$rc"
            if ($LASTEXITCODE) { throw "setup.sh failed" }
            $smokeEnv = if ($Smoke) { "BDH_SMOKE=1" } else { "" }
            Ssh $ip "cd ~; $smokeEnv $realEnv BDH_RUN=$runId setsid nohup bash ~/bdh/scripts/pipeline.sh ~/bdh/$cfgRel > ~/runs/$runId/pipeline.log 2>&1 < /dev/null & echo `$! > ~/runs/$runId/pipeline.pid; echo pipeline started"
            $last = ""
            while ($true) {
                Start-Sleep 60
                if (($vmSeconds + ((Get-Date) - $started).TotalSeconds) / 3600 -ge $MaxVmHours) { throw "VM time budget of $MaxVmHours h used up" }
                $st = @(Ssh $ip "tail -n 1 ~/runs/$runId/status.log 2>/dev/null; kill -0 `$(cat ~/runs/$runId/pipeline.pid) 2>/dev/null && echo RUNNING || echo STOPPED" 2>$null)
                if ($LASTEXITCODE) {
                    if ((VmState) -notmatch "running") { $evicted = $true; break }
                    continue
                }
                $line = $st[0]
                if ($line -ne $last) { Log "  $line"; $last = $line }
                if ($line -match "PIPELINE DONE") { break }
                if ($st -contains "STOPPED") {
                    Ssh $ip "tail -n 60 ~/runs/$runId/pipeline.log"
                    throw "pipeline.sh stopped without finishing (log above); a re-run resumes after the last finished stage"
                }
            }
            if (-not $evicted) {
                $dest = Join-Path $work "out"
                Remove-Item -Recurse -Force $dest -ErrorAction SilentlyContinue
                New-Item -ItemType Directory -Force $dest | Out-Null
                scp @sshOpts -q -r "${User}@${ip}:runs/$runId/out/*" $dest
                if ($LASTEXITCODE) { throw "downloading outputs failed" }
                Log "outputs in $dest"
                $ok = $true
            }
        }
        catch {
            if ("$_" -like "*budget*") { throw }
            if ((VmState) -notmatch "running") { $evicted = $true; Log "  ($_)" } else { throw }
        }
        finally {
            $vmSeconds += ((Get-Date) - $started).TotalSeconds
        }
        if ($evicted) {
            $evictions++; $evictionsTotal++
            Log "VM evicted ($evictions on $size@$region)"
            $null = Remove-Training
            if ($evictions -ge $MaxEvictions) { $ci++; $evictions = 0 }
        }
    }
    if (-not $ok) { throw "no candidate VM could finish the pipeline" }

    if ($Publish) {
        $dest = Join-Path $work "out"
        & $python (Join-Path $root "scripts\run_plan.py") check-out $cfgPath $dest
        if ($LASTEXITCODE) { throw "-Publish refused: the downloaded outputs are not one publishable model" }
        $files = Get-ChildItem $dest -File | Where-Object { $_.Extension -in ".onnx", ".sha256", ".yaml", ".md", ".json", ".log" } | ForEach-Object FullName
        Log "publishing release $releaseTag"
        gh release create $releaseTag -R $Repo --target main --title $releaseTag --notes-file (Join-Path $dest "report.md") @files
        if ($LASTEXITCODE) { throw "gh release create failed" }
    }
}
finally {
    $cleanupFailed = $false
    # No record saved means nothing was deployed (Save-State runs before the first deploy).
    if (-not $runTag -or -not (Test-Path $stateFile)) { }
    elseif ($KeepInfra -and -not $Teardown) {
        Set-Content $keyDirFile $tmp
        Save-State
        Log "-KeepInfra: NOT deleting the VM/storage (auto-shutdown is the only backstop). Delete with: ./train.ps1 -Teardown"
    }
    else {
        $r = $null
        try { $r = Remove-Training -Storage } catch { Log "teardown error: $_" }
        if (Complete-RunState $stateFile $r) {
            Log "teardown confirmed: nothing of run $runTag is left"
        }
        else {
            $cleanupFailed = $true
            Log "TEARDOWN NOT CONFIRMED: kept $stateFile; retry with ./train.ps1 -Teardown"
        }
    }
    if (-not $KeepInfra) { Remove-Item -Recurse -Force $tmp, $keyDirFile -ErrorAction SilentlyContinue }
    Log ("VM: {0}; VM time {1:N2} h; evictions {2}" -f ($used ?? "none"), ($vmSeconds / 3600), $evictionsTotal)
    Log "resources still tagged purpose=$Tag in the subscription:"
    az resource list --subscription $Subscription --tag purpose=$Tag --query "[].{name:name, type:type}" -o table
    if ($cleanupFailed) { throw "teardown not confirmed; run ./train.ps1 -Teardown" }
}
