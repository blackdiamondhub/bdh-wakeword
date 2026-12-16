# Which Azure resources and deployments belong to one train.ps1 invocation.
# Dot-sourced by train.ps1; pure functions over `az resource list` output, so
# tests/ownership.Tests.ps1 can check them against mocked records without Azure.
#
# Every resource main.bicep creates carries purpose=wakeword-training and
# wakeword-run=<run tag>, a tag unique to the invocation (kept across evictions,
# and in .work/.runstate.json; see below).
# The VM's managed OS disk cannot be tagged by the template, so it gets a name
# unique to the invocation instead (wakeword-vm-osdisk-<id>), and only that exact
# disk is deleted.
#
# The run's ownership record (run tag, OS disk, deployments, subscription and
# resource group) is saved to .work/.runstate.json BEFORE anything is deployed and
# kept until a cleanup has confirmed that none of it is left, so a run that was
# interrupted, lost its sign-in or failed to delete something (e.g. the storage
# account holding the real hub audio) can be finished with ./train.ps1 -Teardown.

$TrainingPurpose = "wakeword-training"
$RunTagName = "wakeword-run"

function Get-TagValue($Resource, [string] $Name) {
    $tags = $Resource.tags
    if ($null -eq $tags) { return $null }
    if ($tags -is [System.Collections.IDictionary]) { return $tags[$Name] }
    $p = $tags.PSObject.Properties[$Name]
    if ($p) { return $p.Value } else { return $null }
}

function Select-RunResources($All, [string] $RunTag, [string] $OsDiskName) {
    # Resources this invocation owns: tagged with its run tag (and the training purpose,
    # and named like main.bicep names them), plus its exact OS disk.
    if (-not $RunTag) { throw "Select-RunResources: no run tag" }
    @($All | Where-Object {
            $named = $_.name -like "wakeword*" -or $_.name -like "shutdown-computevm-wakeword*"
            $tagged = (Get-TagValue $_ "purpose") -eq $TrainingPurpose -and (Get-TagValue $_ $RunTagName) -ceq $RunTag
            $disk = $OsDiskName -and $_.type -eq "Microsoft.Compute/disks" -and $_.name -ceq $OsDiskName
            ($named -and $tagged) -or $disk
        })
}

function Select-ForeignTraining($All, [string] $RunTag) {
    # Training resources that belong to some other run (or to none): a new run must not
    # deploy over them, since main.bicep uses fixed names.
    @($All | Where-Object {
            (Get-TagValue $_ "purpose") -eq $TrainingPurpose -and (Get-TagValue $_ $RunTagName) -cne $RunTag
        })
}

function Select-RunDeployments([string[]] $Existing, [string[]] $Created) {
    # Only the deployment records this invocation created.
    @($Existing | Where-Object { $_ -and $_ -cin $Created })
}

$CleanupOrder = @("Microsoft.Compute/virtualMachines", "Microsoft.DevTestLab/schedules", "Microsoft.Compute/disks",
    "Microsoft.Network/networkInterfaces", "Microsoft.Network/publicIPAddresses",
    "Microsoft.Network/virtualNetworks", "Microsoft.Network/networkSecurityGroups",
    "Microsoft.Storage/storageAccounts")

function Save-RunState([string] $Path, $State) {
    # Write-then-rename, so a crash never leaves a half-written record.
    $dir = Split-Path $Path
    if ($dir) { New-Item -ItemType Directory -Force $dir | Out-Null }
    $tmp = "$Path.tmp"
    [pscustomobject]@{
        runTag = $State.runTag; osDisk = $State.osDisk; runId = $State.runId
        subscription = $State.subscription; resourceGroup = $State.resourceGroup
        deployments = @($State.deployments | Where-Object { $_ }); keptInfra = [bool]$State.keptInfra
        saved = (Get-Date).ToUniversalTime().ToString("o")
    } | ConvertTo-Json | Set-Content -Path $tmp -Encoding utf8
    Move-Item -Force $tmp $Path
}

function Read-RunState([string] $Path) {
    if (-not (Test-Path $Path)) { return $null }
    $s = Get-Content $Path -Raw | ConvertFrom-Json
    foreach ($k in "runTag", "subscription", "resourceGroup") {
        if (-not $s.$k) { throw "$Path has no $k; delete leftovers by hand" }
    }
    return $s
}

function Invoke-RunCleanup {
    # Delete the run's resources (all of them, or all but storage with -KeepStorage, between
    # spot evictions) and, unless -KeepStorage, its deployment records; then list again and
    # report what is left. Clean is $true only when that second listing finds nothing of the
    # run's: a failed listing or delete is never taken as success. Pure apart from the
    # scriptblocks, so tests can drive it with mocks.
    param(
        $State,
        [scriptblock] $ListResources,     # -> resource records (id, name, type, tags)
        [scriptblock] $DeleteIds,         # param($ids); throws on failure
        [scriptblock] $ListDeployments,   # -> deployment names
        [scriptblock] $DeleteDeployment,  # param($name); throws on failure
        [switch] $KeepStorage,
        [int] $Tries = 3,
        [scriptblock] $Log = { param($m) Write-Host $m },
        [scriptblock] $Sleep = { param($s) Start-Sleep $s }
    )
    $errors = [System.Collections.Generic.List[string]]::new()
    $types = if ($KeepStorage) { $CleanupOrder | Where-Object { $_ -ne "Microsoft.Storage/storageAccounts" } } else { $CleanupOrder }
    try { $mine = @(Select-RunResources (& $ListResources) $State.runTag $State.osDisk) }
    catch { return [pscustomobject]@{ Clean = $false; Remaining = @("(listing failed: $_)"); Errors = @("$_") } }
    foreach ($type in $types) {
        $ids = @($mine | Where-Object type -eq $type | ForEach-Object id)
        if (-not $ids) { continue }
        & $Log "  deleting $($ids.Count) x $type"
        for ($try = 1; $try -le $Tries; $try++) {
            try { & $DeleteIds $ids; break }
            catch {
                if ($try -eq $Tries) { $errors.Add("$type`: $_") } else { & $Sleep 20 }
            }
        }
    }
    $leftDeps = @()
    if (-not $KeepStorage) {
        try {
            foreach ($d in (Select-RunDeployments @(& $ListDeployments) @($State.deployments))) {
                try { & $DeleteDeployment $d } catch { $errors.Add("deployment $d`: $_") }
            }
            $leftDeps = @(Select-RunDeployments @(& $ListDeployments) @($State.deployments))
        }
        catch { $leftDeps = @("(deployment listing failed: $_)"); $errors.Add("$_") }
    }
    try {
        $left = @(Select-RunResources (& $ListResources) $State.runTag $State.osDisk |
                Where-Object { $_.type -ne "Microsoft.Compute/virtualMachines/extensions" -and
                    -not ($KeepStorage -and $_.type -eq "Microsoft.Storage/storageAccounts") })
        $remaining = @($left | ForEach-Object name) + @($leftDeps | ForEach-Object { "deployment $_" })
    }
    catch { $remaining = @("(listing failed: $_)"); $errors.Add("$_") }
    [pscustomobject]@{ Clean = ($remaining.Count -eq 0); Remaining = $remaining; Errors = @($errors) }
}

function Complete-RunState([string] $Path, $Result) {
    # After a full cleanup: forget the run only if the cleanup confirmed nothing is left.
    if ($Result -and $Result.Clean) { Remove-Item $Path -ErrorAction SilentlyContinue; return $true }
    return $false
}
