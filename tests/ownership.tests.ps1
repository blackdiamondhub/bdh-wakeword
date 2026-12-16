# Teardown selects only this invocation's resources and deployments (infra/ownership.ps1).
# Plain asserts, no Pester: pwsh -File tests/ownership.tests.ps1 (exit 1 on failure).
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "..\infra\ownership.ps1")
$failed = 0
function Check([string] $Name, [bool] $Ok) {
    if ($Ok) { Write-Host "ok   $Name" } else { Write-Host "FAIL $Name"; $script:failed++ }
}
function New-Rec($name, $type, $tags) { [pscustomobject]@{ id = "/x/$name"; name = $name; type = $type; tags = $tags } }

$me = "hey_juniper-abc123def456-1a2b3c4d"
$other = "hey_juniper-abc123def456-99999999"
$mine = @{ purpose = "wakeword-training"; "wakeword-run" = $me }
$theirs = @{ purpose = "wakeword-training"; "wakeword-run" = $other }
$all = @(
    New-Rec "wakeword-vm" "Microsoft.Compute/virtualMachines" $mine
    New-Rec "wakeword-westus2-nic" "Microsoft.Network/networkInterfaces" $mine
    New-Rec "wakewordabc" "Microsoft.Storage/storageAccounts" $mine
    New-Rec "shutdown-computevm-wakeword-vm" "Microsoft.DevTestLab/schedules" $mine
    New-Rec "wakeword-vm-osdisk-1a2b3c4d" "Microsoft.Compute/disks" $null                    # my OS disk, untagged
    New-Rec "wakeword-vm-osdisk-99999999" "Microsoft.Compute/disks" $null                    # another run's OS disk
    New-Rec "wakeword-vm-osdisk" "Microsoft.Compute/disks" $null                             # legacy name
    New-Rec "wakeword-data" "Microsoft.Compute/disks" @{ purpose = "wakeword-training" }     # adjacent, no run tag
    New-Rec "wakeword-westus3-ip" "Microsoft.Network/publicIPAddresses" $theirs              # another run
    New-Rec "wakeword-models" "Microsoft.Storage/storageAccounts" @{ project = "bdh-wakeword" } # released models
    New-Rec "wakeword-vm2" "Microsoft.Compute/virtualMachines" @{ purpose = "wakeword-training"; "wakeword-run" = $me.ToUpper() }
    New-Rec "cms-vm" "Microsoft.Compute/virtualMachines" $mine                               # not a wakeword name
)
$sel = @(Select-RunResources $all $me "wakeword-vm-osdisk-1a2b3c4d" | ForEach-Object name | Sort-Object)
$want = @("shutdown-computevm-wakeword-vm", "wakeword-vm", "wakeword-vm-osdisk-1a2b3c4d", "wakeword-westus2-nic", "wakewordabc")
Check "selects exactly this run's resources and OS disk" (($sel -join ",") -eq ($want -join ","))

$sel = @(Select-RunResources $all $me $null | ForEach-Object name)
Check "no OS disk without its exact name" (-not ($sel | Where-Object { $_ -like "*osdisk*" }))

$threw = $false
try { Select-RunResources $all "" "wakeword-vm-osdisk" | Out-Null } catch { $threw = $true }
Check "no run tag -> refuses" $threw

# PSCustomObject tags, as ConvertFrom-Json gives them.
$json = @(New-Rec "wakeword-vm" "Microsoft.Compute/virtualMachines" ([pscustomobject]$mine)) | ConvertTo-Json -Depth 4 | ConvertFrom-Json
Check "json tags" (@(Select-RunResources @($json) $me $null).Count -eq 1)

$foreign = @(Select-ForeignTraining $all $me | ForEach-Object name | Sort-Object)
Check "foreign: other run, untagged-run and case-different tags" (($foreign -join ",") -eq "wakeword-data,wakeword-vm2,wakeword-westus3-ip")
Check "foreign: none when only mine" (@(Select-ForeignTraining @($all | Where-Object { (Get-TagValue $_ "wakeword-run") -ceq $me }) $me).Count -eq 0)

$deps = @("wakeword-20261216040000", "wakeword-20261216050000", "agora-cms", "wakeword-20261215000000")
$sel = @(Select-RunDeployments $deps @("wakeword-20261216040000", "wakeword-20261216050000"))
Check "only this invocation's deployments" (($sel -join ",") -eq "wakeword-20261216040000,wakeword-20261216050000")
Check "no deployments when none created" (@(Select-RunDeployments $deps @()).Count -eq 0)

# --- Cleanup and the saved run record (mock Azure) ---------------------------------------
function New-FakeAzure($records, [string[]] $deployments) {
    $az = [pscustomobject]@{ Records = [System.Collections.Generic.List[object]]::new(@($records))
        Deployments = [System.Collections.Generic.List[string]]::new([string[]]@($deployments))
        FailTypes = @(); FailList = $false; Deleted = [System.Collections.Generic.List[string]]::new() }
    $az
}
function Invoke-Fake($az, $state, [switch] $KeepStorage) {
    Invoke-RunCleanup -State $state -KeepStorage:$KeepStorage -Tries 2 -Log { param($m) } -Sleep { param($s) } `
        -ListResources { if ($az.FailList) { throw "AADSTS50078 sign-in expired" }; @($az.Records) }.GetNewClosure() `
        -DeleteIds {
        param($ids)
        foreach ($id in $ids) {
            $r = $az.Records | Where-Object id -eq $id
            if ($r.type -in $az.FailTypes) { throw "Conflict: $($r.name) is busy" }
            [void]$az.Records.Remove($r); $az.Deleted.Add($r.name)
            foreach ($c in @($az.Records | Where-Object { $_.id -like "$id/*" })) { [void]$az.Records.Remove($c) }  # VM extensions go with the VM
        }
    }.GetNewClosure() `
        -ListDeployments { @($az.Deployments) }.GetNewClosure() `
        -DeleteDeployment { param($d) [void]$az.Deployments.Remove($d) }.GetNewClosure()
}
$runRecs = @(
    New-Rec "wakeword-vm" "Microsoft.Compute/virtualMachines" $mine
    New-Rec "wakeword-vm/ext" "Microsoft.Compute/virtualMachines/extensions" $mine
    New-Rec "wakeword-vm-osdisk-1a2b3c4d" "Microsoft.Compute/disks" $null
    New-Rec "wakeword-westus2-nic" "Microsoft.Network/networkInterfaces" $mine
    New-Rec "wakeword-westus2-ip" "Microsoft.Network/publicIPAddresses" $mine
    New-Rec "wakewordabc" "Microsoft.Storage/storageAccounts" $mine        # holds the real hub audio
)
$bystanders = @(
    New-Rec "wakeword-westus3-ip" "Microsoft.Network/publicIPAddresses" $theirs
    New-Rec "wakeword-models" "Microsoft.Storage/storageAccounts" @{ project = "bdh-wakeword" }
)
$state = @{ runTag = $me; osDisk = "wakeword-vm-osdisk-1a2b3c4d"; runId = "hey_juniper-abc123def456"
    subscription = "sub-1"; resourceGroup = "rg-1"; deployments = @("wakeword-20261216040000"); keptInfra = $false }
$stateFile = Join-Path ([IO.Path]::GetTempPath()) ("ww-state-" + [guid]::NewGuid().ToString("N") + ".json")
Save-RunState $stateFile $state
$back = Read-RunState $stateFile
Check "state round-trips run tag, subscription, RG, deployments" ($back.runTag -ceq $me -and $back.subscription -eq "sub-1" -and
    $back.resourceGroup -eq "rg-1" -and (@($back.deployments) -join ",") -eq "wakeword-20261216040000" -and -not $back.keptInfra)
$bad = "$stateFile.bad"; '{"runTag": "x"}' | Set-Content $bad
$threw = $false; try { Read-RunState $bad | Out-Null } catch { $threw = $true }
Check "state without subscription/RG is refused" $threw
Remove-Item $bad

# 1. Failed cleanup: the storage account (with the private audio) will not delete.
$az = New-FakeAzure ($runRecs + $bystanders) @("wakeword-20261216040000", "agora-cms")
$az.FailTypes = @("Microsoft.Storage/storageAccounts")
$r = Invoke-Fake $az $state
Check "failed cleanup is not clean" (-not $r.Clean)
Check "failed cleanup names the storage account" ((@($r.Remaining) -join ",") -eq "wakewordabc")
Check "failed cleanup reports the error" ((@($r.Errors) -join " ") -match "wakewordabc is busy")
Check "failed cleanup keeps the state file" (-not (Complete-RunState $stateFile $r) -and (Test-Path $stateFile))
Check "the rest of the run was deleted" (-not ($az.Records | Where-Object { $_.name -in "wakeword-vm", "wakeword-vm-osdisk-1a2b3c4d", "wakeword-westus2-nic", "wakeword-westus2-ip" }))
Check "own deployment deleted, others kept" ((@($az.Deployments) -join ",") -eq "agora-cms")

# 2. Retry (./train.ps1 -Teardown) from the saved record: now it deletes.
$az.FailTypes = @()
$r = Invoke-Fake $az (Read-RunState $stateFile)
Check "retry is clean" ($r.Clean -and @($r.Remaining).Count -eq 0)
Check "retry deleted the storage account (no private audio left)" ($az.Deleted -contains "wakewordabc" -and -not ($az.Records | Where-Object type -eq "Microsoft.Storage/storageAccounts" | Where-Object name -eq "wakewordabc"))
Check "retry removes the state file" ((Complete-RunState $stateFile $r) -and -not (Test-Path $stateFile))
Check "bystanders untouched" ((@($az.Records | ForEach-Object name | Sort-Object) -join ",") -eq "wakeword-models,wakeword-westus3-ip")

# 3. A listing that fails (sign-in expired) is never taken as clean.
Save-RunState $stateFile $state
$az = New-FakeAzure ($runRecs + $bystanders) @("wakeword-20261216040000")
$az.FailList = $true
$r = Invoke-Fake $az $state
Check "failed listing is not clean and keeps the state" (-not $r.Clean -and -not (Complete-RunState $stateFile $r) -and (Test-Path $stateFile))
Check "failed listing deletes nothing" ($az.Deleted.Count -eq 0)

# 4. Between evictions: keep storage and deployments; clean refers to the rest only.
$az = New-FakeAzure ($runRecs + $bystanders) @("wakeword-20261216040000")
$r = Invoke-Fake $az $state -KeepStorage
Check "eviction cleanup keeps storage and deployments" ($r.Clean -and ($az.Records | Where-Object name -eq "wakewordabc") -and $az.Deployments.Count -eq 1)
Check "eviction cleanup deleted the VM and disk" (-not ($az.Records | Where-Object { $_.name -in "wakeword-vm", "wakeword-vm-osdisk-1a2b3c4d" }))

# 5. A run resource of a type the cleanup does not know is reported, not ignored.
$az = New-FakeAzure @((New-Rec "wakeword-kv" "Microsoft.KeyVault/vaults" $mine)) @()
$r = Invoke-Fake $az $state
Check "unknown run resource counts as remaining" (-not $r.Clean -and (@($r.Remaining) -join ",") -eq "wakeword-kv")
Remove-Item $stateFile -ErrorAction SilentlyContinue

if ($failed) { Write-Host "$failed failed"; exit 1 }
Write-Host "all passed"
