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

if ($failed) { Write-Host "$failed failed"; exit 1 }
Write-Host "all passed"
