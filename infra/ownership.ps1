# Which Azure resources and deployments belong to one train.ps1 invocation.
# Dot-sourced by train.ps1; pure functions over `az resource list` output, so
# tests/ownership.Tests.ps1 can check them against mocked records without Azure.
#
# Every resource main.bicep creates carries purpose=wakeword-training and
# wakeword-run=<run tag>, a tag unique to the invocation (kept across evictions
# and, with -KeepInfra, in .work/.runstate.json for -Teardown and the next run).
# The VM's managed OS disk cannot be tagged by the template, so it gets a name
# unique to the invocation instead (wakeword-vm-osdisk-<id>), and only that exact
# disk is deleted.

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
