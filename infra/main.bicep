// Training infrastructure for one wake-word run: a spot GPU VM reachable over
// SSH from one IP, and a storage account whose "runs" container keeps each
// pipeline stage's outputs so a run survives spot evictions.
//
// Every resource is named "wakeword-..." (the storage account "wakeword<hash>",
// as storage names allow no hyphens) and tagged purpose=wakeword-training and
// wakeword-run=<runTag>, a tag unique to one train.ps1 invocation, so train.ps1
// deletes exactly what that invocation created and nothing else in a shared
// resource group (see infra/ownership.ps1). Exceptions: the auto-shutdown
// schedule must be named "shutdown-computevm-<vm name>" (it is still tagged), and
// the VM's managed OS disk takes no tags from the template, so its name
// (osDiskName) is unique to the invocation instead.
//
// Deployed by train.ps1 with `az deployment group create`; see README.md.

targetScope = 'resourceGroup'

@description('Region of the VM and its network. May differ from the resource group\'s region.')
param location string

@description('Region of the storage account (kept across VM regions).')
param storageLocation string = location

@description('GPU VM size, e.g. Standard_NC40ads_H100_v5.')
param vmSize string = 'Standard_NC40ads_H100_v5'

@description('Deploy the VM and its network (false: storage only).')
param deployVm bool = true

@description('OpenSSH public key for the admin user (a temporary key made by train.ps1).')
param sshPublicKey string = ''

@description('The only source allowed to SSH in: the caller\'s public IP, e.g. 203.0.113.7/32.')
param allowedSshSource string = ''

@description('Marketplace image. The default (Azure HPC Ubuntu 22.04) ships NVIDIA datacenter drivers that support H100/A100/T4.')
param imagePublisher string = 'microsoft-dsvm'
param imageOffer string = 'ubuntu-hpc'
param imageSku string = '2204'
param imageVersion string = 'latest'

@description('Install the NVIDIA GRID driver extension (needed by NV-series A10 VMs on a plain Ubuntu image).')
param installGridDriver bool = false

@minValue(64)
param osDiskSizeGb int = 256

@description('Auto-shutdown (deallocate) this many minutes after the deployment: a backstop if train.ps1 dies.')
@minValue(15)
param shutdownAfterMinutes int = 255

@description('Deployment time; leave the default.')
param now string = utcNow()

param adminUsername string = 'azureuser'

param tags object = {
  purpose: 'wakeword-training'
}

@description('Tag value unique to the train.ps1 invocation that owns these resources.')
param runTag string = ''

@description('Name of the VM\'s OS disk, unique to the invocation (it cannot be tagged here).')
param osDiskName string = 'wakeword-vm-osdisk'

var allTags = union(tags, empty(runTag) ? {} : { 'wakeword-run': runTag })

var prefix = 'wakeword'
var net = '${prefix}-${location}'
var vmName = '${prefix}-vm'

resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: '${prefix}${uniqueString(resourceGroup().id)}'
  location: storageLocation
  tags: allTags
  sku: {
    name: 'Standard_LRS'
  }
  kind: 'StorageV2'
  properties: {
    minimumTlsVersion: 'TLS1_2'
    allowBlobPublicAccess: false
    supportsHttpsTrafficOnly: true
    accessTier: 'Hot'
  }
}

resource blobService 'Microsoft.Storage/storageAccounts/blobServices@2023-05-01' = {
  parent: storage
  name: 'default'
}

resource runs 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-05-01' = {
  parent: blobService
  name: 'runs'
  properties: {
    publicAccess: 'None'
  }
}

resource nsg 'Microsoft.Network/networkSecurityGroups@2024-05-01' = if (deployVm) {
  name: '${net}-nsg'
  location: location
  tags: allTags
  properties: {
    securityRules: [
      {
        name: 'ssh-from-caller'
        properties: {
          priority: 100
          direction: 'Inbound'
          access: 'Allow'
          protocol: 'Tcp'
          sourceAddressPrefix: allowedSshSource
          sourcePortRange: '*'
          destinationAddressPrefix: '*'
          destinationPortRange: '22'
        }
      }
    ]
  }
}

resource vnet 'Microsoft.Network/virtualNetworks@2024-05-01' = if (deployVm) {
  name: '${net}-vnet'
  location: location
  tags: allTags
  properties: {
    addressSpace: {
      addressPrefixes: [
        '10.77.0.0/24'
      ]
    }
    subnets: [
      {
        name: 'default'
        properties: {
          addressPrefix: '10.77.0.0/26'
          networkSecurityGroup: {
            id: nsg.id
          }
        }
      }
    ]
  }
}

resource publicIp 'Microsoft.Network/publicIPAddresses@2024-05-01' = if (deployVm) {
  name: '${net}-ip'
  location: location
  tags: allTags
  sku: {
    name: 'Standard'
  }
  properties: {
    publicIPAllocationMethod: 'Static'
  }
}

resource nic 'Microsoft.Network/networkInterfaces@2024-05-01' = if (deployVm) {
  name: '${net}-nic'
  location: location
  tags: allTags
  properties: {
    enableAcceleratedNetworking: true
    networkSecurityGroup: {
      id: nsg.id
    }
    ipConfigurations: [
      {
        name: 'ipconfig1'
        properties: {
          privateIPAllocationMethod: 'Dynamic'
          subnet: {
            id: vnet!.properties.subnets[0].id
          }
          publicIPAddress: {
            id: publicIp.id
          }
        }
      }
    ]
  }
}

resource vm 'Microsoft.Compute/virtualMachines@2024-07-01' = if (deployVm) {
  name: vmName
  location: location
  tags: allTags
  properties: {
    hardwareProfile: {
      vmSize: vmSize
    }
    priority: 'Spot'
    evictionPolicy: 'Delete'
    billingProfile: {
      maxPrice: -1
    }
    storageProfile: {
      imageReference: {
        publisher: imagePublisher
        offer: imageOffer
        sku: imageSku
        version: imageVersion
      }
      osDisk: {
        name: osDiskName
        createOption: 'FromImage'
        diskSizeGB: osDiskSizeGb
        deleteOption: 'Delete'
        managedDisk: {
          storageAccountType: 'Premium_LRS'
        }
      }
    }
    osProfile: {
      computerName: vmName
      adminUsername: adminUsername
      linuxConfiguration: {
        disablePasswordAuthentication: true
        ssh: {
          publicKeys: [
            {
              path: '/home/${adminUsername}/.ssh/authorized_keys'
              keyData: sshPublicKey
            }
          ]
        }
      }
    }
    networkProfile: {
      networkInterfaces: [
        {
          id: nic.id
        }
      ]
    }
  }
}

resource gridDriver 'Microsoft.Compute/virtualMachines/extensions@2024-07-01' = if (deployVm && installGridDriver) {
  parent: vm
  name: 'NvidiaGpuDriverLinux'
  location: location
  tags: allTags
  properties: {
    publisher: 'Microsoft.HpcCompute'
    type: 'NvidiaGpuDriverLinux'
    typeHandlerVersion: '1.14'
    autoUpgradeMinorVersion: true
  }
}

resource autoShutdown 'Microsoft.DevTestLab/schedules@2018-09-15' = if (deployVm) {
  name: 'shutdown-computevm-${vmName}'
  location: location
  tags: allTags
  properties: {
    status: 'Enabled'
    taskType: 'ComputeVmShutdownTask'
    dailyRecurrence: {
      time: dateTimeAdd(now, 'PT${shutdownAfterMinutes}M', 'HHmm')
    }
    timeZoneId: 'UTC'
    targetResourceId: vm.id
  }
}

output storageAccountName string = storage.name
output container string = runs.name
output vmName string = deployVm ? vm.name : ''
output shutdownTimeUtc string = dateTimeAdd(now, 'PT${shutdownAfterMinutes}M', 'HHmm')
output publicIpAddress string = deployVm ? publicIp!.properties.ipAddress : ''
