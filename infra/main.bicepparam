// Defaults for a run; train.ps1 overrides location, vmSize, image*,
// installGridDriver, sshPublicKey, allowedSshSource and shutdownAfterMinutes
// per attempt (see its -Candidates list).
using 'main.bicep'

param location = 'westus2'
param storageLocation = 'westus2'
param vmSize = 'Standard_NC40ads_H100_v5'
param osDiskSizeGb = 256
param tags = {
  purpose: 'wakeword-training'
  project: 'bdh-wakeword'
}
