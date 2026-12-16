# bdh-wakeword

Custom [openWakeWord](https://github.com/dscripka/openWakeWord) wake-word models for the
[BlackDiamondHub voice app](https://github.com/blackdiamondhub/bdh-app-voice), trained with
openWakeWord's own automatic training pipeline (`openwakeword/train.py`, the code behind its
`automatic_model_training.ipynb` notebook) on a short-lived Azure spot GPU VM.

One command deploys the infrastructure, trains, evaluates, publishes a GitHub release and
deletes everything it created:

```powershell
./train.ps1 -Config configs/hey_juniper.yaml -Publish
```

Models are published as releases (e.g. [`hey_juniper-v1`](../../releases/tag/hey_juniper-v1)):
the `.onnx`, its `.sha256`, the config, `report.md` (evaluation) and `metrics.json`.

## What a run does

| Stage | Script | Output (uploaded to blob, so a spot eviction only loses the current stage) |
|---|---|---|
| setup | `scripts/setup.sh` | venv with pinned torch/onnxruntime/openWakeWord/piper-sample-generator |
| data | `scripts/prepare_data.py` | MIT room impulse responses, AudioSet background noise, held-out AudioSet features |
| generate | `train.py --generate_clips`, `scripts/gen_confusables.py`, `scripts/prepare_real.py` | Piper TTS positives and adversarial negatives, extra confusable-phrase clips, real recordings |
| augment | `scripts/augment_parallel.py` | noise/reverb augmentation + openWakeWord features (train.py's augmentation, sharded over all CPUs) |
| evalset | `scripts/make_eval_set.py` | the same kind of test clips for the stock models we compare with (`bdh.compare`) |
| train (per arm) | `scripts/build_arm.py`, `train.py --train_model` | the model, trained against the ~2000 h ACAV100M negative features and checkpoint-selected on openWakeWord's validation set |
| eval | `scripts/evaluate.py`, `scripts/sanity_check.py` | `report.md`, `metrics.json`: false accepts/hour and recall per threshold for our model and the stock ones, plus a check through the voice app's own `voice/detector.py` |

Evaluation, at each threshold in `bdh.thresholds`:

* **FA/h validation**: false accepts per hour on openWakeWord's ~11 h `validation_set_features.npy`
  (train.py picks checkpoints on it, so it is slightly optimistic for our model).
* **FA/h held-out**: on AudioSet *eval* clips never used in training, all and the speech/TV/crowd subset.
* **Recall**: on augmented, held-out synthetic clips of each model's own phrase.
* **Confusables accepted**: share of augmented confusable-phrase clips ("hey jennifer", "juniper", ...) that fire.
* False accepts are counted as wake events with the app's 2 s debounce.
* With `-RealData` and `eval_fraction`: recall and false accepts on held-out real recordings from the
  hub, through `voice.detector`. With a `heldout_manifest` instead, the held-out clips never reach
  the VM; compare models on them locally with `scripts/compare_real.py` (also through `voice.detector`).

The recommended threshold is the lowest tested one with ≤ 0.5 false accepts/hour on both sets.

## Requirements

* PowerShell 7.4+, OpenSSH client and `tar` (Windows 10+ has both), `az` signed in, `gh` signed in (for `-Publish`).
* A resource group you can deploy into. Defaults: subscription `9e09ebcd-…` (AI4Good),
  resource group `agoragw-cms-dev-rg`. Nothing outside the `wakeword*` resources is touched, and
  the resource group itself is never deleted.
* Spot quota for one of the GPU sizes (`-Candidates`, tried in order; spot uses the regional
  low-priority vCPU quota, regular quota for these families is 0):
  `Standard_NC40ads_H100_v5` (westus2, westus3, eastus, southcentralus) →
  `Standard_NC24ads_A100_v4` (westus3, southcentralus) → `Standard_NV36ads_A10_v5` (westus2,
  plain Ubuntu + NVIDIA GRID driver extension) → `Standard_NC8as_T4_v3` (westus2).

## Infrastructure

`infra/main.bicep` (+ `infra/main.bicepparam`) deploys, every resource named `wakeword-…`
(storage: `wakeword<hash>`) and tagged `purpose=wakeword-training`:

* a Standard_LRS storage account with a private `runs` container for stage outputs;
* an NSG allowing inbound SSH only from the caller's public IP, a VNet, a static public IP and a NIC;
* the spot VM (`priority: Spot`, `evictionPolicy: Delete`, `maxPrice: -1`), Ubuntu 22.04
  (Azure HPC image with NVIDIA datacenter drivers for H100/A100/T4), 256 GB Premium OS disk that
  is deleted with the VM;
* an auto-shutdown schedule (`shutdown-computevm-wakeword-vm`, the name Azure requires) set to
  the remaining VM-time budget, as a backstop if `train.ps1` dies.

`train.ps1` deploys it with `az deployment group create`, once per attempt. Its `finally` block
always deletes the resources tagged `purpose=wakeword-training` and named `wakeword*` (VM,
schedule, disk, NIC, IP, VNet, NSG, storage), whether the run succeeded or failed, and lists what
is still tagged. It also stops at a VM-time budget (`-MaxVmHours`, default 4).

## Retraining / training another phrase

1. Copy `configs/hey_juniper.yaml` to `configs/<model_name>.yaml` and change `model_name`,
   `target_phrase`, `custom_negative_phrases` (things that sound close: these get
   `bdh.confusable_samples` extra TTS clips), `bdh.release_tag`, `bdh.model_file`,
   `bdh.label` and `bdh.real_data.positive_words`. For a retrain of the same phrase, bump
   `bdh.release_tag` and `bdh.model_file` (e.g. `hey_juniper-v2`, `hey_juniper_v2.onnx`).
2. Optional: download the hub's real recordings (voice app → Settings → Wake-word clips →
   *Download dataset*: `positive/`, `negative/`, `unlabelled/` + `metadata.jsonl`). Label what
   you can first. With `-RealData`, true wakes of `bdh.real_data.positive_words` become extra
   positives, false wakes and true wakes of other words become extra negatives, and
   one held-out mechanism applies: either `bdh.real_data.eval_fraction` (hash of the clip id) or
   `bdh.real_data.heldout_manifest`, a file of clip ids (e.g. `real_heldout/hey_juniper_v3.json`,
   a seeded 20 % per hub and class) that are dropped before anything else. Each training clip is
   written `*_repeat` times (`positive_repeat`, `negative_repeat` for fired false wakes and other
   wakes, `near_miss_repeat`); the copies are shuffled before augmentation so each gets its own
   noise, reverb, pitch, gain and time shift.
   Optional: `-ExtraClips <zip>` adds more synthetic clips (`positive/`, `negative/` WAVs), e.g.
   Azure neural TTS from `scripts/gen_azure_tts.py` (needs `AZURE_SPEECH_KEY`; it keeps a
   voice-disjoint test set locally). They are augmented like the rest and used by arms with
   `extra: true`.
   Optional: `bdh.arms` trains several variants in one VM session: every stage up to `evalset`
   is shared, and each arm only differs in which real/extra features it adds and how many copies
   of each real clip (`real_data` overrides). Outputs go to `out/<arm>/`; `-Publish` refuses
   multi-arm runs, so compare first and publish the chosen model by hand.
3. Test the pipeline cheaply (tiny sample counts, ~30 min, model is useless, never published),
   keeping the VM for the real run:

   ```powershell
   ./train.ps1 -Config configs/<model>.yaml -Smoke -KeepInfra
   ```

4. Real run (≈ 2–3 h on an H100) and release:

   ```powershell
   ./train.ps1 -Config configs/<model>.yaml [-RealData .\voice-dataset.zip] -Publish
   ```

   If it is interrupted, run the same command again: finished stages are restored from blob
   (only if the storage account still exists, i.e. after `-KeepInfra` or a crash before teardown).
   `./train.ps1 -Teardown` deletes everything if you used `-KeepInfra`.
5. Read `report.md` in the release, then ship it in
   [bdh-app-voice](https://github.com/blackdiamondhub/bdh-app-voice): add the model to
   `voice/models/` and `WAKE_WORDS` in `voice/detector.py` (the model must take `[1, 16, 96]`
   openWakeWord embeddings, as every model from this pipeline does).

Check that nothing is left behind:

```powershell
az resource list --subscription 9e09ebcd-8a09-4696-86c5-6385299f1113 --tag purpose=wakeword-training -o table
```

## Licences

This repo's code is Apache-2.0. Models are trained on data with their own terms: openWakeWord's
precomputed ACAV100M features and validation set, AudioSet clips, MIT impulse responses and
voices from the LibriTTS-R Piper model; openWakeWord publishes its own models trained this way
under CC BY-NC-SA 4.0, so treat these models as non-commercial too.
