#!/usr/bin/env bash
# Run the training pipeline on the VM, stage by stage:
#   data -> generate -> augment -> evalset -> train -> eval
# Each finished stage's outputs are uploaded as a tar to the blob container in
# ~/.bdh_sas (a container URL with a SAS token, written by train.ps1) under
# <run id>/, together with a <stage>.done marker. Re-running on a fresh VM
# (after a spot eviction) restores finished stages from blob and continues
# with the first unfinished one.
#
# Usage: pipeline.sh configs/<model>.yaml     (run setup.sh first)
# Environment:
#   BDH_RUN    run id: work dir ~/runs/<id> and blob prefix (default: model_name)
#   BDH_SMOKE  1 = tiny sample counts and steps, to test the pipeline end to end
#   BDH_REAL   path of a real-recordings dataset zip from the voice app (optional)
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
CONFIG_SRC=$(realpath "${1:?usage: pipeline.sh <config.yaml>}")
SHARED=${SHARED:-$HOME/shared}
# shellcheck disable=SC1091
source "$HOME/env.sh"
NAME=$(python -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["model_name"])' "$CONFIG_SRC")
RUN_ID=${BDH_RUN:-$NAME}
WORK=$HOME/runs/$RUN_ID
mkdir -p "$WORK"
cd "$WORK"
CONFIG="$WORK/config.yaml"
python "$HERE/run_config.py" "$CONFIG_SRC" "$CONFIG" ${BDH_SMOKE:+--smoke}
OUT=$(python -c 'import sys, yaml; c = yaml.safe_load(open(sys.argv[1])); print(c["output_dir"] + "/" + c["model_name"])' "$CONFIG")
OWW="$SHARED/openwakeword/openwakeword"
HF=https://huggingface.co/datasets/davidscripka/openwakeword_features/resolve/main
BIG=(openwakeword_features_ACAV100M_2000_hrs_16bit.npy validation_set_features.npy)
SAS_URL=$(tr -d '\r\n' < "$HOME/.bdh_sas")
export HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_MININTERVAL=30
export AZCOPY_LOG_LOCATION="$WORK/.azcopy" AZCOPY_JOB_PLAN_LOCATION="$WORK/.azcopy"

ln -sfn "$SHARED/piper-sample-generator" piper-sample-generator
for f in "${BIG[@]}"; do ln -sfn "$SHARED/$f" "$f"; done

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$WORK/status.log"; }
blob() { echo "${SAS_URL%%\?*}/$RUN_ID/$1?${SAS_URL#*\?}"; }
done_in_blob() { curl -sfI -o /dev/null "$(blob "$1.done")"; }
mark_done() { date -u +%FT%TZ | curl -sf -o /dev/null -X PUT -H "x-ms-blob-type: BlockBlob" --data-binary @- "$(blob "$1.done")"; }
upload() {  # upload <tarname> <paths...>
    local name=$1; shift
    tar -cf - "$@" | azcopy copy "$(blob "$name.tar")" --from-to PipeBlob --block-size-mb 64 --output-level quiet
}
restore() {  # restore <tarname>: download and extract once per VM
    [ -e "$WORK/.restored_$1" ] && return
    say "restoring $1 from blob"
    azcopy copy "$(blob "$1.tar")" --from-to BlobPipe --output-level quiet | tar -xf -
    touch "$WORK/.restored_$1"
}
restored() { for t in "$@"; do touch "$WORK/.restored_$t"; done; }
big_features() {  # the 17 GB ACAV100M negatives and the ~11 h validation set, once per VM
    local f
    for f in "${BIG[@]}"; do
        [ -e "$SHARED/$f.ok" ] || { wget -q -c -O "$SHARED/$f" "$HF/$f" && touch "$SHARED/$f.ok"; }
    done
}

say "pipeline start: $RUN_ID on $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"

# Fetch the big feature files in the background while the clips are made.
big_features > "$WORK/big_features.log" 2>&1 &
BIG_PID=$!
wait_big() {
    wait "$BIG_PID" 2>/dev/null || true
    big_features
}

# 1. data: RIRs, background noise, held-out negatives
if done_in_blob data; then restore data; else
    say "stage data"
    python "$HERE/prepare_data.py" "$CONFIG"
    upload data mit_rirs audioset_16k heldout samples
    mark_done data
    restored data
fi

# 2. generate: synthetic positive / adversarial clips (train.py), confusables, real recordings
if ! done_in_blob generate; then
    say "stage generate"
    python "$OWW/train.py" --training_config "$CONFIG" --generate_clips
    python "$HERE/gen_confusables.py" "$CONFIG"
    if [ -n "${BDH_REAL:-}" ]; then
        python "$HERE/prepare_real.py" "$CONFIG" "$BDH_REAL"
    fi
    mkdir -p real_eval
    upload clips_train "$OUT/positive_train" "$OUT/negative_train"
    upload clips_test "$OUT/positive_test" "$OUT/negative_test" real_eval
    mark_done generate
    restored clips_train clips_test
fi

# 3. augment: noise/reverb augmentation + openWakeWord features
if ! done_in_blob augment; then
    say "stage augment"
    restore clips_train
    restore clips_test
    python "$HERE/augment_parallel.py" "$CONFIG"
    upload features "$OUT"/*_features_*.npy "$OUT"/*_files.json
    mark_done augment
    restored features
fi

# 4. evalset: stock-model comparison positives
if ! done_in_blob evalset; then
    say "stage evalset"
    python "$HERE/make_eval_set.py" "$CONFIG"
    upload evalset compare
    mark_done evalset
    restored evalset
fi

# 5. train
MODEL_ONNX=$(dirname "$OUT")/$NAME.onnx
if done_in_blob train; then restore model; else
    say "stage train"
    restore features
    restore clips_test
    wait_big
    python "$OWW/train.py" --training_config "$CONFIG" --train_model > "$WORK/train.log" 2>&1 || say "train.py exited with $?"
    [ -s "$MODEL_ONNX" ] || { say "train produced no model"; tail -n 30 "$WORK/train.log"; exit 1; }
    upload model "$MODEL_ONNX" train.log
    mark_done train
    restored model
fi

# 6. eval (cheap, always re-run)
say "stage eval"
restore features
restore clips_test
restore evalset
wait_big
rm -rf out && mkdir -p out
python "$HERE/evaluate.py" "$CONFIG" --out out
python "$HERE/sanity_check.py" "$CONFIG" --out out
MODEL_FILE=$(python -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["bdh"]["model_file"])' "$CONFIG")
cp "$MODEL_ONNX" "out/$MODEL_FILE"
cp "$CONFIG_SRC" "out/$NAME.yaml"
if [ -e train.log ]; then tr '\r' '\n' < train.log | grep -v -E "it/s\]|s/it\]" > out/train.log || true; fi
(cd out && sha256sum "$MODEL_FILE" > "$MODEL_FILE.sha256")
upload out out
mark_done eval
say "PIPELINE DONE"
