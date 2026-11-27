#!/usr/bin/env bash
# Bootstrap a fresh Ubuntu 22.04 GPU VM (NVIDIA driver already present, e.g.
# the microsoft-dsvm:ubuntu-hpc:2204 image) for openWakeWord training.
# Idempotent; creates ~/venv, ~/env.sh and, under $SHARED, the pinned repos and
# the big precomputed feature files (shared by every run on this VM).
set -euo pipefail

SHARED=${SHARED:-$HOME/shared}
OWW_COMMIT=368c03716d1e92591906a84949bc477f3a834455   # dscripka/openWakeWord main, 2025-12-30
PSG_TAG=v2.0.0                                        # rhasspy/piper-sample-generator: train.py imports its generate_samples.py
OWW_RELEASE=https://github.com/dscripka/openWakeWord/releases/download/v0.5.1

export DEBIAN_FRONTEND=noninteractive
if ! dpkg -s python3.10-venv >/dev/null 2>&1; then
    sudo apt-get -o DPkg::Lock::Timeout=900 update -q
    sudo apt-get -o DPkg::Lock::Timeout=900 install -yq python3.10-venv python3-dev git wget curl libsndfile1 >/dev/null
fi
if ! command -v azcopy >/dev/null; then
    mkdir -p "$HOME/.azcopy"
    curl -sL https://aka.ms/downloadazcopy-v10-linux | tar -xz -C "$HOME/.azcopy"
    sudo cp "$HOME"/.azcopy/azcopy_linux_amd64_*/azcopy /usr/local/bin/
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

mkdir -p "$SHARED"
cd "$SHARED"
[ -d openwakeword ] || git clone -q https://github.com/dscripka/openWakeWord openwakeword
git -C openwakeword checkout -q "$OWW_COMMIT"
[ -d piper-sample-generator ] || git clone -q https://github.com/rhasspy/piper-sample-generator
git -C piper-sample-generator checkout -q "$PSG_TAG"
[ -s piper-sample-generator/models/en_US-libritts_r-medium.pt.json ] || { echo "piper model config missing"; exit 1; }
[ -s piper-sample-generator/models/en_US-libritts_r-medium.pt ] || wget -q -O piper-sample-generator/models/en_US-libritts_r-medium.pt \
    https://github.com/rhasspy/piper-sample-generator/releases/download/v2.0.0/en_US-libritts_r-medium.pt
mkdir -p openwakeword/openwakeword/resources/models
for f in embedding_model.onnx melspectrogram.onnx; do
    [ -s "openwakeword/openwakeword/resources/models/$f" ] || wget -q -O "openwakeword/openwakeword/resources/models/$f" "$OWW_RELEASE/$f"
done

if [ ! -x "$HOME/venv/bin/python" ]; then
    python3.10 -m venv "$HOME/venv"
fi
# shellcheck disable=SC1091
source "$HOME/venv/bin/activate"
pip install -q --upgrade pip wheel 'setuptools<81'
pip install -q torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
# The notebook's training dependencies (minus TensorFlow: we only need ONNX).
pip install -q numpy==1.26.4 scipy==1.11.4 onnxruntime-gpu==1.20.2 onnx \
    piper-phonemize==1.1.0 webrtcvad \
    mutagen==1.47.0 torchinfo==1.8.0 torchmetrics==1.2.0 speechbrain==0.5.14 \
    audiomentations==0.33.0 torch-audiomentations==0.11.0 acoustics==0.2.6 \
    pronouncing==0.2.0 deep-phonemizer==0.0.19 \
    pyyaml tqdm requests scikit-learn pyarrow soundfile huggingface_hub hf_transfer
pip install -q --no-deps -e ./openwakeword

# onnxruntime-gpu finds CUDA/cuDNN in the pip nvidia-* packages torch installed.
NV=$(python -c 'import nvidia, os; print(os.path.dirname(nvidia.__path__[0]) + "/nvidia")')
cat > "$HOME/env.sh" <<EOF
source "$HOME/venv/bin/activate"
export LD_LIBRARY_PATH=$(find "$NV" -maxdepth 2 -name lib -type d | paste -sd:)\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTHONUNBUFFERED=1
EOF
# shellcheck disable=SC1091
source "$HOME/env.sh"
python - <<'EOF'
import onnxruntime as ort, torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("onnxruntime", ort.__version__, ort.get_available_providers())
EOF
echo "setup done"
