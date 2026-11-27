"""Download and prepare the audio data the pipeline needs (idempotent).

* ``mit_rirs/``: MIT environmental room impulse responses, 16 kHz
  (HF ``davidscripka/MIT_environmental_impulse_responses``).
* ``audioset_16k/``: AudioSet balanced-train clips as 16 kHz mono WAVs, the
  background noise mixed into training clips (HF ``agkphysics/AudioSet``,
  ``data/bal_train/NN.parquet`` shards from ``bdh.background_shards``).
* ``heldout/``: openWakeWord features of AudioSet *eval* clips
  (``bdh.heldout_shards``), never used for training or model selection, for a
  held-out false-accept rate, plus each clip's duration and labels.
* ``samples/negative_audio/``: a few held-out clips for the detector sanity check.

The big precomputed feature files (ACAV100M negatives and the validation set)
are downloaded by ``pipeline.sh``.
"""
import argparse
import io
import json
import os
import shutil
from math import gcd
from pathlib import Path

import numpy as np
import yaml

SR = 16000
REPO = "agkphysics/AudioSet"


def to_16k_mono(raw):
    import soundfile as sf
    from scipy.signal import resample_poly

    data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    data = data.mean(axis=1)
    if sr != SR:
        g = gcd(SR, sr)
        data = resample_poly(data, SR // g, sr // g)
    return np.clip(data, -1, 1)


def audioset_rows(split, shard):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, f"data/{split}/{shard:02d}.parquet", repo_type="dataset")
    table = pq.read_table(path, columns=["video_id", "audio", "human_labels"])
    for vid, audio, labels in zip(*(table.column(c).to_pylist() for c in ("video_id", "audio", "human_labels"))):
        if audio and audio.get("bytes"):
            yield vid, audio["bytes"], labels or []
    os.remove(path)


def write_wav(path, audio):
    import scipy.io.wavfile

    scipy.io.wavfile.write(path, SR, (audio * 32767).astype(np.int16))


def rirs(out):
    if out.exists() and any(out.iterdir()):
        return
    from huggingface_hub import snapshot_download

    raw = Path(snapshot_download("davidscripka/MIT_environmental_impulse_responses", repo_type="dataset",
                                 allow_patterns=["16khz/*.wav"]))
    out.mkdir(parents=True, exist_ok=True)
    for f in (raw / "16khz").glob("*.wav"):
        shutil.copy(f, out / f.name)
    print(f"{out}: {len(list(out.iterdir()))} RIRs", flush=True)


def background(out, shards):
    done = out / ".shards"
    have = set(json.loads(done.read_text())) if done.exists() else set()
    out.mkdir(parents=True, exist_ok=True)
    for shard in shards:
        if shard in have:
            continue
        n = 0
        for vid, raw, _ in audioset_rows("bal_train", shard):
            try:
                write_wav(out / f"{vid}.wav", to_16k_mono(raw))
                n += 1
            except Exception as e:  # a few clips are corrupt or empty
                print(f"skip {vid}: {e}")
        have.add(shard)
        done.write_text(json.dumps(sorted(have)))
        print(f"background shard {shard}: {n} clips", flush=True)


def heldout(out, samples, shards, seconds=10.0):
    feats_file = out / "heldout_features.npy"
    if feats_file.exists():
        return
    from openwakeword.utils import AudioFeatures

    features = AudioFeatures(device="gpu")
    out.mkdir(parents=True, exist_ok=True)
    samples.mkdir(parents=True, exist_ok=True)
    length = int(seconds * SR)
    feats, meta = [], []
    for shard in shards:
        batch, batch_meta = [], []
        for vid, raw, labels in audioset_rows("eval", shard):
            try:
                audio = to_16k_mono(raw)
            except Exception as e:
                print(f"skip {vid}: {e}")
                continue
            if len(audio) < SR:
                continue
            if len(meta) + len(batch_meta) < 40:
                write_wav(samples / f"{vid}.wav", audio)
            dur = min(len(audio), length) / SR
            clip = np.zeros(length, dtype=np.float32)
            clip[:min(len(audio), length)] = audio[:length]
            batch.append((clip * 32767).astype(np.int16))
            batch_meta.append({"id": vid, "seconds": dur, "labels": labels})
        if batch:
            feats.append(features.embed_clips(np.stack(batch), batch_size=64))
            meta += batch_meta
        print(f"heldout shard {shard}: {len(batch)} clips", flush=True)
    np.save(feats_file, np.concatenate(feats).astype(np.float32))
    (out / "heldout_meta.json").write_text(json.dumps(meta))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    cfg = yaml.safe_load(open(ap.parse_args().config))
    bdh = cfg.get("bdh", {})
    rirs(Path(cfg["rir_paths"][0]))
    background(Path(cfg["background_paths"][0]), bdh.get("background_shards", [0]))
    heldout(Path("heldout"), Path("samples/negative_audio"), bdh.get("heldout_shards", [0]))


if __name__ == "__main__":
    main()
