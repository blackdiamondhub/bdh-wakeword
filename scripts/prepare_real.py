"""Add a real-recordings dataset (the voice app's "Download dataset" zip) to a run.

The zip has ``positive/``, ``negative/`` and ``unlabelled/`` WAV folders and a
``metadata.jsonl`` with one row per clip (``id``, ``file``, ``word`` = the wake
word the screen was listening for, ``label``/``auto_label``, ...). Each clip is
3 s: 2 s before the wake score's peak and 1 s after it.

Clips are sorted into:

* ``positive``: ``positive/`` clips of a word in ``bdh.real_data.positive_words``
  (default: this model) - the target phrase, said for real;
* ``other_wake``: ``positive/`` clips of another word (e.g. "hey jarvis" while
  the hub used it) - real speech of a different phrase, a negative for us;
* ``negative``: ``negative/`` clips (false wakes: TV, chatter, noise).

``unlabelled/`` is ignored. A deterministic ``bdh.real_data.eval_fraction`` of
the clips (by id) is held out for ``sanity_check.py``'s real-audio evaluation
(``real_eval/<class>/``, untouched 3 s clips). The rest are cropped around the
peak (``[peak - 1.6 s, peak + 0.15 s]``, so train.py's left-padding puts the
phrase end where synthetic clips have it) and copied into the run's
``positive_train`` (x ``positive_repeat``) or ``negative_train``
(x ``negative_repeat``) folders, so every copy gets its own augmentation.
"""
import argparse
import hashlib
import io
import json
import zipfile
from math import gcd
from pathlib import Path

import numpy as np
import yaml

SR = 16000
PEAK_S = 2.0  # voice.dataset.BEFORE_SECONDS
CROP_BEFORE_S = 1.6
CROP_AFTER_S = 0.15


def read_audio(raw):
    import soundfile as sf
    from scipy.signal import resample_poly

    data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    data = data.mean(axis=1)
    if sr != SR:
        g = gcd(SR, sr)
        data = resample_poly(data, SR // g, sr // g)
    return (np.clip(data, -1, 1) * 32767).astype(np.int16)


def write_wav(path, samples):
    import scipy.io.wavfile

    scipy.io.wavfile.write(path, SR, samples)


def held_out(clip_id, fraction):
    h = int(hashlib.sha1(clip_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < fraction


def classify(row, folder, positive_words, default_word):
    if folder == "negative":
        return "negative"
    if folder == "positive":
        return "positive" if (row.get("word") or default_word) in positive_words else "other_wake"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("zip")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    real = (cfg.get("bdh") or {}).get("real_data") or {}
    positive_words = set(real.get("positive_words") or [cfg["model_name"]])
    default_word = real.get("default_word", "hey_jarvis")
    fraction = float(real.get("eval_fraction", 0.3))
    repeats = {"positive": int(real.get("positive_repeat", 20)),
               "other_wake": int(real.get("negative_repeat", 5)),
               "negative": int(real.get("negative_repeat", 5))}
    base = Path(cfg["output_dir"]) / cfg["model_name"]
    train_dirs = {"positive": base / "positive_train", "other_wake": base / "negative_train",
                  "negative": base / "negative_train"}
    for d in train_dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    evald = Path("real_eval")

    with zipfile.ZipFile(args.zip) as zf:
        names = set(zf.namelist())
        rows = {}
        if "metadata.jsonl" in names:
            for line in zf.read("metadata.jsonl").decode("utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row.get("file"):
                        rows[row["file"]] = row
        counts = {}
        meta = []
        for name in sorted(n for n in names if n.lower().endswith(".wav")):
            folder = name.split("/", 1)[0]
            row = rows.get(name, {})
            kind = classify(row, folder, positive_words, default_word)
            if kind is None:
                continue
            clip_id = row.get("id") or Path(name).stem
            try:
                samples = read_audio(zf.read(name))
            except Exception as e:
                print(f"skip {name}: {e}")
                continue
            if held_out(clip_id, fraction):
                split = "eval"
                (evald / kind).mkdir(parents=True, exist_ok=True)
                write_wav(evald / kind / f"{clip_id}.wav", samples)
                meta.append({"id": clip_id, "kind": kind, "word": row.get("word") or default_word,
                             "file": f"{kind}/{clip_id}.wav"})
            else:
                split = "train"
                peak = min(int(PEAK_S * SR), len(samples))
                crop = samples[max(0, peak - int(CROP_BEFORE_S * SR)):peak + int(CROP_AFTER_S * SR)]
                for k in range(repeats[kind]):
                    write_wav(train_dirs[kind] / f"real_{kind}_{clip_id}_{k:02d}.wav", crop)
            counts[(kind, split)] = counts.get((kind, split), 0) + 1
    evald.mkdir(exist_ok=True)
    (evald / "meta.json").write_text(json.dumps(meta, indent=1))
    summary = {f"{k}/{s}": n for (k, s), n in sorted(counts.items())}
    (evald / "summary.json").write_text(json.dumps(summary, indent=1))
    print("real recordings:", json.dumps(summary))


if __name__ == "__main__":
    main()
