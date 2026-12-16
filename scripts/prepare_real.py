"""Add a real-recordings dataset (the voice app's "Download dataset" zip) to a run.

The zip has ``positive/``, ``negative/`` and ``unlabelled/`` WAV folders and a
``metadata.jsonl`` with one row per clip (``id``, ``file``, ``word`` = the wake
word the screen was listening for, ``fired``, ``label``/``auto_label``, ...).
Each clip is 3 s: 2 s before the wake score's peak and 1 s after it.
Several hubs' exports can be merged into one zip (ids are unique).

Clips are sorted into:

* ``positive``: ``positive/`` clips of a word in ``bdh.real_data.positive_words``
  (default: this model) - the target phrase, said for real;
* ``other_wake``: ``positive/`` clips of another word (e.g. "hey jarvis" while
  the hub used it) - real speech of a different phrase, a negative for us;
* ``false_wake``: ``negative/`` clips that fired (woke the assistant): the
  hardest, most valuable negatives;
* ``near_miss``: ``negative/`` clips that scored above the collect threshold
  but did not fire.

``unlabelled/`` is ignored.

**Held-out clips.** Exactly one mechanism:

* ``bdh.real_data.heldout_manifest`` (a JSON file in this repo, see
  ``real_heldout/``): every id listed there is skipped, so neither the clip nor
  any copy of it is trained on. The zip should not contain them at all (pass a
  zip with them removed); any that are present are dropped and counted.
  ``eval_fraction`` must then be 0 (or absent).
* otherwise a deterministic ``eval_fraction`` of the clips (by id) is held out
  for ``sanity_check.py``'s real-audio evaluation (``real_eval/<class>/``).

The training clips are cropped around the peak (``[peak - 1.6 s, peak + 0.15 s]``,
so train.py's left-padding puts the phrase end where synthetic clips have it)
and written ``<repeat>`` times to ``real_train/<class>/<id>_<k>.wav``, where the
repeat per class is the largest any arm in ``bdh.arms`` asks for (or the
``*_repeat`` values in ``bdh.real_data``). ``augment_parallel.py --extra``
augments every copy independently (and shuffled, so copies of one clip never
share a batch's per-batch augmentation draw); ``build_arm.py`` then takes the
first N copies of each clip for each arm. ``real_train/meta.json`` lists the
training clips.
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
KINDS = ("positive", "other_wake", "false_wake", "near_miss")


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
        return "false_wake" if row.get("fired") else "near_miss"
    if folder == "positive":
        return "positive" if (row.get("word") or default_word) in positive_words else "other_wake"
    return None


def repeats_for(real):
    """Copies per class from bdh.real_data (negative_repeat covers false wakes and other wakes)."""
    neg = int(real.get("negative_repeat", 5))
    return {"positive": int(real.get("positive_repeat", 20)),
            "other_wake": int(real.get("other_wake_repeat", neg)),
            "false_wake": int(real.get("false_wake_repeat", neg)),
            "near_miss": int(real.get("near_miss_repeat", neg))}


def max_repeats(cfg):
    bdh = cfg.get("bdh") or {}
    real = bdh.get("real_data") or {}
    base = repeats_for(real)
    out = dict(base)
    for arm in bdh.get("arms") or []:
        r = repeats_for({**real, **(arm.get("real_data") or {})})
        out = {k: max(out[k], r[k]) for k in KINDS}
    return out


def load_manifest(path):
    data = json.loads(Path(path).read_text())
    return {i for s in data["strata"].values() for i in s["ids"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("zip")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parent.parent),
                    help="where heldout_manifest paths are relative to")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    real = (cfg.get("bdh") or {}).get("real_data") or {}
    positive_words = set(real.get("positive_words") or [cfg["model_name"]])
    default_word = real.get("default_word", "hey_jarvis")
    fraction = float(real.get("eval_fraction", 0.0))
    manifest = real.get("heldout_manifest")
    if manifest and fraction > 0:
        raise SystemExit("bdh.real_data: use heldout_manifest or eval_fraction, not both")
    excluded = load_manifest(Path(args.repo) / manifest) if manifest else set()
    repeats = max_repeats(cfg)
    traind = Path("real_train")
    for k in KINDS:
        (traind / k).mkdir(parents=True, exist_ok=True)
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
        meta, train_meta = [], []
        for name in sorted(n for n in names if n.lower().endswith(".wav")):
            folder = name.split("/", 1)[0]
            row = rows.get(name, {})
            kind = classify(row, folder, positive_words, default_word)
            if kind is None:
                continue
            clip_id = row.get("id") or Path(name).stem
            if clip_id in excluded:
                counts[(kind, "excluded_heldout")] = counts.get((kind, "excluded_heldout"), 0) + 1
                continue
            try:
                samples = read_audio(zf.read(name))
            except Exception as e:
                print(f"skip {name}: {e}")
                continue
            if fraction > 0 and held_out(clip_id, fraction):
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
                    write_wav(traind / kind / f"{clip_id}_{k:02d}.wav", crop)
                train_meta.append({"id": clip_id, "kind": kind, "site": row.get("site"),
                                   "word": row.get("word") or default_word})
            counts[(kind, split)] = counts.get((kind, split), 0) + 1
    evald.mkdir(exist_ok=True)
    (evald / "meta.json").write_text(json.dumps(meta, indent=1))
    (traind / "meta.json").write_text(json.dumps({"repeats": repeats, "clips": train_meta}, indent=1))
    summary = {f"{k}/{s}": n for (k, s), n in sorted(counts.items())}
    summary["repeats"] = repeats
    (evald / "summary.json").write_text(json.dumps(summary, indent=1))
    print("real recordings:", json.dumps(summary))


if __name__ == "__main__":
    main()
