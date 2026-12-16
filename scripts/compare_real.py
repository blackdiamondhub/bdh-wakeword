"""Compare wake models on real hub clips the way the voice app scores them.

Each clip is scored with the voice app's own streaming detector
(``voice.detector.score_clip``: 80 ms chunks, 1 s of silence padding, max score),
so the numbers are what the hub would have done with that model. A clip counts as
a wake when its max score reaches the threshold.

  --heldout DIR    held-out clips: DIR/meta.json (id, site, class, word, file) from the
                   seeded split; classes "true", "false_fired", "near_miss"
  --train-zip ZIP  optional: the training export (prepare_real's input), scored the same
                   way, as a fit check against the held-out numbers (overfitting guard)
  --azure-test DIR optional: gen_azure_tts.py's voice-disjoint test/{positive,negative}
  --model NAME=ONNX (repeatable) the models to compare

Usage (in a container with numpy, onnxruntime, soundfile, scipy, pyyaml):
  compare_real.py --voice <bdh-app-voice checkout>/voice --heldout heldout \\
      --model v2=hey_juniper_v2.onnx --model v3a=out/v3a/hey_juniper_v3.onnx --out compare.json
"""
import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from prepare_real import classify, read_audio  # noqa: E402

THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
KIND_TO_CLASS = {"positive": "true", "false_wake": "false_fired", "near_miss": "near_miss"}


def load_detector(voice_dir, models):
    """Import the voice app's detector with our models registered next to its mel/embedding models."""
    tmp = Path(tempfile.mkdtemp(prefix="compare_real_"))
    for f in ("melspectrogram.onnx", "embedding_model.onnx"):
        shutil.copy(Path(voice_dir) / "models" / f, tmp / f)
    sys.path.insert(0, str(Path(voice_dir).resolve().parent))
    from voice import detector

    detector.MODELS_DIR = tmp
    for name, path in models.items():
        shutil.copy(path, tmp / f"{name}.onnx")
        detector.WAKE_WORDS[name] = (f"{name}.onnx", name)
    return detector


def summarise(scores, thresholds):
    """{class: {n, accept@t...}} from {class: [score...]}."""
    out = {}
    for cls, vals in scores.items():
        v = np.array(vals)
        out[cls] = {"n": len(v), "median": round(float(np.median(v)), 3) if len(v) else None,
                    "accepted": {f"{t:.2f}": int((v >= t).sum()) for t in thresholds}}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice", required=True, help="bdh-app-voice's voice/ package directory")
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--train-zip")
    ap.add_argument("--azure-test")
    ap.add_argument("--model", action="append", required=True, metavar="NAME=ONNX")
    ap.add_argument("--positive-words", default="hey_juniper")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    models = dict(m.split("=", 1) for m in args.model)
    det = load_detector(args.voice, models)
    positive_words = set(args.positive_words.split(","))

    clips = []  # (set, class, site, id, samples)
    heldout = Path(args.heldout)
    for row in json.loads((heldout / "meta.json").read_text()):
        clips.append(("heldout", row["class"], row["site"], row["id"], det.read_wav(heldout / row["file"])))
    if args.train_zip:
        with zipfile.ZipFile(args.train_zip) as zf:
            rows = {}
            for line in zf.read("metadata.jsonl").decode().splitlines():
                if line.strip():
                    r = json.loads(line)
                    rows[r.get("file")] = r
            for name in sorted(n for n in zf.namelist() if n.endswith(".wav")):
                r = rows.get(name, {})
                kind = classify(r, name.split("/", 1)[0], positive_words, "hey_jarvis")
                if kind in KIND_TO_CLASS:
                    clips.append(("train", KIND_TO_CLASS[kind], r.get("site", "?"), r.get("id", name),
                                  read_audio(zf.read(name))))
    if args.azure_test:
        for cls in ("positive", "negative"):
            for p in sorted((Path(args.azure_test) / cls).glob("*.wav")):
                clips.append(("azure_test", "true" if cls == "positive" else "near_miss", "tts", p.stem,
                              det.read_wav(p)))

    result = {"thresholds": list(THRESHOLDS), "models": {}}
    per_clip = {}
    for name in models:
        scores = {}
        for s, cls, site, cid, samples in clips:
            sc = det.score_clip(samples, word=name)
            per_clip.setdefault(cid, {"set": s, "class": cls, "site": site})[name] = round(sc, 4)
            for key in (f"{s}/{cls}", f"{s}/{site}/{cls}"):
                scores.setdefault(key, []).append(sc)
        result["models"][name] = summarise(dict(sorted(scores.items())), THRESHOLDS)
        print(name, "done", flush=True)
    result["clips"] = per_clip
    Path(args.out).write_text(json.dumps(result, indent=1))

    # Markdown table: held-out (and train) recall / accepts per threshold.
    for s in ("heldout", "train", "azure_test"):
        keys = [f"{s}/{c}" for c in ("true", "false_fired", "near_miss")]
        if not any(k in result["models"][next(iter(models))] for k in keys):
            continue
        print(f"\n### {s}\n")
        print("| model | thr | " + " | ".join(
            f"{k.split('/')[-1]} (n={result['models'][next(iter(models))].get(k, {}).get('n', 0)})" for k in keys) + " |")
        print("|---|---|" + "---|" * len(keys))
        for name in models:
            for t in THRESHOLDS:
                cells = []
                for k in keys:
                    m = result["models"][name].get(k)
                    cells.append(f"{m['accepted'][f'{t:.2f}']}" if m else "-")
                print(f"| {name} | {t:.2f} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
