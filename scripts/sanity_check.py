"""Check the exported model through the BDH voice app's own detector.

Fetches ``voice/detector.py`` and the melspectrogram/embedding models from
blackdiamondhub/bdh-app-voice, registers our model (and the ``bdh.compare``
stock models) as wake words, and scores clips with
``voice.detector.score_clip`` - the same streaming code that runs on the hub:

* raw (un-augmented) synthetic positives, confusable-phrase clips, held-out
  AudioSet clips and the comparison phrases;
* if the run has real recordings (``real_eval/``, from ``prepare_real.py``):
  per-threshold recall on real wakes of each model's own word and accept rate
  on real false wakes and on real wakes of another word.

Appends sections to ``out/report.md``, writes ``out/sanity.json`` (and real
metrics into ``out/metrics.json``) and copies a few positive clips to
``out/samples/``.
"""
import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np
import yaml

RAW = "https://raw.githubusercontent.com/blackdiamondhub/bdh-app-voice/main/voice/"


def fetch_detector(root):
    pkg = root / "voice"
    (pkg / "models").mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("")
    for name in ("detector.py", "models/melspectrogram.onnx", "models/embedding_model.onnx"):
        if not (pkg / name).exists():
            urllib.request.urlretrieve(RAW + name, pkg / name)
    return pkg


def real_eval(detector, words, thresholds):
    """Real-recordings metrics per model, or None without real_eval/meta.json."""
    meta_file = Path("real_eval/meta.json")
    if not meta_file.exists():
        return None
    meta = json.loads(meta_file.read_text())
    if not meta:
        return None
    audio = {m["file"]: detector.read_wav(Path("real_eval") / m["file"]) for m in meta}
    results = {}
    for word in words:
        scores = np.array([detector.score_clip(audio[m["file"]], word=word) for m in meta])
        own = np.array([m["kind"] in ("positive", "other_wake") and m["word"] == word for m in meta])
        other = np.array([m["kind"] in ("positive", "other_wake") and m["word"] != word for m in meta])
        neg = np.array([m["kind"] == "negative" for m in meta])
        rows = []
        for t in thresholds:
            hit = scores >= t
            rows.append({
                "threshold": t,
                "recall_own_word": float(hit[own].mean()) if own.any() else None,
                "accept_other_word": float(hit[other].mean()) if other.any() else None,
                "accept_false_wakes": float(hit[neg].mean()) if neg.any() else None,
            })
        results[word] = {"n_own_word": int(own.sum()), "n_other_word": int(other.sum()),
                         "n_false_wakes": int(neg.sum()), "rows": rows}
    return results


def fmt(x):
    return "-" if x is None else f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--out", default="out")
    ap.add_argument("--n", type=int, default=25)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    bdh = cfg.get("bdh", {})
    thresholds = bdh.get("thresholds", [0.5, 0.6, 0.7, 0.8])
    out = Path(args.out)
    base = Path(cfg["output_dir"]) / cfg["model_name"]
    word = cfg["model_name"]

    pkg = fetch_detector(Path("voiceapp").resolve())
    shutil.copy(Path(cfg["output_dir"]) / f"{word}.onnx", pkg / "models" / bdh["model_file"])
    sys.path.insert(0, str(pkg.parent))
    from voice import detector

    detector.WAKE_WORDS[word] = (bdh["model_file"], bdh.get("label", word))
    words = [word]
    for entry in bdh.get("compare", []):
        shutil.copy(Path("compare") / entry["name"] / "model.onnx", pkg / "models" / f"{entry['name']}_compare.onnx")
        detector.WAKE_WORDS[entry["name"]] = (f"{entry['name']}_compare.onnx", entry["name"])
        words.append(entry["name"])

    # The hub's contract: one window of [1, 16, 96] embeddings in, one score out.
    shape = detector.shared().wake(word).get_inputs()[0].shape
    assert list(shape) == [1, detector.FEATURES, 96], f"unexpected wake model input shape {shape}"

    rng = np.random.default_rng(0)

    def pick(paths):
        paths = sorted(paths)
        return [paths[i] for i in rng.choice(len(paths), min(args.n, len(paths)), replace=False)] if paths else []

    groups = {
        "positives (raw TTS)": pick((base / "positive_test").glob("*.wav")),
        "confusable phrases": pick((base / "negative_test").glob("confusable_*.wav")),
        "held-out AudioSet": pick(Path("samples/negative_audio").glob("*.wav")),
    }
    for entry in bdh.get("compare", []):
        groups[f"'{entry['phrase']}' clips"] = pick((Path("compare") / entry["name"] / "clips").glob("*.wav"))

    lines = ["## Sanity check through `voice.detector`", "",
             f"Model input shape {list(shape)}. `voice.detector.score_clip(..., word='{word}')` (the hub's "
             f"streaming code) on up to {args.n} clips per group:",
             "", "| clips | min | median | max | ≥ 0.5 |", "|---|---|---|---|---|"]
    summary = {}
    for name, paths in groups.items():
        if not paths:
            continue
        scores = np.array([detector.score_clip(detector.read_wav(p), word=word) for p in paths])
        summary[name] = scores.tolist()
        lines.append(f"| {name} | {scores.min():.3f} | {np.median(scores):.3f} | {scores.max():.3f} | "
                     f"{int((scores >= 0.5).sum())}/{len(scores)} |")
    lines.append("")
    pos = np.array(summary.get("positives (raw TTS)", [0]))
    if np.median(pos) < 0.5:
        lines += ["**WARNING: the exported model does not fire on most of its own positives through "
                  "`voice.detector`.**", ""]

    real = real_eval(detector, words, thresholds)
    if real:
        lines += ["## Real recordings (held-out, through `voice.detector`)", "",
                  "Clips from the voice app's dataset that were not used in training. *Own word*: true wakes "
                  "recorded while the hub listened for this model's word; *other word*: true wakes of a different "
                  "word; *false wakes*: clips labelled as false wakes (these were all recorded because the hub's "
                  "model at the time scored them high, so they are hard cases for that model).", ""]
        for w, res in real.items():
            lines += [f"**{w}** ({res['n_own_word']} own-word, {res['n_other_word']} other-word, "
                      f"{res['n_false_wakes']} false-wake clips)", "",
                      "| threshold | recall (own word) | accepted (other word) | accepted (false wakes) |",
                      "|---|---|---|---|"]
            for r in res["rows"]:
                lines.append(f"| {r['threshold']:.2f} | {fmt(r['recall_own_word'])} | "
                             f"{fmt(r['accept_other_word'])} | {fmt(r['accept_false_wakes'])} |")
            lines.append("")
        metrics_file = out / "metrics.json"
        if metrics_file.exists():
            metrics = json.loads(metrics_file.read_text())
            metrics["real_recordings"] = real
            metrics_file.write_text(json.dumps(metrics, indent=2))

    with open(out / "report.md", "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    (out / "sanity.json").write_text(json.dumps(summary, indent=2))
    samples = out / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(groups["positives (raw TTS)"][:5]):
        shutil.copy(p, samples / f"{word}_{i}.wav")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
