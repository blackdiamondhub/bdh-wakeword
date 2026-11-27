"""Evaluate the trained model against the stock models in ``bdh.compare``.

Metrics, at each threshold in ``bdh.thresholds``:

* false accepts per hour on openWakeWord's ~11 h ``validation_set_features.npy``
  (note: train.py also uses this set to pick the best checkpoint, so it is
  slightly optimistic for our model);
* false accepts per hour on held-out AudioSet eval clips (never trained on), all
  clips and the speech/TV/chatter-labelled subset;
* recall on held-out synthetic positives (augmented test clips) of each model's
  own phrase;
* for our model, the accept rate on the augmented confusable-phrase test clips.

False accepts are counted as wake events with the app's debounce (a repeat
within ``bdh.debounce_seconds`` is the same wake). Writes ``out/metrics.json``
and ``out/report.md``.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

FRAME_S = 0.08
WINDOW = 16
SPEECHY = ("speech", "conversation", "television", "chatter", "babble", "crowd", "narration",
           "laughter", "radio", "children shouting", "hubbub")


class Model:
    def __init__(self, path):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.name = inp.name
        self.window = int(inp.shape[1] or WINDOW)
        self.batched = not isinstance(inp.shape[0], int) or inp.shape[0] != 1

    def predict(self, windows):
        """Scores for an array of feature windows ``(n, window, 96)``."""
        windows = np.ascontiguousarray(windows, dtype=np.float32)
        if self.batched:
            out = [self.sess.run(None, {self.name: windows[i:i + 4096]})[0] for i in range(0, len(windows), 4096)]
            return np.concatenate(out).reshape(-1) if out else np.zeros(0)
        return np.array([float(self.sess.run(None, {self.name: w[None]})[0].reshape(-1)[0]) for w in windows])

    def stream(self, feats):
        """Per-frame scores over a continuous feature stream ``(n, 96)``."""
        idx = np.arange(len(feats) - self.window + 1)[:, None] + np.arange(self.window)
        return np.concatenate([self.predict(feats[idx[i:i + 50000]]) for i in range(0, len(idx), 50000)])

    def clip_max(self, clips):
        """Max score per clip for ``(n, frames, 96)`` clip features."""
        n, frames, _ = clips.shape
        if frames < self.window:
            pad = np.zeros((n, self.window - frames, clips.shape[2]), dtype=np.float32)
            clips = np.concatenate((pad, clips), axis=1)
            frames = self.window
        k = frames - self.window + 1
        idx = np.arange(k)[:, None] + np.arange(self.window)
        scores = self.predict(clips[:, idx].reshape(n * k, self.window, -1))
        return scores.reshape(n, k).max(axis=1)


def events(scores, threshold, debounce_frames):
    count, last = 0, -10**9
    for i in np.flatnonzero(scores >= threshold):
        if i - last >= debounce_frames:
            count += 1
            last = i
    return count


def evaluate(model, val, heldout, heldout_meta, positives, thresholds, debounce_frames, confusables=None):
    val_scores = model.stream(val)
    val_hours = len(val) * FRAME_S / 3600
    held_scores = [model.stream(clip) for clip in heldout]
    speechy = [any(any(s in lab.lower() for s in SPEECHY) for lab in m["labels"]) for m in heldout_meta]
    held_hours = sum(m["seconds"] for m in heldout_meta) / 3600
    speech_hours = sum(m["seconds"] for m, s in zip(heldout_meta, speechy) if s) / 3600
    pos_max = model.clip_max(positives)
    conf_max = model.clip_max(confusables) if confusables is not None and len(confusables) else None
    rows = []
    for t in thresholds:
        held_ev = [events(s, t, debounce_frames) for s in held_scores]
        row = {
            "threshold": t,
            "val_fa_per_hour": events(val_scores, t, debounce_frames) / val_hours,
            "heldout_fa_per_hour": sum(held_ev) / held_hours,
            "heldout_speech_fa_per_hour": sum(e for e, s in zip(held_ev, speechy) if s) / max(speech_hours, 1e-9),
            "recall": float((pos_max >= t).mean()),
        }
        if conf_max is not None:
            row["confusable_accept_rate"] = float((conf_max >= t).mean())
        rows.append(row)
    return {"val_hours": val_hours, "heldout_hours": held_hours, "heldout_speech_hours": speech_hours,
            "n_positives": int(len(positives)), "rows": rows}


def recommend(rows, max_fa=0.5):
    ok = [r for r in rows if r["val_fa_per_hour"] <= max_fa and r["heldout_fa_per_hour"] <= max_fa]
    return (ok[0] if ok else rows[-1])["threshold"]


def table(name, res):
    has_conf = "confusable_accept_rate" in res["rows"][0]
    head = "| threshold | FA/h validation | FA/h held-out AudioSet | FA/h held-out speech/TV | recall |"
    sep = "|---|---|---|---|---|"
    if has_conf:
        head += " confusables accepted |"
        sep += "---|"
    lines = [f"**{name}**", "", head, sep]
    for r in res["rows"]:
        line = (f"| {r['threshold']:.2f} | {r['val_fa_per_hour']:.2f} | {r['heldout_fa_per_hour']:.2f} | "
                f"{r['heldout_speech_fa_per_hour']:.2f} | {r['recall']:.3f} |")
        if has_conf:
            line += f" {r['confusable_accept_rate']:.3f} |"
        lines.append(line)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--out", default="out")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    bdh = cfg.get("bdh", {})
    thresholds = bdh.get("thresholds", [0.5, 0.6, 0.7, 0.8])
    debounce = int(round(bdh.get("debounce_seconds", 2.0) / FRAME_S))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = Path(cfg["output_dir"]) / cfg["model_name"]

    val = np.load(cfg["false_positive_validation_data_path"]).astype(np.float32)
    heldout = np.load("heldout/heldout_features.npy")
    meta = json.loads(Path("heldout/heldout_meta.json").read_text())
    pos = np.load(base / "positive_features_test.npy")
    neg = np.load(base / "negative_features_test.npy")
    names = json.loads((base / "negative_test_files.json").read_text())
    conf = neg[[i for i, n in enumerate(names[:len(neg)]) if n.startswith("confusable_")]]

    results = {cfg["model_name"]: evaluate(Model(Path(cfg["output_dir"]) / f"{cfg['model_name']}.onnx"), val,
                                           heldout, meta, pos, thresholds, debounce, conf)}
    for entry in bdh.get("compare", []):
        d = Path("compare") / entry["name"]
        results[entry["name"]] = evaluate(Model(d / "model.onnx"), val, heldout, meta,
                                          np.load(d / "positive_features_test.npy"), thresholds, debounce)
    rec = recommend(results[cfg["model_name"]]["rows"])
    (out / "metrics.json").write_text(json.dumps({"results": results, "recommended_threshold": rec}, indent=2))

    ours = results[cfg["model_name"]]
    lines = [f"# Evaluation: {cfg['model_name']}", "",
             f"Target phrase: {', '.join(cfg['target_phrase'])}. Training: {cfg['n_samples']} positive and "
             f"{cfg['n_samples']} adversarial TTS clips (+{bdh.get('confusable_samples', 0)} confusable-phrase "
             f"clips), {cfg['steps']} steps, layer size {cfg['layer_size']}, max negative weight "
             f"{cfg['max_negative_weight']}.", "",
             f"* Validation set: openWakeWord `validation_set_features.npy`, {ours['val_hours']:.1f} h "
             "(also used by train.py to pick the checkpoint, so slightly optimistic for our model).",
             f"* Held-out: {ours['heldout_hours']:.1f} h of AudioSet eval clips never used in training "
             f"({ours['heldout_speech_hours']:.1f} h labelled speech/TV/chatter/crowd).",
             f"* Recall: augmented (noise, reverb) synthetic test clips of each model's own phrase "
             f"({ours['n_positives']} for {cfg['model_name']}).",
             f"* False accepts are wake events with a {bdh.get('debounce_seconds', 2.0):g} s debounce, as in the app.",
             ""]
    for name, res in results.items():
        lines += [table(name, res), ""]
    lines += [f"**Recommended threshold for {cfg['model_name']}: {rec:.2f}** (lowest tested threshold with "
              "≤ 0.5 false accepts/hour on both the validation and held-out sets).", ""]
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
