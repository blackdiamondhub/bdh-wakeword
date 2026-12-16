"""Build one training arm's feature directory and config from the shared features.

An arm (``bdh.arms`` entry) is a recipe on top of the shared stages:

  name:      e.g. v3a; output goes to ./output_<name>/ and out/<name>/
  real_data: optional overrides of bdh.real_data's *_repeat values (copies per real clip)
  extra:     true to add the Azure TTS clips (``azure_positive``/``azure_negative`` features)

``./output_<name>/<model_name>/`` gets ``positive_features_train.npy`` = the Piper
positives + the first N augmented copies of each real positive (+ Azure
positives), and ``negative_features_train.npy`` = the Piper adversarial
negatives + the first N copies of each real false wake / near miss / other-word
wake (+ Azure negatives). Everything else (test features, test clips) is
symlinked from the shared directory, so all arms validate and evaluate on the
same data. Without ``bdh.arms`` there is one implicit arm, ``main``.

Usage: build_arm.py <config.yaml> <arm name> <arm config out.yaml>
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from prepare_real import KINDS, repeats_for  # noqa: E402

REAL_SETS = {"positive": "real_positive", "other_wake": "real_other_wake",
             "false_wake": "real_false_wake", "near_miss": "real_near_miss"}
COPY = re.compile(r"^(?P<id>.+)_(?P<k>\d+)\.wav$")


def arms(cfg):
    return (cfg.get("bdh") or {}).get("arms") or [{"name": "main"}]


def select(base, set_name, n):
    """Rows of <set_name>_features.npy whose copy index is < n."""
    f = base / f"{set_name}_features.npy"
    if not f.exists() or n <= 0:
        return None, 0, 0
    files = json.loads((base / f"{set_name}_files.json").read_text())
    rows = [i for i, name in enumerate(files) if int(COPY.match(name)["k"]) < n]
    clips = {COPY.match(files[i])["id"] for i in rows}
    return (np.load(f, mmap_mode="r")[rows] if rows else None), len(rows), len(clips)


def concat(dest, parts, seed, chunk=8192):
    """Write the rows of ``parts`` to ``dest`` in a seeded random order.

    train.py reads each feature file sequentially, a batch at a time, so the
    real and extra rows appended after the Piper rows would otherwise arrive in
    bursts at the end of every pass instead of mixed into each batch.
    """
    parts = [p for p in parts if p is not None and len(p)]
    shape = (sum(len(p) for p in parts), *parts[0].shape[1:])
    rows = np.concatenate([np.asarray(p, dtype=np.float32) for p in parts])
    perm = np.random.default_rng(seed).permutation(shape[0])
    out = np.lib.format.open_memmap(dest, mode="w+", dtype=np.float32, shape=shape)
    for i in range(0, shape[0], chunk):
        out[i:i + chunk] = rows[perm[i:i + chunk]]
    out.flush()
    return shape[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("arm")
    ap.add_argument("arm_config")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    arm = next(a for a in arms(cfg) if a["name"] == args.arm)
    real = (cfg.get("bdh") or {}).get("real_data") or {}
    reps = repeats_for({**real, **(arm.get("real_data") or {})})
    shared = Path(cfg["output_dir"]).resolve() / cfg["model_name"]
    out_dir = Path(f"output_{arm['name']}").resolve()
    base = out_dir / cfg["model_name"]
    base.mkdir(parents=True, exist_ok=True)
    for p in shared.iterdir():
        if p.name in ("positive_features_train.npy", "negative_features_train.npy") or p.name.startswith("."):
            continue
        link = base / p.name
        if not link.exists():
            os.symlink(p, link)

    summary = {"arm": arm["name"], "repeats": reps, "extra": bool(arm.get("extra"))}
    pos = [np.load(shared / "positive_features_train.npy", mmap_mode="r")]
    neg = [np.load(shared / "negative_features_train.npy", mmap_mode="r")]
    summary["piper_positive"], summary["piper_negative"] = len(pos[0]), len(neg[0])
    for kind in KINDS:
        feats, n_rows, n_clips = select(shared, REAL_SETS[kind], reps[kind])
        (pos if kind == "positive" else neg).append(feats)
        summary[f"real_{kind}"] = {"clips": n_clips, "rows": n_rows}
    if arm.get("extra"):
        for kind, lst in (("positive", pos), ("negative", neg)):
            f = shared / f"azure_{kind}_features.npy"
            if not f.exists():
                raise SystemExit(f"arm {arm['name']} wants the extra clips but {f.name} is missing (-ExtraClips?)")
            lst.append(np.load(f, mmap_mode="r"))
            summary[f"azure_{kind}"] = len(lst[-1])
    seed = int((cfg.get("bdh") or {}).get("seed", 0))
    summary["positive_rows"] = concat(base / "positive_features_train.npy", pos, [seed, 1])
    summary["negative_rows"] = concat(base / "negative_features_train.npy", neg, [seed, 2])
    summary["shuffled_seed"] = seed

    arm_cfg = dict(cfg)
    arm_cfg["output_dir"] = f"./output_{arm['name']}"
    arm_cfg["bdh"] = {**cfg["bdh"], "arm": arm["name"]}
    with open(args.arm_config, "w") as f:
        yaml.safe_dump(arm_cfg, f, sort_keys=False)
    (out_dir / "arm.json").write_text(json.dumps(summary, indent=1))
    print("arm:", json.dumps(summary))


if __name__ == "__main__":
    main()
