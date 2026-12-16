"""Augment the generated clips and compute openWakeWord features, in parallel.

Does what ``openwakeword/train.py --augment_clips`` does (same ``augment_clips``
augmentations, same total clip length rule, same feature extractor), but shards
the clips over CPU worker processes: train.py runs the augmentation in a single
Python generator, which takes hours for ~130k clips.

Writes ``positive_features_{train,test}.npy`` and
``negative_features_{train,test}.npy`` into ``<output_dir>/<model_name>/`` where
``train.py --train_model`` expects them.

``--extra NAME=DIR`` (repeatable) also augments every WAV in DIR into
``<output_dir>/<model_name>/NAME_features.npy`` (+ ``NAME_files.json``, the file
name of each row). Extra sets are shuffled with a fixed seed first: torch
augmentations such as pitch shift and background noise draw once per batch, so
the repeated copies of one real clip (adjacent by name) would otherwise share
those draws. Shuffled, each copy gets its own noise, reverb, gain, EQ and time
shift. ``--only-extra`` skips the four standard sets.
"""
import argparse
import json
import random
import multiprocessing as mp
import os
import zlib
from pathlib import Path

import numpy as np
import yaml

SETS = ("positive_train", "negative_train", "positive_test", "negative_test")


def clip_paths(directory):
    return sorted(str(p) for p in Path(directory).glob("*.wav"))


def total_length(positive_test_dir, n=200):
    """train.py's rule: ~median clip length + 750 ms, at least 2 s, snapped to 2 s when close."""
    import scipy.io.wavfile

    clips = clip_paths(positive_test_dir)
    rng = np.random.default_rng(0)
    durations = [len(scipy.io.wavfile.read(clips[i])[1]) for i in rng.integers(0, len(clips), n)]
    length = int(round(np.median(durations) / 1000) * 1000) + 12000
    if length < 32000 or abs(length - 32000) <= 4000:
        length = 32000
    return length


def _worker(job):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    import random

    import torch

    torch.set_num_threads(1)
    from openwakeword.data import augment_clips
    from openwakeword.utils import AudioFeatures

    paths, length, out_file, backgrounds, rirs, batch_size, seed = job
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    features = AudioFeatures(device="cpu", ncpu=1)
    shape = features.get_embedding_shape(length / 16000)
    out = np.lib.format.open_memmap(out_file, mode="w+", dtype=np.float32, shape=(len(paths), *shape))
    row = 0
    for audio in augment_clips(paths, total_length=length, batch_size=batch_size,
                               background_clip_paths=backgrounds, RIR_paths=rirs):
        emb = features.embed_clips(audio, batch_size=len(audio), ncpu=1)
        out[row:row + len(emb)] = emb
        row += len(emb)
    out.flush()
    return out_file, row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--extra", action="append", default=[], metavar="NAME=DIR")
    ap.add_argument("--only-extra", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    base = Path(cfg["output_dir"]).resolve() / cfg["model_name"]
    rirs = [str(p) for d in cfg["rir_paths"] for p in Path(d).iterdir()]
    dup = cfg.get("background_paths_duplication_rate") or []
    if len(dup) != len(cfg["background_paths"]):
        dup = [1] * len(cfg["background_paths"])
    backgrounds = []
    for d, n in zip(cfg["background_paths"], dup):
        backgrounds += [str(p) for p in Path(d).iterdir()] * n
    length = total_length(base / "positive_test")
    rounds = int(cfg.get("augmentation_rounds", 1))
    batch = int(cfg.get("augmentation_batch_size", 16))
    print(f"total_length={length} samples, {len(backgrounds)} background clips, {len(rirs)} RIRs, "
          f"{args.workers} workers", flush=True)

    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, maxtasksperchild=1) as pool:
        sets = [] if args.only_extra else [
            (name, clip_paths(base / name) * rounds, "{}_features_{}.npy".format(*name.split("_"))) for name in SETS]
        for spec in args.extra:
            name, d = spec.split("=", 1)
            paths = clip_paths(d)
            random.Random(f"{args.seed}/{name}").shuffle(paths)
            sets.append((name, paths, f"{name}_features.npy"))
        for name, paths, feature_file in sets:
            if not paths:
                print(f"{name}: no clips, skipped", flush=True)
                continue
            shard = max(batch * 8, -(-len(paths) // (args.workers * 4)))
            shard -= shard % batch
            jobs = []
            for k, i in enumerate(range(0, len(paths), shard)):
                jobs.append((paths[i:i + shard], length, str(base / f".{name}.{k:04d}.npy"),
                             backgrounds, rirs, batch, zlib.crc32(f"{name}/{k}".encode())))
            parts = []
            for done, (part, rows) in enumerate(pool.imap(_worker, jobs), 1):
                parts.append((part, rows))
                print(f"{name}: {done}/{len(jobs)} shards", flush=True)
            out_file = base / feature_file
            total = sum(rows for _, rows in parts)
            if total != len(paths):  # *_files.json maps rows to clips; a drop would misalign it
                raise SystemExit(f"{name}: {total} feature rows for {len(paths)} clips")
            first = np.load(parts[0][0], mmap_mode="r")
            out = np.lib.format.open_memmap(out_file, mode="w+", dtype=np.float32,
                                            shape=(total, *first.shape[1:]))
            row = 0
            for part, rows in parts:
                out[row:row + rows] = np.load(part, mmap_mode="r")[:rows]
                row += rows
                os.remove(part)
            out.flush()
            (base / f"{name}_files.json").write_text(json.dumps([Path(p).name for p in paths]))
            print(f"{out_file.name}: {out.shape}", flush=True)


if __name__ == "__main__":
    main()
