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
name of each row). openWakeWord's ``augment_clips`` draws pitch shift, band-stop,
coloured noise, background noise and the room impulse response once per batch,
so two copies of one real clip (``<id>_<k>.wav``) in the same batch would share
those draws. Real-clip sets (``real_*``) are therefore ordered by :func:`distinct_source_order`:
every batch-aligned block of rows holds at most one copy of each source clip
(with a batch size of at most the number of sources), so each copy gets its own
noise, reverb, pitch, gain, EQ and time shift. Shards are whole batches, so the
blocks are the batches ``augment_clips`` sees. ``--only-extra`` skips the four
standard sets. Other extra sets are shuffled with a fixed seed.
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import re
import zlib
from pathlib import Path

import numpy as np
import yaml

SETS = ("positive_train", "negative_train", "positive_test", "negative_test")


COPY = re.compile(r"^(?P<id>.+)_(?P<k>\d+)$")


def source_of(path):
    """The source clip of a copy ``<id>_<k>.wav`` (the file stem when it has no copy suffix)."""
    stem = Path(path).stem
    m = COPY.match(stem)
    return m["id"] if m else stem


def distinct_source_order(paths, batch, seed):
    """``(ordered paths, batch size)`` with no source twice in any batch-aligned block.

    The batch size is capped at the number of sources. Blocks are filled greedily
    from the sources with the most copies left (random tie-break), which keeps
    the copy counts balanced, so only the last block can come up short.
    """
    rng = random.Random(seed)
    left = {}
    for p in sorted(paths):
        left.setdefault(source_of(p), []).append(p)
    for copies in left.values():
        rng.shuffle(copies)
    if not left:
        return [], batch
    batch = max(1, min(batch, len(left)))
    order = []
    while left:
        keys = list(left)
        rng.shuffle(keys)
        keys.sort(key=lambda k: -len(left[k]))
        block = keys[:batch]
        if len(block) < batch and sum(len(v) for v in left.values()) > len(block):
            # Only a short last block keeps the blocks batch-aligned. Equal copy counts per
            # source (prepare_real.py writes the same number for every clip of a class) stay
            # within one of each other here, so this needs very unequal counts.
            raise ValueError("copy counts per source too unequal for distinct-source batches")
        for k in block:
            order.append(left[k].pop())
            if not left[k]:
                del left[k]
    return order, batch


def shards(paths, batch, workers):
    """Split ``paths`` into shards of whole batches (only the last may be short)."""
    size = max(batch * 8, -(-len(paths) // (workers * 4)))
    size -= size % batch
    return [paths[i:i + size] for i in range(0, len(paths), size)]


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
            (name, clip_paths(base / name) * rounds, "{}_features_{}.npy".format(*name.split("_")), batch)
            for name in SETS]
        for spec in args.extra:
            name, d = spec.split("=", 1)
            if name.startswith("real_"):  # <id>_<k>.wav copies of real clips (prepare_real.py)
                paths, set_batch = distinct_source_order(clip_paths(d), batch, f"{args.seed}/{name}")
            else:
                paths, set_batch = clip_paths(d), batch
                random.Random(f"{args.seed}/{name}").shuffle(paths)
            sets.append((name, paths, f"{name}_features.npy", set_batch))
        for name, paths, feature_file, set_batch in sets:
            if not paths:
                print(f"{name}: no clips, skipped", flush=True)
                continue
            jobs = [(part, length, str(base / f".{name}.{k:04d}.npy"), backgrounds, rirs, set_batch,
                     zlib.crc32(f"{name}/{k}".encode()))
                    for k, part in enumerate(shards(paths, set_batch, args.workers))]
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
