"""Copies of a real clip must land in different augment_clips batches (blocker: shared per-batch draws)."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import augment_parallel as ap  # noqa: E402
import build_arm  # noqa: E402


def copies(n_sources, n_copies, prefix="clip"):
    return [f"/d/{prefix}{i:03d}_{k:02d}.wav" for i in range(n_sources) for k in range(n_copies)]


def blocks(order, batch):
    return [order[i:i + batch] for i in range(0, len(order), batch)]


@pytest.mark.parametrize("n_sources,n_copies,batch", [(24, 50, 16), (37, 30, 16), (71, 10, 16), (5, 50, 16), (1, 3, 16)])
def test_no_source_twice_in_a_batch(n_sources, n_copies, batch):
    paths = copies(n_sources, n_copies)
    order, b = ap.distinct_source_order(paths, batch, "seed/x")
    assert b == min(batch, n_sources)
    assert sorted(order) == sorted(paths)
    for blk in blocks(order, b):
        srcs = [ap.source_of(p) for p in blk]
        assert len(srcs) == len(set(srcs))
    # Only the last block may be short, so the blocks are the batches augment_clips sees.
    assert all(len(blk) == b for blk in blocks(order, b)[:-1])


def test_shards_are_whole_batches():
    order, b = ap.distinct_source_order(copies(24, 50), 16, "s")
    parts = ap.shards(order, b, workers=40)
    assert sum(parts, []) == order
    assert all(len(p) % b == 0 for p in parts[:-1])
    # Every batch inside every shard still has distinct sources.
    for part in parts:
        for blk in blocks(part, b):
            assert len({ap.source_of(p) for p in blk}) == len(blk)


def test_deterministic_and_seed_dependent():
    paths = copies(10, 5)
    assert ap.distinct_source_order(paths, 4, "a") == ap.distinct_source_order(list(reversed(paths)), 4, "a")
    assert ap.distinct_source_order(paths, 4, "a")[0] != ap.distinct_source_order(paths, 4, "b")[0]


def test_source_of():
    assert ap.source_of("/x/mi-123_07.wav") == "mi-123"
    assert ap.source_of("/x/a_b_c_00.wav") == "a_b_c"
    assert ap.source_of("/x/plain.wav") == "plain"


def test_very_unequal_counts_rejected():
    paths = copies(1, 40, "big") + copies(20, 1, "small")
    with pytest.raises(ValueError):
        ap.distinct_source_order(paths, 16, "s")


def test_concat_shuffles_rows(tmp_path):
    piper = np.zeros((1000, 16, 96), dtype=np.float32)
    real = np.ones((200, 16, 96), dtype=np.float32)
    n = build_arm.concat(tmp_path / "a.npy", [piper, real], [7, 1])
    out = np.load(tmp_path / "a.npy")
    assert n == 1200 and out.shape == (1200, 16, 96)
    is_real = out[:, 0, 0] == 1
    assert is_real.sum() == 200  # same multiset of rows
    # Real rows are spread through the file, not a burst at the end: every 100-row window has some.
    assert all(is_real[i:i + 100].any() for i in range(0, 1200, 100))
    again = build_arm.concat(tmp_path / "b.npy", [piper, real], [7, 1], chunk=7)
    assert np.array_equal(np.load(tmp_path / "b.npy"), out)
    build_arm.concat(tmp_path / "c.npy", [piper, real], [8, 1])
    assert not np.array_equal(np.load(tmp_path / "c.npy"), out)
    assert again == n
