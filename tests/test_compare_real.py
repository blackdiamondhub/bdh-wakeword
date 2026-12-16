"""The replay's gate and stream layout match the voice app's Session (pure parts; no ONNX)."""
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import compare_real as cr  # noqa: E402


class FakeDetector:
    """Scores each 1280-sample chunk with its max |sample| / 1000, buffering like voice.detector."""

    def __init__(self, word):
        self._pending = np.empty(0, dtype=np.int16)

    @property
    def buffered(self):
        return len(self._pending)

    def feed(self, pcm):
        data = np.concatenate((self._pending, pcm))
        n = len(data) // cr.CHUNK * cr.CHUNK
        self._pending = data[n:]
        return [float(np.abs(data[i:i + cr.CHUNK]).max()) / 1000 for i in range(0, n, cr.CHUNK)]


FAKE = types.SimpleNamespace(Detector=FakeDetector)


def test_trace_positions_are_chunk_ends():
    audio = np.zeros(cr.CHUNK * 5 + 100, dtype=np.int16)
    audio[cr.CHUNK * 2 + 7] = 900  # in the third chunk
    tr = cr.trace(FAKE, "w", audio)
    assert [at for at, _ in tr] == [cr.CHUNK * (i + 1) for i in range(5)]
    assert tr[2][1] == 0.9 and max(s for _, s in tr) == 0.9


def test_wakes_debounce_in_audio_time():
    step = cr.CHUNK
    tr = [(step * (i + 1), 0.9) for i in range(60)]  # 4.8 s of high scores
    w = cr.wakes(tr, 0.5)
    assert w[0] == step
    assert all(b - a >= cr.DEBOUNCE_SECONDS * cr.SR for a, b in zip(w, w[1:]))
    assert w == [step, step * 26, step * 51]  # 0.08 s, 2.08 s, 4.08 s
    assert cr.wakes(tr, 0.95) == []


def test_stream_layout_and_phase():
    clip = np.full(8000, 5, dtype=np.int16)
    ctx = np.arange(1, 101, dtype=np.int16)
    audio, a, b = cr.stream(clip, ctx, 240, 3.0, 1.0)
    assert a == 3 * cr.SR + 240 and b == a + 8000 and len(audio) == b + cr.SR
    assert np.all(audio[a:b] == 5)
    assert audio[b] == ctx[a % len(ctx)]  # the context continues after the clip
    silent, _, _ = cr.stream(clip, np.zeros(1, dtype=np.int16), 0, 1.0, 1.0)
    assert not silent[:cr.SR].any()


def test_room_tone_is_quietest_stretch_mirrored():
    x = np.concatenate([np.full(16000, 3000), np.full(8000, 10), np.full(16000, 3000)]).astype(np.int16)
    rt = cr.room_tone(x, 0.4)
    assert len(rt) == 2 * 6400 and np.abs(rt).max() == 10
    assert np.array_equal(rt[:6400], rt[6400:][::-1])
