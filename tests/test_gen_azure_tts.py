"""TTS resume verifies every request's clips and refuses directories it did not make."""
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gen_azure_tts as g  # noqa: E402

VOICES = [{"name": n, "locale": n[:5], "gender": "x", "styles": []} for n in (
    "en-US-AvaNeural", "en-US-AvaMultilingualNeural", "en-GB-AvaNeural", "en-US-AndrewNeural",
    "en-US-AndrewMultilingualNeural", "en-GB-RyanNeural", "en-AU-NatashaNeural", "en-IN-NeerjaNeural",
    "en-CA-ClaraNeural", "en-IE-ConnorNeural")]


def fake_synth(region, key, body):
    n = len(re.findall(r"<voice ", body))
    tone = (3000 * np.sin(np.arange(8000) * 0.05)).astype(np.int16)
    gap = np.zeros(int(1.4 * g.SR), dtype=np.int16)
    return np.concatenate([np.concatenate([gap[:len(gap) // 2], tone, gap[:len(gap) // 2]]) for _ in range(n)])


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    monkeypatch.setenv("AZURE_SPEECH_KEY", "test")
    monkeypatch.setattr(g, "load_voices", lambda region, key: VOICES)
    monkeypatch.setattr(g, "synth", fake_synth)
    monkeypatch.setattr(g.time, "sleep", lambda s: None)


ARGS = ["--positives", "30", "--negatives", "30", "--per-request", "8", "--min-interval", "0"]


def zip_names(out):
    with zipfile.ZipFile(out / "azure_tts.zip") as z:
        return sorted(z.namelist())


def test_family():
    assert g.family("en-US-AvaMultilingualNeural") == g.family("en-GB-AvaNeural") == "ava"
    assert g.family("en-US-AndrewNeural") == "andrew"


def test_test_voices_are_whole_families():
    import random
    test = g.test_voice_names(VOICES, 0.2, random.Random(1))
    fams = {g.family(n) for n in test}
    assert test == {v["name"] for v in VOICES if g.family(v["name"]) in fams}


def test_interrupted_request_is_redone(tmp_path, monkeypatch):
    clean = tmp_path / "clean"
    g.main([str(clean)] + ARGS)
    want = zip_names(clean)
    assert len(want) > 0

    out = tmp_path / "resumed"
    real_write = g.write_wav
    calls = {"n": 0}

    def crash_mid_request(path, samples):
        calls["n"] += 1
        if calls["n"] == 13:  # second request, after some of its clips are on disk
            raise KeyboardInterrupt
        real_write(path, samples)

    monkeypatch.setattr(g, "write_wav", crash_mid_request)
    with pytest.raises(KeyboardInterrupt):
        g.main([str(out)] + ARGS)
    partial = sorted(p.name for p in out.glob("*/*/azure_*_0001_*.wav"))
    assert partial  # request 1 was cut off with files written

    # A truncated clip from a finished request is also redone.
    first = json.loads((out / "meta.jsonl").read_text().splitlines()[0])
    (out / first["file"]).write_bytes(b"RIFF")

    monkeypatch.setattr(g, "write_wav", real_write)
    g.main([str(out)] + ARGS)
    assert zip_names(out) == want
    rows = [json.loads(line) for line in (out / "meta.jsonl").read_text().splitlines()]
    files = [r["file"] for r in rows if not r.get("done")]
    assert len(files) == len(set(files))
    assert json.loads((out / "summary.json").read_text())["counts"] == json.loads(
        (clean / "summary.json").read_text())["counts"]


def test_changed_arguments_refused(tmp_path):
    g.main([str(tmp_path)] + ARGS)
    with pytest.raises(SystemExit, match="other arguments"):
        g.main([str(tmp_path)] + ARGS + ["--seed", "5"])


def test_foreign_directory_refused(tmp_path):
    (tmp_path / "train" / "positive").mkdir(parents=True)
    (tmp_path / "train" / "positive" / "old.wav").write_bytes(b"x")
    with pytest.raises(SystemExit, match="run.json"):
        g.main([str(tmp_path)] + ARGS)


def test_stale_wav_refused(tmp_path):
    g.main([str(tmp_path)] + ARGS)
    (tmp_path / "train" / "positive" / "stray.wav").write_bytes(b"x")
    with pytest.raises(SystemExit, match="not in meta.jsonl"):
        g.main([str(tmp_path)] + ARGS)
