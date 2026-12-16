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


def zip_bytes(out):
    with zipfile.ZipFile(out / "azure_tts.zip") as z:
        return {n: z.read(n) for n in sorted(z.namelist())}


def meta(out):
    return [json.loads(line) for line in (out / "meta.jsonl").read_text().splitlines() if line.strip()]


@pytest.fixture
def clean(tmp_path):
    out = tmp_path / "clean"
    g.main([str(out)] + ARGS)
    return out


def test_service_failure_is_not_marked_done(tmp_path, monkeypatch, clean):
    out = tmp_path / "out"
    calls = {"n": 0}

    def flaky(region, key, body):
        calls["n"] += 1
        if 3 <= calls["n"] <= 3 + 8:  # request 2 and all its one-by-one fallbacks
            raise RuntimeError("HTTP 429: too many requests")
        return fake_synth(region, key, body)

    monkeypatch.setattr(g, "synth", flaky)
    with pytest.raises(SystemExit, match="incomplete"):
        g.main([str(out)] + ARGS)
    assert 2 not in {r["batch"] for r in meta(out) if r.get("done")}
    assert not list(out.glob("*/*/azure_*_0002_*.wav"))
    assert not (out / "azure_tts.zip").exists()

    monkeypatch.setattr(g, "synth", fake_synth)
    g.main([str(out)] + ARGS)
    assert zip_bytes(out) == zip_bytes(clean)


def test_partial_fallback_is_not_marked_done(tmp_path, monkeypatch, clean):
    out = tmp_path / "out"
    calls = {"n": 0}

    def unsplittable_then_one_fails(region, key, body):
        calls["n"] += 1
        if calls["n"] in (1, 2):  # request 0 twice: one segment too few -> one-by-one fallback
            return fake_synth(region, key, body)[: -int(2.3 * g.SR)]
        if calls["n"] == 5:  # third utterance of the fallback
            raise RuntimeError("HTTP 500")
        return fake_synth(region, key, body)

    monkeypatch.setattr(g, "synth", unsplittable_then_one_fails)
    with pytest.raises(SystemExit, match="incomplete"):
        g.main([str(out)] + ARGS)
    assert 0 not in {r["batch"] for r in meta(out) if r.get("done")}
    assert not list(out.glob("*/*/azure_*_0000_*.wav"))
    monkeypatch.setattr(g, "synth", fake_synth)
    g.main([str(out)] + ARGS)
    assert zip_bytes(out) == zip_bytes(clean)


def test_short_clip_fails_the_request(tmp_path, monkeypatch):
    def one_short(region, key, body):
        a = fake_synth(region, key, body)
        if body.count("<voice ") == 8:
            a[int(0.7 * g.SR) + 1000:int(0.7 * g.SR) + 8000] = 0  # first utterance ~60 ms
        return a

    monkeypatch.setattr(g, "synth", one_short)
    with pytest.raises(SystemExit, match="incomplete"):
        g.main([str(tmp_path)] + ARGS)


@pytest.mark.parametrize("damage", ["header_intact_truncation", "same_length_corruption", "row_missing"])
def test_damaged_finished_request_is_redone(tmp_path, clean, damage):
    out = tmp_path / "out"
    g.main([str(out)] + ARGS)
    rows = [r for r in meta(out) if not r.get("done")]
    victim = rows[3]
    path = out / victim["file"]
    data = path.read_bytes()
    if damage == "header_intact_truncation":
        path.write_bytes(data[: 44 + (len(data) - 44) // 2])  # header still claims every frame
        with __import__("wave").open(str(path)) as w:
            assert w.getnframes() == victim["frames"]
    elif damage == "same_length_corruption":
        b = bytearray(data)
        b[-100] ^= 0xFF
        path.write_bytes(bytes(b))
    else:
        lines = [line for line in (out / "meta.jsonl").read_text().splitlines()
                 if json.loads(line).get("file") != victim["file"]]
        (out / "meta.jsonl").write_text("\n".join(lines) + "\n")
    assert g.clip_check(path) != (victim["frames"], victim["sha256"]) or damage == "row_missing"
    g.main([str(out)] + ARGS)
    assert zip_bytes(out) == zip_bytes(clean)
    assert path.read_bytes() == (clean / victim["file"]).read_bytes()


def test_done_record_without_rows_is_redone(tmp_path, clean):
    out = tmp_path / "out"
    g.main([str(out)] + ARGS)
    kept = [line for line in (out / "meta.jsonl").read_text().splitlines()
            if json.loads(line).get("done") or json.loads(line)["batch"] != 1]
    (out / "meta.jsonl").write_text("\n".join(kept) + "\n")
    for f in out.glob("*/*/azure_*_0001_*.wav"):
        f.unlink()
    g.main([str(out)] + ARGS)  # was a KeyError
    assert zip_bytes(out) == zip_bytes(clean)


def test_old_done_record_without_file_list_is_redone(tmp_path, clean):
    out = tmp_path / "out"
    g.main([str(out)] + ARGS)
    lines = []
    for line in (out / "meta.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("done") and r["batch"] == 0:
            r = {"batch": 0, "done": True}
        lines.append(json.dumps(r))
    (out / "meta.jsonl").write_text("\n".join(lines) + "\n")
    batches_done = {r["batch"] for r in meta(out) if r.get("done") and "files" in r}
    assert 0 not in batches_done
    g.main([str(out)] + ARGS)
    assert zip_bytes(out) == zip_bytes(clean)
    assert any(r.get("done") and r["batch"] == 0 and r.get("files") for r in meta(out))
