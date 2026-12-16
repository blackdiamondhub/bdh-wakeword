"""Compare wake models on real hub clips through the voice app's streaming path.

Each clip is replayed the way a screen streams it to the hub and the hub handles
it (``voice/listen.py``):

* 20 ms frames (320 samples) into one ``voice.detector.Detector`` per model, which
  scores every 80 ms chunk;
* a wake fires when ``score >= threshold`` and the last wake is at least
  ``DEBOUNCE_SECONDS`` (2 s) of audio earlier, with ``at_sample`` computed as
  ``Session.process`` does (``--verify-session`` checks the replica against
  ``voice.listen.Session`` itself);
* before the clip, ``--preroll`` seconds of context so the detector's buffers hold
  ordinary audio (as on a hub that has been listening), then the clip, then
  ``--postroll`` seconds of the same context.

Where the 80 ms chunk boundaries fall in the clip changes the scores, so each clip
is replayed at ``--phases`` alignments (the pre-roll is lengthened by 0, 80, 160 ...
samples up to one chunk) and in two contexts: digital silence and room tone (the
clip's own quietest stretch, mirrored and repeated). A clip is *accepted* in one
replay when a wake fires between its start and the end of the post-roll.

Reported per model, threshold and class, as counts of clips:

* **worst**: true wakes accepted in every replay; negatives accepted in any replay;
* **mean**: clips accepted, averaged over the replays;
* **events**: wakes per clip, averaged over the replays (with the 2 s debounce);
* **preroll_fa**: wakes in the context before any clip (should be 0).

  --heldout DIR     held-out clips: DIR/meta.json (id, site, class, word, file) from the
                    seeded split; classes "true", "false_fired", "near_miss"
  --train-zip ZIP   optional: the training export, as a fit check (overfitting guard)
  --azure-test DIR  optional: gen_azure_tts.py's test/{positive,negative} (silence only,
                    --azure-phases alignments)
  --model NAME=ONNX (repeatable) the models to compare

Usage (numpy, onnxruntime, scipy, pyyaml; --verify-session also django and websockets):
  compare_real.py --voice <bdh-app-voice>/voice --heldout heldout \\
      --model v2=hey_juniper_v2.onnx --model v4=hey_juniper_v4.onnx --out replay.json
"""
import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import types
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from prepare_real import classify, read_audio  # noqa: E402

THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
KIND_TO_CLASS = {"positive": "true", "false_wake": "false_fired", "near_miss": "near_miss"}
SR = 16000
FRAME = 320  # 20 ms, what a screen sends
CHUNK = 1280
DEBOUNCE_SECONDS = 2.0

_det = None  # voice.detector in each worker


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


def room_tone(samples, seconds=0.4):
    """The clip's quietest ``seconds`` (by RMS), mirrored back and forth so it repeats without clicks."""
    n = int(seconds * SR)
    x = np.asarray(samples, dtype=np.float32)
    if len(x) <= n:
        seg = x
    else:
        hop = SR // 50
        energy = np.convolve(x ** 2, np.ones(n), "valid")[::hop]
        i = int(np.argmin(energy)) * hop
        seg = x[i:i + n]
    return np.concatenate([seg, seg[::-1]]).astype(np.int16)


def tile(seg, n, offset=0):
    if n <= 0:
        return np.empty(0, dtype=np.int16)
    if not len(seg) or not np.any(seg):
        return np.zeros(n, dtype=np.int16)
    reps = -(-(n + offset) // len(seg))
    return np.tile(seg, reps)[offset:offset + n]


def stream(samples, context, phase, preroll, postroll):
    """``(audio, clip_start, clip_end)``: context, the clip, context (int16)."""
    pre = int(preroll * SR) + phase
    post = int(postroll * SR)
    audio = np.concatenate([tile(context, pre), np.asarray(samples, dtype=np.int16), tile(context, post, pre)])
    return audio, pre, pre + len(samples)


def trace(det_module, word, audio):
    """``[(at_sample, score)]`` for every scored chunk, feeding 20 ms frames like a screen.

    ``at_sample`` is ``Session.process``'s: the stream position where the chunk ended.
    """
    det = det_module.Detector(word)
    out = []
    pos = 0
    for i in range(0, len(audio), FRAME):
        frame = audio[i:i + FRAME]
        pending = det.buffered
        for k, score in enumerate(det.feed(frame)):
            out.append((pos - pending + (k + 1) * CHUNK, score))
        pos += len(frame)
    return out


def wakes(tr, threshold, debounce=DEBOUNCE_SECONDS):
    """The wake positions ``Session.process`` would produce from a trace."""
    last, out = None, []
    for at, score in tr:
        if score >= threshold and (last is None or at - last >= debounce * SR):
            last = at
            out.append(at)
    return out


def _init(voice_dir, models):
    global _det
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _det = load_detector(voice_dir, models)


def _replay(job):
    """One clip, all its replays, all models: ``{model: [[(at, score)...] per replay]}`` + replay bounds."""
    key, samples, phases, contexts, preroll, postroll, models = job
    ctx = {"silence": np.zeros(1, dtype=np.int16), "room": room_tone(samples)}
    out = {"key": key, "replays": [], "traces": {m: [] for m in models}}
    for c in contexts:
        for ph in phases:
            audio, a, b = stream(samples, ctx[c], ph, preroll, postroll)
            out["replays"].append({"context": c, "phase": ph, "start": a, "end": b, "stop": len(audio)})
            for m in models:
                out["traces"][m].append(trace(_det, m, audio))
    return out


def score(result, thresholds):
    """Per replay, per threshold: (accepted, events in clip window, wakes in pre-roll)."""
    per = {}
    for m, traces in result["traces"].items():
        per[m] = {}
        for t in thresholds:
            rows = []
            for rp, tr in zip(result["replays"], traces):
                w = wakes(tr, t)
                inside = [x for x in w if rp["start"] < x <= rp["stop"]]
                rows.append((bool(inside), len(inside), sum(1 for x in w if x <= rp["start"])))
            per[m][f"{t:.2f}"] = rows
    return per


def summarise(clips, scored, thresholds, models):
    """{model: {thr: {group: {n, worst, mean, events, preroll_fa}}}} over groups like 'heldout/true'."""
    out = {}
    for m in models:
        out[m] = {}
        for t in thresholds:
            tk = f"{t:.2f}"
            groups = {}
            for c in clips:
                rows = scored[c["key"]][m][tk]
                acc = [r[0] for r in rows]
                positive = c["class"] == "true"
                for g in (f"{c['set']}/{c['class']}", f"{c['set']}/{c['site']}/{c['class']}"):
                    s = groups.setdefault(g, {"n": 0, "worst": 0, "mean": 0.0, "events": 0.0, "preroll_fa": 0})
                    s["n"] += 1
                    s["worst"] += int(all(acc) if positive else any(acc))
                    s["mean"] += float(np.mean(acc))
                    s["events"] += float(np.mean([r[1] for r in rows]))
                    s["preroll_fa"] += sum(r[2] for r in rows)
            for s in groups.values():
                s["mean"] = round(s["mean"], 2)
                s["events"] = round(s["events"], 2)
            out[m][tk] = dict(sorted(groups.items()))
    return out


class _StubSDK:
    """Import finder that serves ``bdh_sdk`` and any ``bdh_sdk.*`` as permissive stub modules."""

    @staticmethod
    def module(name):
        mod = types.ModuleType(name)
        mod.__path__ = []

        def attr(attr_name, _name=name):
            if attr_name.startswith("__"):
                raise AttributeError(attr_name)
            sub = sys.modules.get(f"{_name}.{attr_name}")
            return sub if sub is not None else (lambda *a, **k: None)
        mod.__getattr__ = attr
        return mod

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "bdh_sdk" or fullname.startswith("bdh_sdk."):
            import importlib.util
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        return self.module(spec.name)

    def exec_module(self, module):
        pass


def stub_voice_app(tmp):
    """Make ``voice.listen`` importable outside the hub (its SDK, websockets, Django settings)."""
    sys.meta_path.insert(0, _StubSDK())
    import importlib

    for sub in ("rpc", "tools", "secrets", "settings", "events"):
        mod = importlib.import_module(f"bdh_sdk.{sub}")
        setattr(sys.modules["bdh_sdk"], sub, mod)
    sys.modules["bdh_sdk.settings"].as_bool = bool
    sys.modules["bdh_sdk.settings"].normalize_text = lambda s, *a, **k: s
    sys.modules["bdh_sdk.secrets"].get = lambda *a, **k: ""
    import django
    from django.conf import settings

    if not settings.configured:
        settings.configure(VOICE_DATA_DIR=str(tmp), DATA_DIR=str(tmp))
        django.setup()


def verify_session(voice_dir, models, clips, thresholds, preroll, postroll, n=6):
    """Run ``voice.listen.Session.process`` on a few replays; its wake positions must match :func:`wakes`."""
    tmp = Path(tempfile.mkdtemp(prefix="compare_session_"))
    stub_voice_app(tmp)
    det = load_detector(voice_dir, models)
    from voice import listen

    assert listen.DEBOUNCE_SECONDS == DEBOUNCE_SECONDS and listen.CHUNK == CHUNK

    class Screen:
        ip, display, id, level = "127.0.0.1", "replay", "replay", 0.0

        def add_score(self, score, now=None):
            pass

    checked = mismatches = 0
    rng = np.random.default_rng(0)
    picks = [clips[i] for i in rng.choice(len(clips), min(n, len(clips)), replace=False)]
    for c in picks:
        for m in models:
            for t in thresholds:
                for ph in (0, 560):
                    audio, a, b = stream(c["samples"], np.zeros(1, dtype=np.int16), ph, preroll, postroll)
                    # A long clip of a positive: append it twice so the debounce is exercised.
                    audio = np.concatenate([audio, audio])
                    cfg = types.SimpleNamespace(word=m, threshold=t, collect_clips=False, collect_threshold=t,
                                                save_clips=False)
                    s = listen.Session(Screen(), cfg)
                    got = []
                    for i in range(0, len(audio), FRAME):
                        if s.process(audio[i:i + FRAME].astype("<i2").tobytes()):
                            got.append(s._last_wake)
                    want = wakes(trace(det, m, audio), t)
                    checked += 1
                    if got != want:
                        mismatches += 1
                        print(f"session mismatch {c['key']} {m} {t} {ph}: {got} vs {want}", flush=True)
    return {"checked": checked, "mismatches": mismatches}


def load_clips(args, det_read_wav, positive_words):
    clips = []
    heldout = Path(args.heldout)
    for row in json.loads((heldout / "meta.json").read_text()):
        clips.append({"set": "heldout", "class": row["class"], "site": row["site"], "id": row["id"],
                      "samples": det_read_wav(heldout / row["file"])})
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
                    clips.append({"set": "train", "class": KIND_TO_CLASS[kind], "site": r.get("site", "?"),
                                  "id": r.get("id", name), "samples": read_audio(zf.read(name))})
    if args.azure_test:
        for cls in ("positive", "negative"):
            for p in sorted((Path(args.azure_test) / cls).glob("*.wav")):
                clips.append({"set": "azure_test", "class": "true" if cls == "positive" else "near_miss",
                              "site": "tts", "id": p.stem, "samples": det_read_wav(p)})
    for i, c in enumerate(clips):
        c["key"] = f"{c['set']}:{c['id']}:{i}"
    return clips


def table(summary, models, set_name, thresholds, field):
    keys = [f"{set_name}/{c}" for c in ("true", "false_fired", "near_miss")]
    first = summary[models[0]][f"{thresholds[0]:.2f}"]
    keys = [k for k in keys if k in first]
    if not keys:
        return ""
    lines = ["| model | thr | " + " | ".join(f"{k.split('/')[-1]} (n={first[k]['n']})" for k in keys) + " |",
             "|---|---|" + "---|" * len(keys)]
    for m in models:
        for t in thresholds:
            g = summary[m][f"{t:.2f}"]
            lines.append(f"| {m} | {t:.2f} | " + " | ".join(str(g[k][field]) if k in g else "-" for k in keys) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice", required=True, help="bdh-app-voice's voice/ package directory")
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--train-zip")
    ap.add_argument("--azure-test")
    ap.add_argument("--azure-models", help="comma-separated models to score on --azure-test (default: all)")
    ap.add_argument("--model", action="append", required=True, metavar="NAME=ONNX")
    ap.add_argument("--positive-words", default="hey_juniper")
    ap.add_argument("--phases", type=int, default=16, help="alignments per clip and context (step CHUNK/phases)")
    ap.add_argument("--azure-phases", type=int, default=4)
    ap.add_argument("--preroll", type=float, default=3.0)
    ap.add_argument("--postroll", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--verify-session", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    models = dict(m.split("=", 1) for m in args.model)
    names = list(models)
    det = load_detector(args.voice, models)
    clips = load_clips(args, det.read_wav, set(args.positive_words.split(",")))
    azure_models = args.azure_models.split(",") if args.azure_models else names

    def phases(n):
        return [round(i * CHUNK / n) for i in range(n)]

    jobs = []
    for c in clips:
        if c["set"] == "azure_test":
            jobs.append((c["key"], c["samples"], phases(args.azure_phases), ("silence",), args.preroll,
                         args.postroll, azure_models))
        else:
            jobs.append((c["key"], c["samples"], phases(args.phases), ("silence", "room"), args.preroll,
                         args.postroll, names))
    scored = {}
    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(args.voice, models)) as pool:
        for k, res in enumerate(pool.imap_unordered(_replay, jobs, chunksize=1)):
            scored[res["key"]] = score(res, THRESHOLDS)
            if k % 50 == 0:
                print(f"{k + 1}/{len(jobs)} clips replayed", flush=True)

    result = {"thresholds": list(THRESHOLDS), "phases": phases(args.phases), "azure_phases": phases(args.azure_phases),
              "contexts": ["silence", "room"], "preroll": args.preroll, "postroll": args.postroll, "models": models}
    real = [c for c in clips if c["set"] != "azure_test"]
    result["summary"] = summarise(real, scored, THRESHOLDS, names)
    az = [c for c in clips if c["set"] == "azure_test"]
    if az:
        result["azure_summary"] = summarise(az, scored, THRESHOLDS, azure_models)
    result["clips"] = {c["key"]: {"set": c["set"], "class": c["class"], "site": c["site"], "id": c["id"],
                                  "accepted": {m: {tk: [r[0] for r in rows] for tk, rows in v.items()}
                                               for m, v in scored[c["key"]].items()}}
                       for c in clips if c["set"] == "heldout"}
    if args.verify_session:
        result["session_check"] = verify_session(args.voice, models, [c for c in clips if c["set"] == "heldout"],
                                                 (0.5, 0.7), args.preroll, args.postroll)
        print("session check:", result["session_check"], flush=True)
    Path(args.out).write_text(json.dumps(result, indent=1))

    for set_name, summ, ms in (("heldout", result["summary"], names), ("train", result["summary"], names),
                               ("azure_test", result.get("azure_summary"), azure_models)):
        if not summ:
            continue
        for field in ("worst", "mean", "events"):
            t = table(summ, ms, set_name, THRESHOLDS, field)
            if t:
                print(f"\n### {set_name}: {field}\n\n{t}")
    print("\nwakes in the pre-roll context (all replays, held-out + train):")
    for m in names:
        print(f"  {m}: " + ", ".join(
            f"{tk} {sum(g['preroll_fa'] for k, g in result['summary'][m][tk].items() if k.count('/') == 1)}"
            for tk in result["summary"][m]))


if __name__ == "__main__":
    main()
