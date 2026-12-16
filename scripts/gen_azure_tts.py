"""Generate Azure neural TTS clips for wake-word training (run locally, before the GPU run).

Uses the Azure Speech REST TTS API (the voice app's Speech resource; key from the
environment variable AZURE_SPEECH_KEY, region from --region). Writes 16 kHz mono
16-bit WAVs and a zip that ``train.ps1 -ExtraClips`` takes:

  <out>/train/positive/*.wav, <out>/train/negative/*.wav    -> <out>/azure_tts.zip
  <out>/test/positive/*.wav,  <out>/test/negative/*.wav     (voice-family-disjoint, never uploaded)
  <out>/meta.jsonl            (one row per clip: voice, text, prosody, frames; one "done" row per request)
  <out>/run.json              (fingerprint of the arguments, the script and the voice list)

Test voices are whole voice families (en-US-AvaNeural, en-US-AvaMultilingualNeural
and en-GB-AvaNeural are one speaker family), so no test speaker is in train.

Resume: a re-run with the same fingerprint skips requests whose "done" row is
present and whose clips are all on disk with the recorded length; it redoes any
other request after deleting its files and rows. A different fingerprint, a
directory without run.json, or a WAV that meta.jsonl does not account for stops
the run, and the zip is built from the verified rows only.

Positives say the target phrase in a few written forms; negatives are near-miss
phrases and plain sentences, with the same voices. Each clip gets a random SSML
rate (0.85-1.2) and pitch (+-10 %), and some an expressive style the voice
supports. Up to --per-request utterances go in one request (one <voice> element
each, separated by long breaks) and the audio is split on those breaks, so the
F0 tier's 20-requests-a-minute limit is not the bottleneck. The character count
is projected first; the run stops if it would cost more than --max-usd at
--usd-per-million.
"""
import argparse
import hashlib
import http.client
import io
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
import wave
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

SR = 16000
POSITIVE_TEXTS = ["hey juniper", "hey, juniper", "hey juniper!", "Hey Juniper.", "hey juniper?"]
NEAR_MISS_TEXTS = ["hey jennifer", "hey jupiter", "juniper", "hey june", "hey junior", "hey jasper",
                   "hey you there"]
SENTENCES = [
    "Can you turn the lights down in the living room?",
    "What time is dinner tonight?",
    "I left my boots by the front door.",
    "The snow was really good on the upper runs today.",
    "Did anyone see where I put the car keys?",
    "Let's watch a movie after the kids go to bed.",
    "It's getting cold, close the window please.",
    "We should leave for the lift by nine.",
    "The juniper bushes by the driveway need trimming.",
    "Pass me the salt and pepper, please.",
    "I think the hot tub is ready.",
    "Who wants another cup of coffee?",
    "The weather says more snow on Thursday.",
    "Hey, has anyone fed the dog yet?",
    "Jennifer called while you were out.",
    "Jupiter is really bright in the sky tonight.",
    "My brother Jasper is coming up next weekend.",
    "June is the best month for hiking around here.",
    "The junior race starts at ten in the morning.",
    "Hey there, how was your day?",
    "Can you hear me over the music?",
    "Put the groceries on the counter for now.",
    "We're out of milk again.",
    "That was the best pizza I've had in ages.",
    "Turn the TV up a little, I can't hear it.",
    "I'll be back in about twenty minutes.",
    "Is the garage door still open?",
    "Grab a jacket, it's windy outside.",
    "The fire needs another log.",
    "Okay everyone, time to get going.",
    "Do you want to play cards after dinner?",
    "I can't find the remote anywhere.",
    "Hey you, come look at this!",
    "Hey, June, are you coming with us?",
    "Honey, where's the pepper grinder?",
    "Did you book the ski lessons for Saturday?",
    "The shuttle comes every half hour.",
    "Let's order Thai food tonight.",
    "I'm going to take a shower.",
    "Has the mail come yet?",
]


def load_voices(region, key):
    req = urllib.request.Request(f"https://{region}.tts.speech.microsoft.com/cognitiveservices/voices/list",
                                 headers={"Ocp-Apim-Subscription-Key": key})
    voices = json.load(urllib.request.urlopen(req, timeout=30))
    keep = []
    for v in voices:
        name = v["ShortName"]
        if not v["Locale"].startswith("en-") or v.get("VoiceType") != "Neural" or v.get("Status") != "GA":
            continue
        if any(s in name for s in ("HD", "Dragon", "Turbo")):  # different SSML support / pricing
            continue
        keep.append({"name": name, "locale": v["Locale"], "gender": v.get("Gender"),
                     "styles": [s for s in (v.get("StyleList") or []) if s != "default"]})
    return sorted(keep, key=lambda v: v["name"])


def utterance(rng, voice, text, style_p):
    rate = round(rng.uniform(0.85, 1.2), 2)
    pitch = rng.randint(-10, 10)
    style = rng.choice(voice["styles"]) if voice["styles"] and rng.random() < style_p else None
    return {"voice": voice["name"], "locale": voice["locale"], "text": text, "rate": rate,
            "pitch": f"{pitch:+d}%", "style": style}


def ssml(batch, gap_ms):
    parts = ['<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
             'xmlns:mstts="https://www.w3.org/2001/mstts" xml:lang="en-US">']
    half = gap_ms // 2
    for u in batch:
        inner = f'<prosody rate="{u["rate"]}" pitch="{u["pitch"]}">{escape(u["text"])}</prosody>'
        if u["style"]:
            inner = f'<mstts:express-as style="{u["style"]}">{inner}</mstts:express-as>'
        parts.append(f'<voice name="{u["voice"]}"><break time="{half}ms"/>{inner}<break time="{half}ms"/></voice>')
    parts.append("</speak>")
    return "".join(parts)


def synth(region, key, body):
    req = urllib.request.Request(
        f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1", data=body.encode("utf-8"),
        headers={"Ocp-Apim-Subscription-Key": key, "Content-Type": "application/ssml+xml",
                 "X-Microsoft-OutputFormat": "riff-16khz-16bit-mono-pcm", "User-Agent": "bdh-wakeword"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                raw = r.read()
            with wave.open(io.BytesIO(raw)) as w:
                assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
                return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503):
                wait = float(e.headers.get("Retry-After") or 10 * (attempt + 1))
                time.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}") from None
        except (urllib.error.URLError, http.client.HTTPException, OSError):  # incl. IncompleteRead, resets
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("synthesis failed after retries")


def split(samples, n, min_gap_s=0.9, pad_s=0.05):
    """Cut ``samples`` into the ``n`` utterances separated by >= min_gap_s of near-silence."""
    frame = SR // 100
    k = len(samples) // frame
    rms = np.sqrt((samples[:k * frame].astype(np.float32).reshape(k, frame) ** 2).mean(axis=1))
    loud = rms > 60  # ~ -55 dBFS; TTS breaks are digital silence
    segs, start, quiet = [], None, 0
    for i, v in enumerate(loud):
        if v:
            if start is None:
                start = i
            quiet = 0
        elif start is not None:
            quiet += 1
            if quiet * 0.01 >= min_gap_s:
                segs.append((start, i - quiet + 1))
                start, quiet = None, 0
    if start is not None:
        segs.append((start, k - quiet))
    if len(segs) != n:
        return None
    pad = int(pad_s * SR)
    return [samples[max(0, a * frame - pad):min(len(samples), b * frame + pad)] for a, b in segs]


LOCALE = re.compile(r"^[a-z]{2,3}-[A-Z]{2}-")
SUFFIX = re.compile(r"(Multilingual)?(Neural)?$")


def family(name):
    """Speaker family of a voice: the name without locale and Multilingual/Neural suffixes."""
    return SUFFIX.sub("", LOCALE.sub("", name)).lower()


def test_voice_names(voices, share, rng):
    """Whole families, shuffled, until ``share`` of the voices are held out (at least one)."""
    fams = {}
    for v in voices:
        fams.setdefault(family(v["name"]), []).append(v["name"])
    keys = sorted(fams)
    rng.shuffle(keys)
    want = max(1, round(len(voices) * share))
    test = set()
    for k in keys:
        if len(test) >= want:
            break
        test.update(fams[k])
    return test


def fingerprint(args, voices):
    keep = {k: v for k, v in sorted(vars(args).items()) if k not in ("out", "max_usd", "dry_run", "min_interval")}
    h = hashlib.sha256()
    h.update(json.dumps({"args": keep, "voices": voices}, sort_keys=True).encode())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def clip_check(path):
    """``(frames, sha256 of the PCM)`` read from the data itself, or ``None`` if the file is not
    16 kHz mono 16-bit or holds fewer samples than its header says (a cut-off write)."""
    try:
        with wave.open(str(path)) as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SR, 1, 2):
                return None
            n = w.getnframes()
            pcm = w.readframes(n)
    except (OSError, EOFError, wave.Error):
        return None
    if len(pcm) != n * 2:
        return None
    return n, hashlib.sha256(pcm).hexdigest()


def expected_files(batches, test_names):
    """Batch number -> the exact clip files that batch must produce, in order."""
    exp = {}
    for bi, batch in enumerate(batches):
        exp[bi] = [f"{'test' if u['voice'] in test_names else 'train'}/{kind}/azure_{kind}_{bi:04d}_{j:02d}.wav"
                   for j, (kind, u) in enumerate(batch)]
    return exp


def verified_rows(out, expected):
    """``(rows of complete, intact requests, set of their batch numbers)``; rewrites meta.jsonl to them
    and deletes the files of every other request. A request counts only if it has a done record
    naming exactly its ``expected`` files, a row for each, and every file's PCM matches the row's
    frame count and sha256. Exits on WAVs no request accounts for."""
    meta_path = out / "meta.jsonl"
    rows, done = {}, {}
    if meta_path.exists():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # a torn last line
            if r.get("done"):
                done[r["batch"]] = r.get("files")
            else:
                rows.setdefault(r["batch"], []).append(r)

    def intact(b):
        want = expected.get(b)
        got = rows.get(b, [])
        if not want or done.get(b) != want or [r["file"] for r in got] != want:
            return False
        return all(clip_check(out / r["file"]) == (r.get("frames"), r.get("sha256")) for r in got)

    good = {b for b in done if intact(b)}
    claimed = {r["file"] for b in good for r in rows.get(b, [])}
    on_disk = {p.relative_to(out).as_posix() for p in out.glob("*/*/*.wav")}
    name = re.compile(r"^azure_(?:positive|negative)_(\d{4})_\d{2}\.wav$")
    stale = []
    for f in sorted(on_disk - claimed):
        m = name.match(Path(f).name)
        if not m or int(m[1]) in good:
            stale.append(f)
        else:
            (out / f).unlink()  # a request that did not finish: redone below
    if stale:
        sys.exit(f"{out}: {len(stale)} WAVs not in meta.jsonl (e.g. {stale[0]}); use a clean directory")
    with open(meta_path, "w", encoding="utf-8") as f:
        for b in sorted(good):
            for r in rows.get(b, []):
                f.write(json.dumps(r) + "\n")
            f.write(json.dumps({"batch": b, "done": True, "files": expected[b]}) + "\n")
    return [r for b in sorted(good) for r in rows.get(b, [])], good


def write_wav(path, samples):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(samples.astype(np.int16).tobytes())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--region", default="westus3")
    ap.add_argument("--positives", type=int, default=3000)
    ap.add_argument("--negatives", type=int, default=3000)
    ap.add_argument("--sentence-share", type=float, default=0.3, help="share of negatives that are plain sentences")
    ap.add_argument("--test-voice-share", type=float, default=0.1, help="voices held out as a test set")
    ap.add_argument("--style-p", type=float, default=0.3)
    ap.add_argument("--per-request", type=int, default=40)
    ap.add_argument("--gap-ms", type=int, default=1400)
    ap.add_argument("--min-interval", type=float, default=3.2, help="seconds between requests (F0: 20/min)")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--usd-per-million", type=float, default=15.0)
    ap.add_argument("--max-usd", type=float, default=10.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    key = os.environ.get("AZURE_SPEECH_KEY", "")
    if not key:
        sys.exit("AZURE_SPEECH_KEY is not set")
    out = Path(args.out)
    rng = random.Random(args.seed)

    voices = load_voices(args.region, key)
    test_names = test_voice_names(voices, args.test_voice_share, rng)
    n_test = len(test_names)
    print(f"{len(voices)} en-* neural voices ({len({v['locale'] for v in voices})} locales), "
          f"{n_test} held out for test ({len({family(n) for n in test_names})} families); "
          f"{sum(1 for v in voices if v['styles'])} with styles")

    n_sent = round(args.negatives * args.sentence_share)
    items = []
    for i in range(args.positives):
        v = voices[i % len(voices)]
        items.append(("positive", utterance(rng, v, rng.choice(POSITIVE_TEXTS), args.style_p)))
    for i in range(args.negatives):
        v = voices[(i * 7 + 3) % len(voices)]
        text = rng.choice(SENTENCES) if i < n_sent else NEAR_MISS_TEXTS[i % len(NEAR_MISS_TEXTS)]
        if text in NEAR_MISS_TEXTS and rng.random() < 0.3:
            text = text.capitalize() + rng.choice([".", "!", "?", ","])
        items.append(("negative", utterance(rng, v, text, args.style_p)))
    rng.shuffle(items)

    batches = [items[i:i + args.per_request] for i in range(0, len(items), args.per_request)]
    chars = sum(len(ssml([u for _, u in b], args.gap_ms)) for b in batches)
    text_chars = sum(len(u["text"]) for _, u in items)
    usd = chars / 1e6 * args.usd_per_million
    print(f"{len(items)} utterances in {len(batches)} requests; {text_chars} text chars, {chars} SSML chars "
          f"(upper bound) -> <= ${usd:.2f} at ${args.usd_per_million}/1M")
    if usd > args.max_usd:
        sys.exit(f"projected ${usd:.2f} > ${args.max_usd}: stopping")
    if args.dry_run:
        return

    fp = fingerprint(args, voices)
    run_path = out / "run.json"
    if out.exists() and any(out.iterdir()):
        try:
            old = json.loads(run_path.read_text(encoding="utf-8"))["fingerprint"]
        except (OSError, ValueError, KeyError):
            sys.exit(f"{out} is not empty and has no run.json from this script; use a clean directory")
        if old != fp:
            sys.exit(f"{out} was made with other arguments, voices or script; use a clean directory")
    out.mkdir(parents=True, exist_ok=True)
    run_path.write_text(json.dumps({"fingerprint": fp, "args": {k: v for k, v in vars(args).items()},
                                    "voices": [v["name"] for v in voices]}, indent=1, default=str))
    meta_path = out / "meta.jsonl"
    expected = expected_files(batches, test_names)
    _, done = verified_rows(out, expected)
    meta_f = open(meta_path, "a", encoding="utf-8")
    counts = {"ok": 0, "failed_batches": 0, "split_fallback": 0}
    last = 0.0
    for bi, batch in enumerate(batches):
        if bi in done:
            continue
        pieces = None
        for attempt in range(2):
            time.sleep(max(0.0, args.min_interval - (time.time() - last)))
            last = time.time()
            try:
                audio = synth(args.region, key, ssml([u for _, u in batch], args.gap_ms))
            except RuntimeError as e:
                print(f"batch {bi}: {e}", flush=True)
                break
            pieces = split(audio, len(batch))
            if pieces is not None:
                break
        if pieces is None:
            # Fall back to one request per utterance for this batch.
            counts["split_fallback"] += 1
            pieces = []
            for _, u in batch:
                time.sleep(max(0.0, args.min_interval - (time.time() - last)))
                last = time.time()
                try:
                    one = split(synth(args.region, key, ssml([u], args.gap_ms)), 1)
                except RuntimeError as e:
                    print(f"batch {bi} single: {e}", flush=True)
                    one = None
                pieces.append(one[0] if one else None)
        # A request is done only when every utterance came back usable; otherwise none of it is
        # kept and a re-run redoes the whole request.
        bad = sum(c is None or len(c) < SR * 0.25 for c in pieces) + max(0, len(batch) - len(pieces))
        if bad:
            counts["failed_batches"] += 1
            print(f"batch {bi}: {bad} of {len(batch)} utterances failed; not kept", flush=True)
            continue
        for (kind, u), clip, rel in zip(batch, pieces, expected[bi]):
            pcm = clip.astype(np.int16)
            write_wav(out / rel, pcm)
            meta_f.write(json.dumps({"batch": bi, "file": rel, "kind": kind, "seconds": round(len(pcm) / SR, 2),
                                     "frames": len(pcm), "sha256": hashlib.sha256(pcm.tobytes()).hexdigest(),
                                     **u}) + "\n")
            counts["ok"] += 1
        meta_f.write(json.dumps({"batch": bi, "done": True, "files": expected[bi]}) + "\n")
        meta_f.flush()
        if bi % 10 == 0:
            print(f"{bi + 1}/{len(batches)} requests, {counts}", flush=True)
    meta_f.close()

    rows, good = verified_rows(out, expected)
    if len(good) != len(batches):
        sys.exit(f"{len(batches) - len(good)} requests incomplete; re-run to finish them")
    with zipfile.ZipFile(out / "azure_tts.zip", "w", zipfile.ZIP_STORED) as zf:
        for r in sorted(rows, key=lambda r: r["file"]):
            if r["file"].startswith("train/"):
                zf.write(out / r["file"], f"{r['kind']}/{Path(r['file']).name}")
    summary = {s: {k: sum(1 for r in rows if r["file"].startswith(f"{s}/{k}/")) for k in ("positive", "negative")}
               for s in ("train", "test")}
    (out / "summary.json").write_text(json.dumps({"counts": summary, "voices": len(voices),
                                                  "test_voices": sorted(test_names), **counts}, indent=1))
    print("done:", json.dumps(summary), counts)


if __name__ == "__main__":
    main()
