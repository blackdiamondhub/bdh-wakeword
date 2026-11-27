"""Generate extra TTS clips of the config's custom_negative_phrases only.

``train.py --generate_clips`` mixes custom_negative_phrases into tens of
thousands of automatic adversarial texts, so each one is barely heard. This adds
``bdh.confusable_samples`` (train) and ``bdh.confusable_samples_val`` (test)
clips cycling over just those phrases into the adversarial negative folders.
Re-runnable: it tops up to the target count.
"""
import argparse
import os
import sys
import uuid
from pathlib import Path

import yaml


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    cfg = yaml.safe_load(open(ap.parse_args().config))
    phrases = cfg.get("custom_negative_phrases") or []
    if not phrases:
        return
    sys.path.insert(0, os.path.abspath(cfg["piper_sample_generator_path"]))
    import torch
    from generate_samples import generate_samples

    base = Path(cfg["output_dir"]).resolve() / cfg["model_name"]
    bdh = cfg.get("bdh", {})
    for split, n, noise in (("train", bdh.get("confusable_samples", 0), 0.98),
                            ("test", bdh.get("confusable_samples_val", 0), 1.0)):
        out = base / f"negative_{split}"
        out.mkdir(parents=True, exist_ok=True)
        have = len(list(out.glob("confusable_*.wav")))
        if have >= 0.95 * n:
            print(f"{split}: {have} confusable clips already")
            continue
        todo = n - have
        generate_samples(text=phrases, max_samples=todo, batch_size=max(1, cfg["tts_batch_size"] // 7),
                         noise_scales=[noise], noise_scale_ws=[noise], length_scales=[0.75, 1.0, 1.25],
                         output_dir=str(out), auto_reduce_batch_size=True,
                         file_names=[f"confusable_{uuid.uuid4().hex}.wav" for _ in range(todo)])
        torch.cuda.empty_cache()
        print(f"{split}: generated {todo} confusable clips")


if __name__ == "__main__":
    main()
