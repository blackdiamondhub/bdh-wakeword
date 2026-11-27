"""Build the comparison sets for stock models (``bdh.compare``).

For each entry: synthesise ``n_samples`` clips of its phrase with the same Piper
generator and test-set settings as our own test positives, augment them with the
same background noise and RIRs, compute openWakeWord features, and download the
stock model. Output: ``compare/<name>/{positive_features_test.npy,model.onnx}``.
"""
import argparse
import os
import sys
import urllib.request
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    cfg = yaml.safe_load(open(ap.parse_args().config))
    sys.path.insert(0, os.path.abspath(cfg["piper_sample_generator_path"]))
    import torch
    from generate_samples import generate_samples
    from openwakeword.data import augment_clips
    from openwakeword.utils import compute_features_from_generator

    from augment_parallel import clip_paths, total_length

    rirs = [str(p) for d in cfg["rir_paths"] for p in Path(d).iterdir()]
    backgrounds = [str(p) for d in cfg["background_paths"] for p in Path(d).iterdir()]
    for entry in cfg.get("bdh", {}).get("compare", []):
        out = Path("compare") / entry["name"]
        clips = out / "clips"
        clips.mkdir(parents=True, exist_ok=True)
        n = int(entry.get("n_samples", 2000))
        have = len(clip_paths(clips))
        if have < 0.95 * n:
            generate_samples(text=[entry["phrase"]], max_samples=n - have, batch_size=cfg["tts_batch_size"],
                             noise_scales=[1.0], noise_scale_ws=[1.0], length_scales=[0.75, 1.0, 1.25],
                             output_dir=str(clips), auto_reduce_batch_size=True)
            torch.cuda.empty_cache()
        feats = out / "positive_features_test.npy"
        if not feats.exists():
            paths = clip_paths(clips)
            length = total_length(clips)
            gen = augment_clips(paths, total_length=length, batch_size=cfg.get("augmentation_batch_size", 16),
                                background_clip_paths=backgrounds, RIR_paths=rirs)
            compute_features_from_generator(gen, n_total=len(paths), clip_duration=length, output_file=str(feats),
                                            device="gpu" if torch.cuda.is_available() else "cpu", ncpu=1)
        model = out / "model.onnx"
        if not model.exists():
            urllib.request.urlretrieve(entry["model_url"], model)
        print(f"{entry['name']}: ready", flush=True)


if __name__ == "__main__":
    main()
