"""Write the run's config: the repo config, optionally shrunk for a smoke test.

``--smoke`` keeps every stage but with tiny sample counts and few training
steps, to check the whole pipeline (and a new VM image) in ~30 minutes before
spending hours on a real run. The resulting model is useless.
"""
import argparse

import yaml

SMOKE = {
    "n_samples": 500,
    "n_samples_val": 150,
    "steps": 300,
}
SMOKE_BDH = {
    "confusable_samples": 100,
    "confusable_samples_val": 40,
    "background_shards": [0],
    "heldout_shards": [0],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src")
    ap.add_argument("dest")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.src))
    if args.smoke:
        cfg.update(SMOKE)
        cfg.setdefault("bdh", {}).update(SMOKE_BDH)
        for entry in cfg["bdh"].get("compare", []):
            entry["n_samples"] = 100
    with open(args.dest, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


if __name__ == "__main__":
    main()
