"""What train.ps1 needs to know about a config, from the parsed YAML (not regexes).

  run_plan.py info <config> [--smoke] [--input FILE ...]
      JSON: model_name, release_tag, model_file, arms, publishable (null or the
      reason it is not), and run_id: ``<model>[-smoke]-<12 hex>``, a hash of
      everything a resumed stage depends on - the config file, the held-out
      manifest it names, the pipeline code (scripts/, infra/) and each input
      file (-RealData, -ExtraClips). Stage outputs in blob and on the VM live
      under the run id, so changing any of these starts a fresh run instead of
      restoring clips, features or a model built from other inputs.
  run_plan.py check-out <config> <out dir>
      Exit 1 unless <out dir> holds exactly one model, named bdh.model_file.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
CODE_DIRS = ("scripts", "infra")


def load(config):
    cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or not isinstance(cfg.get("bdh"), dict):
        raise SystemExit(f"{config}: no bdh mapping")
    return cfg


def arms(cfg):
    return [a["name"] for a in (cfg["bdh"].get("arms") or [])]


def publishable(cfg):
    """None if a run of this config yields exactly one publishable model, else why not."""
    names = arms(cfg)
    if names:
        return (f"bdh.arms ({', '.join(names)}): each arm writes out/<arm>/, so there is no single model; "
                "compare the arms, then publish the chosen one from a config without arms")
    for key in ("release_tag", "model_file"):
        if not cfg["bdh"].get(key):
            return f"bdh.{key} is not set"
    return None


def _file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_files(repo=None):
    repo = repo or REPO
    files = []
    for d in CODE_DIRS:
        files += [p for p in (Path(repo) / d).rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
    return sorted(files)


def run_id(config, inputs=(), smoke=False, repo=None):
    repo = Path(repo or REPO)
    cfg = load(config)
    h = hashlib.sha256()

    def add(label, digest):
        h.update(f"{label}\0{digest}\n".encode())

    add("config", _file_hash(config))
    manifest = (cfg["bdh"].get("real_data") or {}).get("heldout_manifest")
    if manifest:
        add("manifest", _file_hash(Path(repo) / manifest))
    for p in code_files(repo):
        add("code:" + p.relative_to(repo).as_posix(), _file_hash(p))
    for i, p in enumerate(inputs):
        add(f"input{i}", _file_hash(p))
    add("smoke", str(bool(smoke)))
    return f"{cfg['model_name']}{'-smoke' if smoke else ''}-{h.hexdigest()[:12]}"


def check_out(cfg, out_dir):
    models = sorted(p.name for p in Path(out_dir).glob("*.onnx"))
    want = cfg["bdh"].get("model_file")
    if models != [want]:
        return f"expected exactly one model {want!r} in {out_dir}, found {models}"
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("info")
    a.add_argument("config")
    a.add_argument("--smoke", action="store_true")
    a.add_argument("--input", action="append", default=[])
    b = sub.add_parser("check-out")
    b.add_argument("config")
    b.add_argument("out")
    args = ap.parse_args(argv)
    cfg = load(args.config)
    if args.cmd == "info":
        print(json.dumps({
            "model_name": cfg["model_name"], "release_tag": cfg["bdh"].get("release_tag"),
            "model_file": cfg["bdh"].get("model_file"), "arms": arms(cfg),
            "publishable": publishable(cfg),
            "run_id": run_id(args.config, args.input, args.smoke),
        }))
        return 0
    err = check_out(cfg, args.out)
    if err:
        print(err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
