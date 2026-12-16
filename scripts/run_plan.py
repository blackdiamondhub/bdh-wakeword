"""What train.ps1 needs to know about a config, from the parsed YAML (not regexes).

  run_plan.py info <config> [--smoke] [--real FILE] [--extra FILE]
      JSON: model_name, release_tag, model_file, arms, publishable (null or the
      reason it is not), and run_id: ``<model>[-smoke]-<12 hex>``, a hash of
      everything a resumed stage depends on - the config file, the held-out
      manifest it names, the pipeline code (scripts/, infra/) and each input
      file by its role (-RealData, -ExtraClips: the pipeline treats them
      differently, so the same bytes in another role are another run). Stage
      outputs in blob and on the VM live under the run id, so changing any of
      these starts a fresh run instead of restoring clips, features or a model
      built from other inputs.
  run_plan.py check-out <config> <out dir>
      Exit 1 unless <out dir> holds exactly one model, bdh.model_file: a
      non-empty regular file that parses as an ONNX ModelProto with a graph, and
      matches its .sha256 file when there is one.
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


ROLES = ("real", "extra")


def run_id(config, inputs=None, smoke=False, repo=None):
    """``inputs``: {role: path} with role in :data:`ROLES`."""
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
    inputs = dict(inputs or {})
    unknown = set(inputs) - set(ROLES)
    if unknown:
        raise ValueError(f"unknown input roles {sorted(unknown)}")
    for role in ROLES:
        add(f"input:{role}", _file_hash(inputs[role]) if inputs.get(role) else "-")
    add("smoke", str(bool(smoke)))
    return f"{cfg['model_name']}{'-smoke' if smoke else ''}-{h.hexdigest()[:12]}"


def _varint(buf, i):
    shift = value = 0
    while True:
        if i >= len(buf) or shift > 63:
            raise ValueError("bad varint")
        b = buf[i]
        i += 1
        value |= (b & 0x7F) << shift
        if not b & 0x80:
            return value, i
        shift += 7


def onnx_problem(data):
    """None if ``data`` is a protobuf ModelProto with ir_version and a graph, else why not.

    A wire-format walk of the top-level fields (no onnx package needed): every
    field must parse and the buffer must end on a field boundary.
    """
    if not data:
        return "empty"
    fields, i = set(), 0
    try:
        while i < len(data):
            key, i = _varint(data, i)
            field, wire = key >> 3, key & 7
            if field == 0:
                return "field number 0"
            if wire == 0:
                _, i = _varint(data, i)
            elif wire == 1:
                i += 8
            elif wire == 2:
                n, i = _varint(data, i)
                i += n
            elif wire == 5:
                i += 4
            else:
                return f"wire type {wire}"
            if i > len(data):
                return "truncated"
            fields.add((field, wire))
    except ValueError as e:
        return str(e)
    if (1, 0) not in fields:
        return "no ir_version"
    if (7, 2) not in fields:
        return "no graph"
    return None


def check_out(cfg, out_dir):
    out_dir = Path(out_dir)
    want = cfg["bdh"].get("model_file")
    models = sorted(p.name for p in out_dir.glob("*.onnx"))
    if models != [want]:
        return f"expected exactly one model {want!r} in {out_dir}, found {models}"
    path = out_dir / want
    if path.is_symlink() or not path.is_file():
        return f"{path} is not a regular file"
    data = path.read_bytes()
    problem = onnx_problem(data)
    if problem:
        return f"{path} is not a valid ONNX model ({problem})"
    sha = out_dir / f"{want}.sha256"
    if sha.exists():
        words = sha.read_text(encoding="utf-8").split()
        recorded = words[0].lower() if words else ""
        if recorded != hashlib.sha256(data).hexdigest():
            return f"{path} does not match {sha.name}"
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("info")
    a.add_argument("config")
    a.add_argument("--smoke", action="store_true")
    a.add_argument("--real", help="the -RealData zip")
    a.add_argument("--extra", help="the -ExtraClips zip")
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
            "run_id": run_id(args.config, {"real": args.real, "extra": args.extra}, args.smoke),
        }))
        return 0
    err = check_out(cfg, args.out)
    if err:
        print(err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
