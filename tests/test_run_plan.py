"""Run id and publish guard come from the parsed YAML and every input a resumed stage depends on."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import run_plan  # noqa: E402

BASE = """model_name: hey_juniper
bdh:
  seed: 1
  release_tag: hey_juniper-v9
  model_file: hey_juniper_v9.onnx
  real_data:
    positive_repeat: 50
    negative_repeat: 30
    heldout_manifest: real_heldout/m.json
"""


@pytest.fixture
def repo(tmp_path):
    for d in ("scripts", "infra", "real_heldout"):
        (tmp_path / d).mkdir()
    (tmp_path / "scripts" / "pipeline.sh").write_text("echo 1\n")
    (tmp_path / "infra" / "main.bicep").write_text("// x\n")
    (tmp_path / "real_heldout" / "m.json").write_text('{"ids": ["a"]}')
    (tmp_path / "c.yaml").write_text(BASE)
    (tmp_path / "real.zip").write_bytes(b"zip1")
    return tmp_path


def rid(repo, **kw):
    return run_plan.run_id(repo / "c.yaml", kw.get("inputs", {"real": repo / "real.zip"}), kw.get("smoke", False), repo)


def test_run_id_changes_with_every_input(repo):
    base = rid(repo)
    assert base.startswith("hey_juniper-") and len(base.split("-")[-1]) == 12
    assert rid(repo) == base

    (repo / "real_heldout" / "m.json").write_text('{"ids": ["a", "b"]}')
    after_manifest = rid(repo)
    assert after_manifest != base

    (repo / "c.yaml").write_text(BASE.replace("negative_repeat: 30", "negative_repeat: 20"))
    after_weights = rid(repo)
    assert after_weights not in (base, after_manifest)

    (repo / "scripts" / "pipeline.sh").write_text("echo 2\n")
    after_code = rid(repo)
    assert after_code not in (base, after_manifest, after_weights)

    (repo / "infra" / "main.bicep").write_text("// y\n")
    after_infra = rid(repo)
    assert after_infra != after_code

    (repo / "real.zip").write_bytes(b"zip2")
    after_zip = rid(repo)
    assert after_zip != after_infra
    assert rid(repo, smoke=True).startswith("hey_juniper-smoke-")
    assert rid(repo, inputs={}) != after_zip


def test_input_roles_are_part_of_the_id(repo):
    z = repo / "real.zip"
    as_real = rid(repo, inputs={"real": z})
    as_extra = rid(repo, inputs={"extra": z})
    both = rid(repo, inputs={"real": z, "extra": z})
    assert len({as_real, as_extra, both, rid(repo, inputs={})}) == 4
    with pytest.raises(ValueError):
        rid(repo, inputs={"other": z})


def test_pycache_does_not_change_run_id(repo):
    base = rid(repo)
    (repo / "scripts" / "__pycache__").mkdir()
    (repo / "scripts" / "__pycache__" / "x.cpython-312.pyc").write_bytes(b"\0")
    assert rid(repo) == base


ARMS_FORMS = [
    # block style
    BASE + "  arms:\n    - name: a\n    - name: b\n",
    # quoted key
    BASE + '  "arms":\n    - name: a\n',
    BASE + "  'arms': [{name: a}]\n",
    # flow style mapping for the whole bdh block
    "model_name: hey_juniper\nbdh: {release_tag: t, model_file: m.onnx, arms: [{name: a}, {name: b}]}\n",
    # anchors / merge keys
    "x: &arms\n  arms: [{name: a}]\nmodel_name: hey_juniper\nbdh:\n  <<: *arms\n  release_tag: t\n  model_file: m.onnx\n",
]


@pytest.mark.parametrize("text", ARMS_FORMS)
def test_publish_refused_for_any_yaml_form_of_arms(tmp_path, text):
    (tmp_path / "c.yaml").write_text(text)
    reason = run_plan.publishable(run_plan.load(tmp_path / "c.yaml"))
    assert reason and "arms" in reason


def test_publishable_single_model(tmp_path):
    (tmp_path / "c.yaml").write_text(BASE)
    assert run_plan.publishable(run_plan.load(tmp_path / "c.yaml")) is None
    (tmp_path / "c.yaml").write_text(BASE + "  arms: []\n")
    assert run_plan.publishable(run_plan.load(tmp_path / "c.yaml")) is None
    (tmp_path / "c.yaml").write_text(BASE.replace("  release_tag: hey_juniper-v9\n", ""))
    assert "release_tag" in run_plan.publishable(run_plan.load(tmp_path / "c.yaml"))


def pb_varint(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def fake_onnx(graph=b"\x0a\x04node"):
    """A minimal ModelProto: ir_version=8 (field 1), producer_name (2), graph (7)."""
    return (b"\x08" + pb_varint(8) + b"\x12\x04test" + b"\x3a" + pb_varint(len(graph)) + graph)


def test_check_out_needs_exactly_the_model_file(tmp_path):
    import hashlib
    (tmp_path / "c.yaml").write_text(BASE)
    cfg = run_plan.load(tmp_path / "c.yaml")
    out = tmp_path / "out"
    out.mkdir()
    model = out / "hey_juniper_v9.onnx"
    assert run_plan.check_out(cfg, out)  # none
    model.write_bytes(fake_onnx())
    assert run_plan.check_out(cfg, out) is None
    (out / "other.onnx").write_bytes(fake_onnx())
    assert run_plan.check_out(cfg, out)  # two
    (out / "other.onnx").unlink()
    (out / "v3a").mkdir()
    (out / "v3a" / "hey_juniper_v9.onnx").write_bytes(b"m")
    assert run_plan.check_out(cfg, out) is None  # top level only

    (out / "hey_juniper_v9.onnx.sha256").write_text(hashlib.sha256(fake_onnx()).hexdigest() + "  hey_juniper_v9.onnx\n")
    assert run_plan.check_out(cfg, out) is None
    (out / "hey_juniper_v9.onnx.sha256").write_text("0" * 64 + "  hey_juniper_v9.onnx\n")
    assert "does not match" in run_plan.check_out(cfg, out)


@pytest.mark.parametrize("data,why", [
    (b"", "empty"),
    (b"garbage that is not protobuf \xff\xff\xff", None),
    (fake_onnx()[:-3], "truncated"),
    (b"\x08\x08\x12\x04test", "no graph"),
    (b"\x3a\x02\x0a\x00", "no ir_version"),
])
def test_check_out_rejects_invalid_model_files(tmp_path, data, why):
    (tmp_path / "c.yaml").write_text(BASE)
    out = tmp_path / "out"
    out.mkdir()
    (out / "hey_juniper_v9.onnx").write_bytes(data)
    problem = run_plan.check_out(run_plan.load(tmp_path / "c.yaml"), out)
    assert problem and "not a valid ONNX model" in problem
    if why:
        assert why in problem


def test_check_out_rejects_a_directory_or_symlink(tmp_path):
    (tmp_path / "c.yaml").write_text(BASE)
    cfg = run_plan.load(tmp_path / "c.yaml")
    out = tmp_path / "out"
    out.mkdir()
    (out / "hey_juniper_v9.onnx").mkdir()
    assert "not a regular file" in run_plan.check_out(cfg, out)
    (out / "hey_juniper_v9.onnx").rmdir()
    real = tmp_path / "elsewhere.onnx"
    real.write_bytes(fake_onnx())
    try:
        (out / "hey_juniper_v9.onnx").symlink_to(real)
    except OSError:
        pytest.skip("no symlinks here")
    assert "not a regular file" in run_plan.check_out(cfg, out)


def test_check_out_accepts_the_v4_model_if_present():
    out = REPO / ".work" / "hey_juniper-23bcae881034" / "out"
    if not (out / "hey_juniper_v4.onnx").exists():
        pytest.skip("local v4 outputs not present")
    cfg = run_plan.load(REPO / "configs" / "hey_juniper.yaml")
    assert run_plan.check_out(cfg, out) is None


def test_real_configs_load():
    for cfg in sorted((REPO / "configs").glob("*.yaml")):
        info = run_plan.load(cfg)
        assert info["model_name"]
        run_plan.run_id(cfg, {}, False, REPO)


def test_cli_info(repo, capsys, monkeypatch):
    monkeypatch.setattr(run_plan, "REPO", repo)
    assert run_plan.main(["info", str(repo / "c.yaml")]) == 0
    assert '"publishable": null' in capsys.readouterr().out
