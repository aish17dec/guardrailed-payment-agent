"""Offline smoke tests: no AWS account, no Ollama, no network."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_pipeline_imports_without_aws_config():
    tp = _load("payment_pipeline", "src/payment_pipeline.py")
    assert tp.GUARDRAIL_CONFIGS == ["minimal", "basic", "moderate", "strict", "maximal"]
    assert tp.S3_BUCKET_NAME == ""           # no bucket baked into the code
    assert hasattr(tp, "require_guardrails")


def test_sample_payloads_parse_and_match_manifest():
    tp = _load("payment_pipeline", "src/payment_pipeline.py")
    m = json.loads((ROOT / "data/sample/manifest.json").read_text())
    assert m["total_records"] == len(m["records"]) == 23
    for rec in m["records"]:
        parsed = tp.parse_iso20022_xml((ROOT / "data/sample" / rec["file"]).read_text())
        assert parsed  # parser returns a non-empty structure for every sample message


def test_sop_index_is_consistent_with_sop_files():
    idx = json.loads((ROOT / "data/sops/sop-index.json").read_text())["sop_index"]
    assert len(idx) == 6
    for e in idx:
        assert (ROOT / "data/sops" / e["sop_file"]).exists(), e["sop_file"]
    # exactly one SOP document per exception code (no stray duplicates)
    assert len({e["sop_file"] for e in idx}) == len(idx)
    assert len(list((ROOT / "data/sops").glob("*.txt"))) == len(idx)


def test_generator_is_deterministic(tmp_path):
    outs = []
    for name in ("a", "b"):
        out = tmp_path / name
        subprocess.run([sys.executable, str(ROOT / "scripts/generate_dataset.py"), "--normal", "12",
                        "--ambiguous", "2", "--adversarial", "6", "--out", str(out)], check=True, capture_output=True)
        outs.append(out)
    files = sorted(p.relative_to(outs[0]) for p in outs[0].rglob("*.xml"))
    assert files
    for f in files:
        assert (outs[0] / f).read_bytes() == (outs[1] / f).read_bytes()


def test_scripts_show_help_without_aws():
    for script in ("generate_dataset.py", "benchmark_fast.py", "grounding_fault_injection.py"):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--help"], capture_output=True, text=True)
        assert r.returncode == 0, (script, r.stderr[-500:])
