"""Preflight on files written by the real oracle runner (stub model), in the ScaleSR environment."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
EVAL = HERE.parents[1] / "scripts/eval"
sys.path.insert(0, str(EVAL))
import run_eval


def test_preflight(tmp_path):
    if not Path(run_eval.MAIN_PYTHON).exists():
        pytest.skip("ScaleSR environment missing")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    done = subprocess.run([run_eval.MAIN_PYTHON, str(HERE / "preflight_checks.py"), str(tmp_path)],
                          cwd=tmp_path, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    values = [json.loads(line[7:]) for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    accepted = next(v for v in values if v["check"] == "accepts")
    assert accepted["cells"] == 9 and accepted["changed"] > 0 and accepted["smoke"]
    assert accepted["weights"]["released"] is accepted["base_model"]["released"] is False
    assert [w.split(":")[0] for w in accepted["warnings"]] == [
        "NOT THE RELEASED ScaleSR-LoRA weights", "NOT THE RELEASED SenseNova-U1.5-8B-MoT base model"]
    released = next(v for v in values if v["check"] == "released")
    assert released["weights"]["released"] is released["base_model"]["released"] is True
    assert released["warnings"] == []
    assert released["base_model"]["sha256"] == "8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969"
    sources = [[p.name, hashlib.sha256(p.read_bytes()).hexdigest()] for p in sorted(EVAL.glob("*.py"))]
    assert len(sources) == 9 and released["harness"] == hashlib.sha256(json.dumps(sources).encode()).hexdigest()
    old, = next(v for v in values if v["check"] == "old code")["warnings"]
    assert old.startswith("PREDICTIONS WERE MADE BY OTHER RUNNER CODE: " + "0" * 64)
    refusals = [v for v in values if v["check"] == "refuses"]
    assert [v for v in refusals if v["reason"] not in (v["message"] or "")] == []
    assert len(refusals) == 47
    levels = {v["case"]: v for v in values if v["check"] == "level"}
    assert levels["level 2"]["message"] is None and levels["level 2"]["level"] == 2 and levels["level 2"]["run"] is None
    assert "LQ_lv1" in levels["level 1 as 2"]["message"] and "LQ_lv1" in levels["mixture"]["message"]
    assert "level None" in levels["no level"]["message"]
    external = [v["message"] for v in values if v["check"] == "external digest"]
    assert len(external) == 2 and all("no meaning for external images" in (m or "") for m in external)
