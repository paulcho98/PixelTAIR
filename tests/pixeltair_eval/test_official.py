"""Official scoring through the harness, on CPU, inside the spotter environments."""
import json
import os
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PYTHON = {name: Path("/envs/conda/%s/bin/python" % env)
          for name, env in (("testr", "TESTR_tair"), ("abcnetv2", "abcnet_tair"))}


def cpu_environment():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    return env


@pytest.fixture(scope="module", params=sorted(PYTHON))
def results(request, tmp_path_factory):
    if not PYTHON[request.param].exists():
        pytest.skip("environment missing")
    done = subprocess.run([str(PYTHON[request.param]), str(HERE / "official_checks.py"), request.param],
                          cwd=tmp_path_factory.mktemp("work"), env=cpu_environment(), capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    values = [json.loads(line[7:]) for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    return request.param, values


def test_reproduces_saved_testr_scores(results):
    spotter, values = results
    if spotter != "testr":
        pytest.skip("TESTR only")
    value = next(v for v in values if v["check"] == "saved_testr")
    assert value["images"] == 847
    for key, expected in value["expected"].items():
        assert 100 * value["scores"]["e2e"][key] == pytest.approx(expected, abs=1e-9)
    # Regression value of this harness with the October lexicon (no published reference).
    assert value["full"]["e2e"]["f1"] == pytest.approx(0.5126393041587388, abs=1e-12)
    assert value["full"]["detection"] == value["scores"]["detection"]


def test_ground_truth_against_itself(results):
    spotter, values = results
    full_hits = {"testr": {"realtext": 1850, "satext": 2146}, "abcnetv2": {"realtext": 1850, "satext": 2184}}
    checks = [v for v in values if v["check"] == "gt_self"]
    assert len(checks) == 2
    for value in checks:
        totals = value["totals"]["none"]
        assert totals["tp_det"] == totals["det"] == value["kept"]
        assert totals["tp_e2e"] == value["readable"]
        assert value["totals"]["full"]["tp_e2e"] == full_hits[spotter][value["dataset"]]
        assert value["scores"]["none"]["detection"]["precision"] == 1
        assert totals["gt"] - value["kept"] <= 4


def test_mismatches_raise(results):
    spotter, values = results
    cases = [v for v in values if v["check"] == "raises"]
    assert len(cases) == (6 if spotter == "testr" else 9) and all(v["raised"] for v in cases), cases


def test_reproduces_official_logs(results):
    _, values = results
    runs = [v for v in values if v["check"] == "official_log" and v["found"]]
    assert len(runs) == 4
    for run in runs:
        assert run["got"] == run["expected"], run["run"]


def test_predictor_input_equals_official_loader(results):
    _, values = results
    value = next(v for v in values if v["check"] == "preprocessing")
    assert value["equal"] and value["size"] == [512, 512]
