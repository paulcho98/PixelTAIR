"""Tests of compare_with_unit_records.py: it passes the genuine score files and nothing else.

They read UniT's records and the score files of the acceptance run, on the machine that has them.
"""
import csv
import math
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_with_unit_records as compare

ACCEPTANCE = Path("/work/pixeltair_runs/iqa_unit/acceptance")
pytestmark = pytest.mark.skipif(
    not (ACCEPTANCE.is_dir() and compare.RECORDS.is_dir()), reason="no acceptance files here")


def genuine_rows(test_set="satext_lv2"):
    with open(ACCEPTANCE / f"{test_set}_dit4sr_env.csv", newline="") as file:
        return list(csv.DictReader(file))


def update_mean(rows, metric):
    values = [float(row[metric]) for row in rows[:-1]]
    rows[-1][metric] = repr(math.fsum(values) / len(values))


def check(folder, rows, test_set="satext_lv2"):
    """The exit status or message of the checker for these rows; 0 (False) means passed."""
    path = folder / "scores.csv"
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(SystemExit) as stop:
        compare.main(["--scores", str(path), "--test-set", test_set])
    return stop.value.code


@pytest.mark.parametrize("test_set", ["realtext", "satext_lv2"])
def test_genuine_scores_pass(tmp_path, capsys, test_set):
    assert not check(tmp_path, genuine_rows(test_set), test_set)
    assert capsys.readouterr().out.endswith("PASSED\n")


def test_mean_that_differs_in_the_sixth_decimal(tmp_path, capsys):
    rows = genuine_rows()
    row = next(row for row in rows if row["id"] == "sa_827563_crop_0")
    row["lpips"] = "0.29280000925064087"
    update_mean(rows, "lpips")
    assert check(tmp_path, rows) == 1
    lpips = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("lpips"))
    assert lpips.split()[1:4] == ["0.249241", "0.249242", "DIFFER"] and "100.00%" in lpips


def test_differences_just_over_the_tolerance(tmp_path, capsys):
    rows = genuine_rows()
    folder = compare.RECORDS / "satext_lv2" / compare.RUN / "final_img_metric"
    for number, row in enumerate(rows[:12]):  # alternating signs keep the mean
        record = Decimal(str(compare.read_record(folder / f"{row['id']}.txt")["ssim"]))
        row["ssim"] = str(record + (-1) ** number * Decimal("0.0010000005"))
    update_mean(rows, "ssim")
    assert check(tmp_path, rows) == 1
    ssim = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("ssim"))
    assert "equal" in ssim and "98.80%" in ssim


def test_repeated_id(tmp_path):
    rows = genuine_rows()
    rows.insert(1, dict(rows[0]))
    assert "more than once" in check(tmp_path, rows)


def test_wrong_mean_row(tmp_path):
    rows = genuine_rows()
    rows[-1]["clipiqa"] = "0.6"
    assert "mean row is not the mean of the images: clipiqa" in check(tmp_path, rows)


def test_missing_mean_row(tmp_path):
    assert "last row is not the mean" in check(tmp_path, genuine_rows()[:-1])
