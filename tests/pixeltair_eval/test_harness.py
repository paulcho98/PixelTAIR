"""Pure-CPU tests of the harness: text rules, geometry, id checks, crops with a stub
recognizer, background metrics, bootstrap, and the command-line stages on saved data."""
import csv
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

EVAL = Path(__file__).resolve().parents[2] / "scripts/eval"
sys.path.insert(0, str(EVAL))
import background
import crops
import effects
import evalcommon as common
import run_eval
import score_spotting
import spot

SAVED = Path("/collaborator/Agent/results/scalesr_realtext_v1")
TESTR = Path("/envs/conda/TESTR_tair/bin/python")


def box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


# ------------------------------------------------------------ rules

def test_text_rules():
    assert common.normalize_text("Don't STOP!") == "dontstop"
    assert common.normalize_text("&") == "" and common.normalize_text("é1") == "1"
    assert common.passes_text_filter("a" * 25) and not common.passes_text_filter("a" * 26)
    assert not common.passes_text_filter("é") and not common.passes_text_filter("")
    assert common.edit_distance("kitten", "sitting") == 3
    assert common.edit_distance("", "abc") == 3 and common.edit_distance("abc", "") == 3


def test_size_bins():
    assert [common.size_bin(v) for v in (7.9, 8, 12, 16, 24, 32, 47.9, 48, 500)] == [
        "<8", "8-12", "12-16", "16-24", "24-32", "32-48", "32-48", "48+", "48+"]
    assert common.short_side(box(10, 10, 110, 30)) == pytest.approx(20, abs=1e-3)
    s = 2 ** -0.5  # the same box rotated by 45 degrees
    rotated = [[200 + s * (x - y), 200 + s * (x + y)] for x, y in box(0, 0, 100, 20)]
    assert common.short_side(rotated) == pytest.approx(20, abs=1e-2)


# ------------------------------------------------------------ manifest and ids

def row(name, *instances):
    return {"id": name, "lq": "", "hq": "", "evaluator_filename": name + ".png",
            "instances": [{"text": t, "polygon": p} for t, p in instances]}


def png(tag="", value=0):
    """Bytes of a 512x512 PNG; readers ignore what follows the image data."""
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (512, 512), (value,) * 3).save(out, "PNG")
    return out.getvalue() + tag.encode()


def test_manifest_checks():
    def parse(rows):
        return common.parse_manifest("".join(json.dumps(r) + "\n" for r in rows).encode())

    good = row("a", ("X", box(0, 0, 9, 9)))
    assert parse([good])[0]["id"] == "a"
    for bad, reason in (([good, good], "duplicate"), ([dict(good, evaluator_filename="b.png")], "not <id>.png"), ([], "empty"),
                        ([row("a", ("X", [[0, 1], [2, 3]]))], "polygon"), ([row("a", (3, box(0, 0, 9, 9)))], "not a string")):
        with pytest.raises(ValueError, match=reason):
            parse(bad)


def test_prediction_folder_ids(tmp_path):
    for name in "ab":
        (tmp_path / (name + ".png")).write_bytes(b"x")
    common.check_prediction_folder(tmp_path, ["b", "a"])
    for ids in (["a", "b", "c"], ["a"]):
        with pytest.raises(ValueError, match="different ids"):
            common.check_prediction_folder(tmp_path, ids)


def test_artifacts_belong_to_one_invocation(tmp_path):
    path = tmp_path / "a.json"
    common.write_artifact(path, "r1", "score", "C1", "testr", value=1)
    assert common.read_artifact(path, "r1", "score", "C1", "testr")["value"] == 1
    for label, reason in ((("r2", "score", "C1", "testr"), "wrong run_id"), (("r1", "spot", "C1", "testr"), "wrong stage"),
                          (("r1", "score", "C2", "testr"), "wrong cell"), (("r1", "score", "C1", "abcnetv2"), "wrong spotter")):
        with pytest.raises(ValueError, match=reason):
            common.read_artifact(path, *label)
    with pytest.raises(FileExistsError):
        common.write_artifact(path, "r1", "score", "C1", "testr", value=2)
    common.write_json(path, {"value": 1})
    with pytest.raises(ValueError, match="not an artifact"):
        common.read_artifact(path, "r1", "score", "C1", "testr")


def test_manifest_against_gt():
    x, y = box(0, 0, 9, 9), box(20, 0, 29, 9)
    rows = [row("a", ("X", x), ("Y", y))]
    archive = {"a": [([(u + .4, v) for u, v in reversed(x)], "X"), ([tuple(p) for p in reversed(y)], "Y")]}
    common.check_manifest_against_gt(rows, archive)
    for bad in ([("X", x)], [("X", x), ("Z", y)], [("X", x[::-1]), ("Y", y)], [("Y", y), ("X", x)],
                [("X", x), ("Y", box(21, 0, 30, 9))], [("X", x[1:] + x[:1]), ("Y", y)]):
        with pytest.raises(ValueError):
            common.check_manifest_against_gt([row("a", *bad)], archive)


def test_ground_truth_archives_match_the_datasets():
    for info in common.DATASETS.values():
        assert len(common.read_gt_zip(info["gt_zip"])) == info["images"]


# ------------------------------------------------------------ crops

class StubRecognizer:
    """Reads the mean brightness of the crop as a letter."""

    def read(self, batch):
        return ["AB"[int(c.mean() > 0)] for c in batch]


def stub_crops(images, polygons, size=(32, 128)):
    import torch
    from torch.nn.functional import interpolate

    out = []
    for index, polygon in polygons:
        (x0, y0), (x1, y1) = np.min(polygon, 0).astype(int), np.max(polygon, 0).astype(int)
        out.append(interpolate(images[index][None, :, y0:y1, x0:x1], size))
    return torch.cat(out)


def real_crops():
    try:
        return crops.load_ocr()[1]
    except ImportError as error:
        pytest.skip("scalesr.losses.ocr: %s" % error)


@pytest.mark.parametrize("implementation", [lambda: stub_crops, real_crops], ids=["stub", "scalesr"])
def test_crop_reading_keeps_order(implementation):
    pytest.importorskip("torch")
    cropper = implementation()
    dark, bright, other = box(0, 0, 40, 10), box(0, 100, 40, 110), box(0, 200, 40, 210)
    rows = [row("a", ("B", bright), ("two words", other), ("&", other), ("é", other), ("a", dark)),
            row("b"), row("c", ("A", bright))]
    pixels = np.zeros((512, 512, 3), np.uint8)
    pixels[100:110, :40] = 255
    stub = StubRecognizer()
    selected, counts = crops.select_instances(rows)
    assert selected == {"a": [0, 1, 4], "b": [], "c": [0]}  # a space is no reason to skip
    assert counts == {"instances": 6, "failed_text_filter": 1,
                      "empty_after_normalization": 1, "scored": 4}
    for batch in (1, 256):
        assert crops.read_cell(rows, lambda name: pixels, selected, stub, cropper, "cpu", batch) == {
            "a": ["B", "A", "A"], "b": [], "c": ["B"]}
    readings = {"a": ["B", "TwoWords", "A"], "b": [], "c": ["B"]}
    items = crops.cell_items(rows, selected, readings)
    assert [(i["index"], i["correct"], i["bin"]) for i in items["a"]] == [(0, 1, "8-12"), (1, 1, "8-12"), (4, 1, "8-12")]
    assert crops.score_reading("a", "A") == {"correct": 1, "edits": 0, "length": 1}
    assert crops.score_reading("It's", "ITZ") == {"correct": 0, "edits": 1, "length": 3}


# ------------------------------------------------------------ background

def test_background_regions():
    polygons = [box(100, 100, 200, 150), box(150, 100, 250, 150)]
    mask = background.text_mask(polygons)
    assert mask[125, 175] and mask[125, 110] and not mask[125, 300]
    assert mask.sum() == 151 * 51  # overlap stays filled, borders included
    reference = np.full((512, 512, 3), 100, np.uint8)
    changed = reference.copy()
    changed[mask] += 10
    result = background.compare(changed, reference, mask)
    assert result["in"] == {"squared_error": 100 * 3 * 151 * 51, "values": 3 * 151 * 51}
    assert result["out"]["squared_error"] == 0
    assert background.compare(changed, reference, background.text_mask([]))["in"]["values"] == 0


def test_background_isolated_lpips_ignores_text_changes(monkeypatch):
    """With a model that leaks everywhere, only the isolated value is free of text changes."""
    monkeypatch.setattr(background, "lpips_map", lambda model, a, b, device: np.full((512, 512), np.abs(a * 1. - b).mean()))
    mask = background.text_mask([box(100, 100, 200, 150)])
    reference = np.full((512, 512, 3), 100, np.uint8)
    text, outside = reference.copy(), reference.copy()
    text[mask] += 10
    outside[300, 300] += 10
    result = background.compare(text, reference, mask, model=True)
    assert result["lpips_out"] > 0 and result["lpips_out_isolated"] == 0
    assert background.compare(outside, reference, mask, model=True)["lpips_out_isolated"] > 0


def test_background_rows():
    def image(error_in, values_in, error_out):
        return {"in": {"squared_error": error_in, "values": values_in}, "out": {"squared_error": error_out, "values": 10 ** 7},
                "lpips_in": .2 if values_in else None, "lpips_out": .1, "lpips_out_isolated": 0.}

    comparison = {"per_image": {"a": image(1000, 10, 0), "b": image(0, 0, 1), "c": image(100, 10, 10 ** 9)}}
    rows = {r["metric"]: r for r in effects.background_rows("C1", comparison, list("abc"), effects.bootstrap_weights(3, 500))}
    assert len(rows) == 7 and rows["psnr_in_capped100"]["comparison"] == "C1 vs C0"
    db = lambda mse: 10 * np.log10(255 ** 2 / mse)
    assert rows["psnr_in_capped100"]["value"] == pytest.approx((db(100) + db(10)) / 2) and rows["psnr_in_capped100"]["images"] == 2
    assert rows["psnr_in_pooled"]["value"] == pytest.approx(db(1100 / 20))
    out = rows["psnr_out_capped100"]
    assert (out["identical"], out["clipped"]) == (1, 1) and out["value"] == pytest.approx((200 + db(100)) / 3)
    assert rows["lpips_in"]["value"] == pytest.approx(.2) and rows["lpips_in"]["images"] == 2
    assert rows["psnr_in_pooled"]["no_region"] == 1 and rows["psnr_in_pooled"]["identical"] == 0


def test_pooled_psnr_interval_keeps_exact_equality():
    """One identical image and one with a single changed value: a quarter of the draws have no
    error at all, so the upper bound is infinite. That differs from a region without pixels."""
    region = lambda error, values: {"squared_error": error, "values": values}
    comparison = {"per_image": {"a": {"in": region(0, 100), "out": region(0, 0)}, "b": {"in": region(1, 100), "out": region(0, 0)}}}
    rows = {r["metric"]: r for r in effects.background_rows("C1", comparison, ["a", "b"], effects.bootstrap_weights(2))}
    inside, outside = rows["psnr_in_pooled"], rows["psnr_out_pooled"]
    assert inside["ci_high"] == np.inf and inside["ci_low"] == pytest.approx(10 * np.log10(255 ** 2 * 100))
    assert inside["undefined_replicates"] == 0 and (inside["identical"], inside["no_region"]) == (1, 0)
    assert np.isnan(outside["value"]) and np.isnan(outside["ci_high"]) and outside["undefined_replicates"] == 1
    assert (outside["images"], outside["identical"], outside["no_region"]) == (0, 0, 2)


# ------------------------------------------------------------ statistics

def test_metric_conventions():
    assert effects.Metric([1, 0], [2, 2]).value() == 0.25
    assert np.isnan(effects.Metric([0], [0]).value()) and effects.Metric([0], [0], empty=0.0).value() == 0
    weights = effects.bootstrap_weights(50, 200)
    assert (weights.sum(1) == 50).all()
    assert (weights == effects.bootstrap_weights(50, 200)).all()


def test_bootstrap_is_paired_and_calibrated():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 10, 1000)
    weights = effects.bootstrap_weights(1000)
    cells = {"C0": {"m": effects.Metric(base, np.ones(1000))},
             "C1": {"m": effects.Metric(base + 1, np.ones(1000))},
             "C2": {"m": effects.Metric(base + rng.normal(0, 1, 1000), np.ones(1000))}}
    constant, noisy = effects.effect_rows(cells, weights)
    assert constant["contrast"] == "C1-C0" and constant["ci_excludes_0"]
    assert constant["ci_low"] == pytest.approx(1) and constant["ci_high"] == pytest.approx(1)
    assert noisy["ci_high"] - noisy["ci_low"] == pytest.approx(2 * 1.96 / 1000 ** 0.5, rel=0.1)


def test_bootstrap_ratios_equal_a_plain_loop():
    """Unequal denominators: every replicate is the ratio of sums over the drawn images."""
    rng = np.random.default_rng(1)
    images, replicates = 30, 200
    bottom = {c: rng.integers(0, 9, images) for c in ("C0", "C1")}
    top = {c: rng.binomial(bottom[c], .5) for c in bottom}
    weights = effects.bootstrap_weights(images, replicates)
    differences = []
    for draw in weights:
        chosen = [i for i in range(images) for _ in range(int(draw[i]))]
        assert len(chosen) == images
        a, b = (sum(top[c][i] for i in chosen) / sum(bottom[c][i] for i in chosen) for c in ("C1", "C0"))
        differences.append(a - b)
    result, = effects.effect_rows({c: {"m": effects.Metric(top[c], bottom[c])} for c in bottom}, weights)
    assert (result["ci_low"], result["ci_high"]) == pytest.approx(tuple(np.percentile(differences, [2.5, 97.5])))
    assert result["difference"] == pytest.approx(top["C1"].sum() / bottom["C1"].sum() - top["C0"].sum() / bottom["C0"].sum())


def test_undefined_intervals_are_not_called_insignificant():
    empty = {c: {"m": effects.Metric(np.zeros(5), np.zeros(5))} for c in ("C0", "C1")}
    result, = effects.effect_rows(empty, effects.bootstrap_weights(5, 100))
    assert result["ci_excludes_0"] == "undefined" and result["images"] == 0 and result["undefined_replicates"] == 1
    rare = {c: {"m": effects.Metric([v, 0, 0, 0, 0], [1, 0, 0, 0, 0])} for c, v in (("C0", 0), ("C1", 1))}
    result, = effects.effect_rows(rare, effects.bootstrap_weights(5, 1000))
    assert result["images"] == 1 and result["treated_denominator"] == 1 and .2 < result["undefined_replicates"] < .5


def test_effect_signs_follow_the_spec():
    weights = effects.bootstrap_weights(4, 100)
    values = dict(zip(common.CELLS, (0, 1, 3, 7, 15, 31, 63, 127, 255)))
    cells = {c: {"m": effects.Metric(np.full(4, v), np.ones(4))} for c, v in values.items()}
    assert {r["contrast"]: r["difference"] for r in effects.effect_rows(cells, weights)} == {
        "C1-C0": 1, "C2-C0": 3, "C3-C2": 4, "C4-C3": 8, "C6-C2": 60, "C7-C4": 112, "C4u-C4": 240}


def test_shuffle_rates():
    texts = {"a": ["ONE", "TWO"], "b": ["X", "Y", "Z"], "c": ["RED CAR", "BLUE", "GREEN"], "d": []}
    given = {"a": ["TWO", "ONE"], "b": ["x", None, "&"], "c": ["BLUE", "GREEN", "RED CAR"], "d": []}
    rows_in = [row(i, *[(t, box(0, 0, 90, 20)) for t in texts[i]]) for i in texts]
    experiment = SimpleNamespace(rows=rows_in, ids=list(texts), given=given)

    def readings(values):
        return {"per_image": {i: [{"index": k, "reading": r} for k, r in enumerate(values[i])] for i in values}}

    c5 = readings({"a": ["two", "one"], "b": ["x", "Y", "z"], "c": ["redcar", "?", "red car"], "d": []})
    c4 = readings({"a": ["one", "one"], "b": ["X", "Y", "Z"], "c": ["Red Car", "blue", "green"], "d": []})
    rows, summary = effects.shuffle_rows(experiment, c5, c4, 500)
    assert summary == {"images": 2, "boxes": 5, "boxes_given_unscorable_string": 1}
    rates = {(r["outcome"].split()[2], r["cell"]): r["rate"] for r in rows}
    assert rates == pytest.approx({
        ("shuffled-in", "C5"): .6, ("shuffled-in", "C4"): .2, ("shuffled-in", "C5-C4"): .4,
        ("true", "C5"): .2, ("true", "C4"): .8, ("true", "C5-C4"): -.6})
    # Only draws of a and c exist, so the interval spans their own differences: 1/2 and 1/3.
    wrong = next(r for r in rows if r["cell"] == "C5-C4")
    assert (wrong["ci_low"], wrong["ci_high"]) == pytest.approx((1 / 3, 1 / 2))
    given["c"] = given["c"][:2]
    with pytest.raises(ValueError, match="not aligned"):
        effects.shuffle_rows(experiment, c5, c4, 50)
    del given["c"]
    with pytest.raises(ValueError, match="different ids"):
        effects.shuffle_rows(experiment, c5, c4, 50)


# ------------------------------------------------------------ one invocation

class Fake:
    """An evaluation of three images whose GPU stages are replaced by made-up results."""

    cells = ("C0", "C1", "C4", "C5")

    def __init__(self, folder, run_id="run1", smoke=False, lpips=True):
        self.folder, self.run_id, self.smoke, self.lpips = folder, run_id, smoke, lpips
        self.out = folder / "eval"
        self.rows = [row(i, ("ONE", box(0, 0, 90, 20)), ("TWO", box(0, 50, 90, 70))) for i in "abc"]
        for cell in self.cells:
            (folder / "pred" / cell).mkdir(parents=True, exist_ok=True)
            for r in self.rows:
                (folder / "pred" / cell / (r["id"] + ".png")).write_bytes(png(cell + r["id"]))

    def preflight(self):
        """What preflight.py writes after its checks (tested in test_preflight.py)."""
        run = {"base_model": "b", "weights": "w", "base_model_sha256": "1", "weights_sha256": "2", "code_sha256": "3", "seed": 0}
        common.write_artifact(self.out / "experiment.json", self.run_id, "preflight", **{
            "dataset": "realtext", "level": None, "smoke": self.smoke, "manifest": "m", "manifest_sha256": "4",
            "rows": self.rows, "predictions": str(self.folder / "pred"), "run": run,
            "weights": {"sha256": "2", "released": True}, "base_model": {"sha256": "1", "released": True},
            "current_runner_code": "3", "harness_code": "5", "given": {i: ["TWO", "ONE"] for i in "abc"},
            "cells": {c: {i: common.sha256(self.folder / "pred" / c / (i + ".png")) for i in "abc"} for c in self.cells}})

    @property
    def experiment(self):
        return common.Experiment(self.out / "experiment.json", self.run_id)

    def counts(self, cell, spotter, mode):
        """{id: (gt, det, tp_det, tp_e2e)}, different for every image, cell, spotter and mode."""
        extra = common.CELLS.index(cell) + 10 * common.SPOTTERS.index(spotter)
        hits = {"a": (2, 1, 1), "b": (1, 0, 0), "c": (2, 2, 1)}  # tp_det, tp_e2e full, tp_e2e none
        if cell == "C0":
            hits["a"] = (1, 1, 0)
        if spotter == "abcnetv2":
            hits["c"] = (1, 1, 0)
        return {i: (2, 2 + extra + k, tp, full if mode == "full" else none) for k, (i, (tp, full, none)) in enumerate(hits.items())}

    def score(self, cell, spotter):
        results = {mode: {"per_image": {i: dict(zip(("gt", "det", "tp_det", "tp_e2e"), c))
                                        for i, c in self.counts(cell, spotter, mode).items()}} for mode in ("none", "full")}
        common.write_artifact(self.out / "scores" / spotter / (cell + ".json"), self.run_id, "score", cell, spotter,
                              information={}, results=results)

    def crops(self, cell):
        selected, _ = crops.select_instances(self.rows)
        common.write_artifact(self.out / "crops" / (cell + ".json"), self.run_id, "crops", cell, information={},
                              per_image=crops.cell_items(self.rows, selected, {i: ["one", "two"] for i in "abc"}))

    def background(self, cell):
        inside = 3 * int(background.text_mask([i["polygon"] for i in self.rows[0]["instances"]]).sum())
        image = {"in": {"squared_error": 5, "values": inside}, "out": {"squared_error": 0, "values": 3 * 512 * 512 - inside}}
        if self.lpips:
            image.update(lpips_in=.1, lpips_out=.1, lpips_out_isolated=0.)
        common.write_artifact(self.out / "background" / (cell + ".json"), self.run_id, "background", cell, information={},
                              lpips_missing=None if self.lpips else "gone", per_image={i: image for i in "abc"})

    def all(self):
        self.preflight()
        for cell in self.cells:
            for spotter in common.SPOTTERS:
                self.score(cell, spotter)
            self.crops(cell)
            if cell != "C0":
                self.background(cell)
        return self

    def report(self, cells=None, **options):
        effects.report(self.experiment, self.out, cells or self.cells, replicates=50, **options)

    def edit(self, name, change):
        path = self.out / name
        value = common.read_json(path)
        change(value)
        common.write_json(path, value)

    def table(self, name):
        with open(self.out / (name + ".csv")) as f:
            return list(csv.DictReader(f))


def test_report_is_complete(tmp_path):
    fake = Fake(tmp_path).all()
    fake.report()
    rows = fake.table("effects")
    assert {r["contrast"] for r in rows} == {"C1-C0"} and {r["status"] for r in rows} == {"complete"}
    assert not any("psnr" in r["metric"] or "lpips" in r["metric"] for r in rows)
    assert len(rows) == 2 * 9 + 2 * 8
    direct = fake.table("background")
    assert {r["comparison"] for r in direct} == {"C1 vs C0", "C4 vs C0", "C5 vs C0"} and len(direct) == 21
    assert {r["cell"]: r["rate"] for r in fake.table("shuffle") if "true" in r["outcome"]} == {"C5": "1.0", "C4": "1.0", "C5-C4": "0.0"}
    text = (fake.out / "effects.md").read_text()
    assert "compares a cell directly with C0" in text and "INCOMPLETE" not in text
    assert "Dataset: realtext, 3 images" in text and "Weights: 2 (released, w)" in text and "Base model: 1 (released, b)" in text
    assert "Evaluation code: 5" in text and "WARNING" not in text
    with pytest.raises(FileExistsError):
        fake.report()


def test_reported_spotting_values(tmp_path):
    """Named rows of both tables against numbers written out by hand. Per image and cell,
    det = 2, 3, 4 plus an offset, gt = 2: precision, recall and F1 all differ."""
    fake = Fake(tmp_path).all()
    fake.report()
    cells = {(r["cell"], r["metric"]): float(r["value"]) for r in fake.table("cells")}
    # (cell, spotter): detections, then hits for det, e2e_none, e2e_full; 6 ground-truth boxes.
    table = {("C0", "testr"): (9, 4, 1, 3), ("C1", "testr"): (12, 5, 2, 3),
             ("C0", "abcnetv2"): (39, 3, 0, 2), ("C1", "abcnetv2"): (42, 4, 1, 2)}
    values = {}
    for (cell, spotter), (detections, *hits) in table.items():
        for task, hit in zip(("det", "e2e_none", "e2e_full"), hits):
            for name, value in (("P", hit / detections), ("R", hit / 6), ("F1", 2 * hit / (detections + 6))):
                values[cell, "%s_%s_%s" % (spotter, task, name)] = value
    assert {k: cells[k] for k in values} == pytest.approx(values)
    assert cells["C1", "testr_e2e_none_P"] == pytest.approx(1 / 6) and cells["C1", "testr_e2e_none_R"] == pytest.approx(1 / 3)
    rows = {r["metric"]: r for r in fake.table("effects") if r["contrast"] == "C1-C0"}
    for metric in {m for _, m in values}:
        treated, reference = values["C1", metric], values["C0", metric]
        assert [float(rows[metric][k]) for k in ("treated", "reference", "difference")] == pytest.approx(
            [treated, reference, treated - reference]), metric
    assert rows["testr_e2e_none_P"]["treated_denominator"] == "12" and rows["testr_e2e_none_R"]["treated_denominator"] == "6"


def test_report_names_level_and_flags_unusual_models(tmp_path):
    fake = Fake(tmp_path).all()

    def change(experiment):
        experiment.update(dataset="satext", level=1, weights={"sha256": "2", "released": False},
                          base_model={"sha256": "1", "released": False}, current_runner_code="new")

    fake.edit("experiment.json", change)
    fake.report()
    text = (fake.out / "effects.md").read_text()
    assert "Dataset: satext, level 1, 3 images" in text
    assert "**WARNING: NOT THE RELEASED ScaleSR-LoRA weights: 2" in text
    assert "**WARNING: NOT THE RELEASED SenseNova-U1.5-8B-MoT base model: 1" in text
    assert "**WARNING: PREDICTIONS WERE MADE BY OTHER RUNNER CODE: 3, the current code is new" in text
    assert text.index("WARNING") < text.index("Dataset:")


def test_shuffle_report_needs_both_cells(tmp_path):
    fake = Fake(tmp_path).all()
    fake.report(cells=["C0", "C1", "C4"])
    assert not (fake.out / "shuffle.csv").exists()
    assert "Shuffled strings" not in (fake.out / "effects.md").read_text()


@pytest.mark.parametrize("name, change, reason", [
    # Files of another invocation, spotter or cell.
    ("scores/testr/C1.json", lambda v: v["artifact"].update(run_id="run0"), "wrong run_id 'run0'"),
    ("scores/abcnetv2/C1.json", lambda v: v["artifact"].update(spotter="testr"), "wrong spotter 'testr'"),
    ("crops/C1.json", lambda v: v["artifact"].update(cell="C4"), "wrong cell 'C4'"),
    ("background/C1.json", lambda v: v["artifact"].update(run_id="run0"), "wrong run_id 'run0'"),
    # Spotting.
    ("scores/testr/C1.json", lambda v: v["results"].pop("full"), "expected none and full"),
    ("scores/testr/C1.json", lambda v: v["results"]["full"]["per_image"].pop("b"), "different ids"),
    ("scores/testr/C1.json", lambda v: v["results"]["none"]["per_image"]["b"].pop("det"), "bad counts"),
    ("scores/testr/C1.json", lambda v: v["results"]["none"]["per_image"]["b"].update(gt=1), "the manifest has 2"),
    ("scores/testr/C1.json", lambda v: v["results"]["none"]["per_image"]["b"].update(tp_e2e=2), "impossible counts"),
    # Crops.
    ("crops/C1.json", lambda v: v["per_image"]["b"].pop(), "readings for 2 scored instances"),
    ("crops/C1.json", lambda v: v["per_image"]["b"].reverse(), "not those of the manifest"),
    ("crops/C1.json", lambda v: v["per_image"]["b"][0].update(text="FOREIGN"), "not those of the manifest"),
    ("crops/C1.json", lambda v: v["per_image"]["b"][0].update(bin="<8"), "not those of the manifest"),
    ("crops/C1.json", lambda v: v["per_image"]["b"][0].update(correct=0), "not those of the manifest"),
    ("crops/C1.json", lambda v: v["per_image"]["b"][0].pop("reading"), "without a reading"),
    # Background.
    ("background/C1.json", lambda v: [i.pop("lpips_in") for i in v["per_image"].values()], "has the fields"),
    ("background/C1.json", lambda v: v["per_image"]["b"].update(lpips_out=None), "lpips_out is None"),
    ("background/C1.json", lambda v: v["per_image"]["b"]["in"].update(values=7), "in region has 7 values"),
    ("background/C1.json", lambda v: v["per_image"]["b"]["out"].pop("squared_error"), "bad out region"),
    ("background/C1.json", lambda v: v.update(lpips_missing="gone"), "has no LPIPS: gone"),
])
def test_report_refuses_wrong_files(tmp_path, name, change, reason):
    fake = Fake(tmp_path).all()
    fake.edit(name, change)
    with pytest.raises(ValueError, match=re.escape(reason)):
        fake.report()
    assert not any((fake.out / report).exists() for report in effects.REPORTS)


def test_missing_file_is_an_error_even_in_smoke_runs(tmp_path):
    fake = Fake(tmp_path, smoke=True).all()
    (fake.out / "crops/C1.json").unlink()
    with pytest.raises(FileNotFoundError):
        fake.report()


def test_smoke_reports_are_always_incomplete(tmp_path):
    whole, partial = Fake(tmp_path / "1", smoke=True).all(), Fake(tmp_path / "2", smoke=True, lpips=False).all()
    whole.report()
    partial.report(stages=["crops", "background"], spotters=["testr"])
    for fake in (whole, partial):
        assert "**INCOMPLETE: smoke run" in (fake.out / "effects.md").read_text()
        for name in ("effects", "cells", "background", "shuffle"):
            assert {r["status"] for r in fake.table(name)} == {"INCOMPLETE"}
    text = (partial.out / "effects.md").read_text()
    assert "no score stage" in text and "no abcnetv2" in text and "C1 without LPIPS (gone)" in text


def test_production_report_needs_everything(tmp_path):
    fake = Fake(tmp_path).all()
    with pytest.raises(ValueError, match="no background stage"):
        fake.report(stages=["score", "crops"])
    with pytest.raises(ValueError, match="no abcnetv2"):
        fake.report(spotters=["testr"])


def test_images_are_verified_when_read(tmp_path):
    fake = Fake(tmp_path)
    fake.preflight()
    assert fake.experiment.image("C1", "a").shape == (512, 512, 3)
    (tmp_path / "pred/C1/a.png").write_bytes(png("new"))
    with pytest.raises(ValueError, match="changed after the preflight"):
        fake.experiment.image("C1", "a")
    with pytest.raises(ValueError, match="cell C2 is not part"):
        fake.experiment.image("C2", "a")
    with pytest.raises(ValueError, match="wrong run_id"):
        common.Experiment(fake.out / "experiment.json", "other")


def test_background_stage_requires_lpips(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(background, "load_lpips", lambda device: (None, "gone"))
    for smoke in (False, True):
        fake = Fake(tmp_path / str(smoke), smoke=smoke)
        fake.preflight()
        output = fake.out / "background/C1.json"
        monkeypatch.setattr(sys, "argv", ["background.py", "--run-id", "run1", "--experiment", str(fake.out / "experiment.json"),
                                          "--cell", "C1", "--output", str(output)])
        if smoke:
            background.main()
            assert common.read_json(output)["lpips_missing"] == "gone"
        else:
            with pytest.raises(SystemExit, match="LPIPS is required"):
                background.main()


def test_spotter_predictions_must_be_of_this_run_spotter_cell_and_image(tmp_path):
    fake = Fake(tmp_path)
    fake.preflight()
    experiment = fake.experiment

    def write(folder, i, run_id="run1", cell="C1", spotter="testr", sha=None):
        common.write_artifact(folder / (i + ".json"), run_id, "spot", cell, spotter, id=i,
                              image_sha256=sha or experiment.hashes("C1")[i],
                              predictions=[{"polygon": box(0, 0, 9, 9), "text": i, "score": .5}])

    good = tmp_path / "good"
    for i in "abc":
        write(good, i)
    assert [r["rec"] for r in score_spotting.load_records(good, experiment, "C1", "testr")] == list("abc")
    with pytest.raises(ValueError, match="wrong spotter 'testr', expected 'abcnetv2'"):  # a swapped folder
        score_spotting.load_records(good, experiment, "C1", "abcnetv2")
    for name, options, reason in (("spotter", {"spotter": "abcnetv2"}, "wrong spotter 'abcnetv2'"),
                                  ("run", {"run_id": "run0"}, "wrong run_id 'run0'"), ("cell", {"cell": "C4"}, "wrong cell 'C4'"),
                                  ("image", {"sha": "0"}, "another image")):
        for i in "abc":  # one foreign file among good ones
            write(tmp_path / name, i, **(options if i == "b" else {}))
        with pytest.raises(ValueError, match=reason):
            score_spotting.load_records(tmp_path / name, experiment, "C1", "testr")
    write(tmp_path / "missing", "a")
    with pytest.raises(ValueError, match="different ids"):
        score_spotting.load_records(tmp_path / "missing", experiment, "C1", "testr")


def test_decoder_never_sees_a_path():
    class Evaluator:
        def instances_to_coco_json(self, instances, inputs):
            self.inputs = inputs
            return [{"polys": [[0, 0]], "rec": "A", "score": .5}]

    evaluator = Evaluator()
    assert spot.decode(evaluator, "abcnetv2", None, "a") == [{"polygon": [[0, 0]], "text": "A", "score": .5}]
    assert evaluator.inputs["file_name"] == "a.png"


# ------------------------------------------------------------ driver

class FakeRun:
    """Replaces run_eval.run: made-up results for the GPU stages, the real effects stage."""

    def __init__(self, fake, monkeypatch, fail_at=None):
        self.fake, self.monkeypatch, self.fail_at, self.calls = fake, monkeypatch, fail_at, []

    def __call__(self, python, script, arguments, gpu="", dry_run=False):
        arguments = [str(a) for a in arguments]
        option = lambda name: arguments[arguments.index(name) + 1]
        self.calls.append((script, arguments))
        if dry_run:
            return
        if script == self.fail_at:
            raise subprocess.CalledProcessError(1, script)
        self.fake.run_id = option("--run-id")
        if script == "preflight.py":
            self.fake.smoke = "--smoke" in arguments
            self.fake.preflight()
        elif script == "score_spotting.py":
            self.fake.score(option("--cell"), option("--spotter"))
        elif script in ("crops.py", "background.py"):
            getattr(self.fake, script[:-3])(option("--cell"))
        elif script == "effects.py":
            self.monkeypatch.setattr(sys, "argv", [script] + arguments)
            effects.main()


def drive(monkeypatch, tmp_path, *options, out="eval", cells=Fake.cells):
    arguments = ["--dataset", "realtext", "--manifest", "m", "--predictions", str(tmp_path / "pred"), "--gpu", "0",
                 "--share-gpu", "--out", str(tmp_path / out), "--cells", *cells, *options]
    monkeypatch.setattr(sys, "argv", ["run_eval.py"] + arguments)
    run_eval.main()


@pytest.fixture
def driver(tmp_path, monkeypatch):
    fake = Fake(tmp_path)
    fake_run = FakeRun(fake, monkeypatch)
    monkeypatch.setattr(run_eval, "run", fake_run)
    monkeypatch.setattr(run_eval, "LOCKS", tmp_path)
    return fake_run


def test_driver_runs_every_stage_once(driver, tmp_path, monkeypatch):
    drive(monkeypatch, tmp_path)
    scripts = [script for script, _ in driver.calls]
    assert scripts == ["preflight.py"] + ["spot.py", "score_spotting.py"] * 8 + ["crops.py"] * 4 + ["background.py"] * 3 + ["effects.py"]
    run_id = (tmp_path / "eval/RUN_ID").read_text().strip()
    assert all(a[a.index("--run-id") + 1] == run_id for _, a in driver.calls)
    assert "Evaluation code: 5, run %s" % run_id in (tmp_path / "eval/effects.md").read_text()
    with pytest.raises(SystemExit, match="not empty"):
        drive(monkeypatch, tmp_path)
    assert len(driver.calls) == len(scripts)


def test_driver_never_continues_a_crashed_run(driver, tmp_path, monkeypatch):
    driver.fail_at = "crops.py"
    with pytest.raises(subprocess.CalledProcessError):
        drive(monkeypatch, tmp_path)
    assert not (tmp_path / "eval/effects.md").exists()
    driver.fail_at = None
    with pytest.raises(SystemExit, match="not empty"):
        drive(monkeypatch, tmp_path)


def test_two_drivers_cannot_claim_one_folder(tmp_path, monkeypatch):
    first = run_eval.claim_folder(tmp_path / "new")
    assert len(first) == 32
    monkeypatch.setattr(Path, "iterdir", lambda self: iter(()))  # the second one looked before the first wrote
    with pytest.raises(SystemExit, match="just started"):
        run_eval.claim_folder(tmp_path / "new")


@pytest.mark.parametrize("options, reason", [
    (["--stages", "score"], "score needs spot"),
    (["--stages", "crops", "effects"], "effects needs all stages"),
    (["--stages", "effects", "--smoke"], "at least one of the stages"),
    (["--spotters", "testr"], "effects needs all stages and both spotters"),
    (["--spotters", "testr", "testr"], "--spotters has duplicates"),
    (["--external"], "--external needs --stages spot score"),
    (["--external", "--stages", "score"], "--external needs --stages spot score"),
    (["--level", "2"], "realtext has no level"),
    (["--dataset", "satext"], "needs --level"),
    (["--cells", "C0", "--smoke", "--stages", "background", "effects"], "compares other cells with C0"),
    (["--cells", "C0"], "compares other cells with C0"),
    (["--external", "--stages", "spot", "score", "--base-model-sha256", ""], "no meaning with --external"),
    (["--external", "--stages", "spot", "score", "--weights-sha256", "0" * 64], "no meaning with --external"),
    (["--base-model-sha256", ""], "--base-model-sha256 is not a sha256"),
    (["--weights-sha256", "abc"], "--weights-sha256 is not a sha256"),
    (["--checkpoint", "/no/such/parseq.pt"], "checkpoint is not readable"),
    (["--main-python", "/no/such/python"], "interpreter not found"),
    (["--main-python", "no-such-python"], "interpreter not found"),
    (["--background-python", "/etc/hostname"], "not executable"),
])
def test_driver_refuses(driver, tmp_path, monkeypatch, options, reason):
    with pytest.raises(SystemExit, match=reason):
        drive(monkeypatch, tmp_path, *options)
    assert not driver.calls and not (tmp_path / "eval").exists()


def test_missing_spotter_environment_is_found_first(driver, tmp_path, monkeypatch):
    monkeypatch.setitem(run_eval.SPOTTER_PYTHON, "abcnetv2", tmp_path / "gone")
    with pytest.raises(SystemExit, match="interpreter not found"):
        drive(monkeypatch, tmp_path)
    assert not driver.calls and not (tmp_path / "eval").exists()


def test_relative_interpreters_are_resolved_from_the_callers_folder(driver, tmp_path, monkeypatch):
    """And through a symlink, which must stay: it is what makes a virtual environment."""
    (tmp_path / "env").mkdir()
    (tmp_path / "env/python").symlink_to(sys.executable)
    (tmp_path / "parseq.pt").write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    pythons = {}
    monkeypatch.setattr(run_eval, "run", lambda python, script, arguments, gpu="", dry_run=False: pythons.update({script: (python, arguments)}))
    drive(monkeypatch, tmp_path, "--main-python", "env/python", "--background-python", "./env/../env/python", "--checkpoint", "parseq.pt")
    link = str(tmp_path / "env/python")
    assert {pythons[s][0] for s in ("preflight.py", "crops.py", "background.py", "effects.py")} == {link}
    assert tmp_path / "parseq.pt" in pythons["crops.py"][1]


def test_interpreter_found_through_a_relative_path_entry(tmp_path, monkeypatch):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/some-python").symlink_to(sys.executable)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "bin")
    assert run_eval.absolute_program("some-python") == str(tmp_path / "bin/some-python")


def test_c0_only_smoke_run_leaves_background_out(driver, tmp_path, monkeypatch, capsys):
    drive(monkeypatch, tmp_path, "--smoke", cells=["C0"])
    assert [s for s, _ in driver.calls] == ["preflight.py"] + ["spot.py", "score_spotting.py"] * 2 + ["crops.py", "effects.py"]
    assert "background is left out" in capsys.readouterr().out
    assert "no background stage" in (tmp_path / "eval/effects.md").read_text()


def test_empty_checkpoint_file_is_refused(driver, tmp_path, monkeypatch):
    (tmp_path / "empty.pt").write_bytes(b"")
    with pytest.raises(SystemExit, match="checkpoint is empty"):
        drive(monkeypatch, tmp_path, "--checkpoint", str(tmp_path / "empty.pt"))
    assert not driver.calls and not (tmp_path / "eval").exists()


def test_c0_is_required_only_for_background(driver, tmp_path, monkeypatch):
    drive(monkeypatch, tmp_path, "--smoke", "--stages", "crops", "effects", cells=["C4", "C5"])
    assert driver.calls[0][1][-3:] == ["--cells", "C4", "C5"]
    assert "**INCOMPLETE" in (tmp_path / "eval/effects.md").read_text() and driver.fake.table("shuffle")
    drive(monkeypatch, tmp_path, "--dry-run", cells=["C4", "C5"], out="other")
    assert next(a for s, a in driver.calls[::-1] if s == "preflight.py")[-4:] == ["--cells", "C4", "C5", "C0"]


# ------------------------------------------------------------ command line, on saved TESTR output

def command(python, script, *arguments, cwd):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    return subprocess.run([str(python), str(EVAL / script)] + [str(a) for a in arguments],
                          cwd=cwd, env=env, capture_output=True, text=True)


@pytest.mark.skipif(not (SAVED.exists() and TESTR.exists()), reason="saved predictions or TESTR env missing")
def test_external_scoring_from_the_command_line(tmp_path):
    """preflight.py --external and score_spotting.py as the driver calls them; only the GPU
    stage between them is replaced, by TESTR's saved output for the 847 images."""
    rows = []
    for line in (SAVED / "manifest.jsonl").read_text().splitlines():
        m = json.loads(line)
        rows.append(dict(row(m["image_id"], *[
            (i["text"], [list(p) for p in zip(i["polygon"][::2], i["polygon"][1::2])]) for i in m["instances"]]),
            lq=m["lq"], hq=m["hq"]))
    listing, out = tmp_path / "m.jsonl", tmp_path / "eval"
    listing.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "pred/C0").mkdir(parents=True)
    blank = png()
    for r in rows:
        (tmp_path / "pred/C0" / (r["id"] + ".png")).write_bytes(blank + r["id"].encode())
    done = command(sys.executable, "preflight.py", "--run-id", "r1", "--dataset", "realtext", "--manifest", listing, "--external",
                   "--predictions", tmp_path / "pred", "--cells", "C0", "--output", out / "experiment.json", cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    experiment = common.Experiment(out / "experiment.json", "r1")
    for i in experiment.ids:
        saved = json.loads((SAVED / "ocr/scalesr4" / (i + ".json")).read_text())
        common.write_artifact(out / "spotting/testr/C0" / (i + ".json"), "r1", "spot", "C0", "testr", id=i,
                              image_sha256=experiment.hashes("C0")[i], predictions=saved["predictions"])

    def score(run_id, spotter="testr"):
        return command(TESTR, "score_spotting.py", "--spotter", spotter, "--run-id", run_id, "--experiment", out / "experiment.json",
                       "--cell", "C0", "--predictions", out / "spotting/testr/C0", "--output", out / "scores/testr/C0.json", cwd=tmp_path)

    done = score("r2")
    assert done.returncode != 0 and "wrong run_id 'r1', expected 'r2'" in done.stderr
    done = score("r1", "abcnetv2")
    assert done.returncode != 0 and "wrong spotter 'testr', expected 'abcnetv2'" in done.stderr
    done = score("r1")
    assert done.returncode == 0, done.stderr[-2000:]
    result = common.read_artifact(out / "scores/testr/C0.json", "r1", "score", "C0", "testr")
    assert result["results"]["none"]["scores"]["e2e"]["f1"] == pytest.approx(.4522968197879859)
    effects.check_scores(result, experiment, "scores")
    done = score("r1")
    assert done.returncode != 0 and "exists already" in done.stderr
    with pytest.raises(ValueError, match="predictions of the oracle runner"):
        effects.report(experiment, out, ["C0"])
