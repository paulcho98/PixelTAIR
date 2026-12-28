"""The mixed-severity training set and the mild validation panel of reader version 2."""

import functools
import json
from pathlib import Path

import data
import diagnostic_panels
import numpy as np
import paths
import test_data
import v2_common as common
import v2_data
import v2_mixed
import v2_readings
import v2_subset
import v2_targets
import yaml
from scalesr.data.degradation import Degradation
from test_v2_data_side import StandInParseq, StandInTrocr, refused, scratch, training


@functools.lru_cache(maxsize=None)
def mixed():
    return v2_mixed.build_training(scratch() / "mixed", training(), 2)


def test_the_coin():
    """On the real pool: about half, a function of the id alone, unrelated to the order of the subset."""
    ids = test_data.real_data().kept_ids
    drawn = [v2_mixed.severity(name) for name in ids]
    share = drawn.count("mild") / len(ids)
    assert abs(share - 0.5) < 4 * 0.5 / len(ids) ** 0.5, share
    assert drawn == [v2_mixed.severity(name) for name in ids] and set(drawn) == {"harsh", "mild"}
    first = v2_subset.fixed_order(ids)[:32752]
    assert abs(sum(v2_mixed.severity(name) == "mild" for name in first) / len(first) - 0.5) < 0.012
    assert v2_mixed.severity("sa_1_crop_0") == ("mild" if v2_mixed.digest("coin", "sa_1_crop_0")[0] < 128 else "harsh")
    assert not any(v2_mixed.mild_seed(n) in (data.lq_seed(123, 0, n), diagnostic_panels.seed_of(n)) for n in ids[:20000])


def test_mild_settings_are_those_of_the_diagnostic():
    settings, original = yaml.safe_load(v2_mixed.mild_yaml()), yaml.safe_load(paths.DEGRADATION.read_text())
    assert v2_mixed.mild_yaml() == (v2_mixed.DIAGNOSTIC / "panels/mild_degradation.yaml").read_bytes()
    assert settings == json.loads((v2_mixed.DIAGNOSTIC / "panels/mild/panel.json").read_text())["settings"]
    wanted = {"resize_range": [0.7875, 1.125], "resize_range2": [0.825, 1.05], "noise_range": [1, 8.25], "noise_range2": [1, 7],
              "poisson_scale_range": [0.05, 0.7875], "poisson_scale_range2": [0.05, 0.6625], "jpeg_range": [78.75, 95], "jpeg_range2": [78.75, 95]}  # fmt: skip
    kernels = {"blur_sigma": [0.2, 0.9], "blur_sigma2": [0.2, 0.525], "sinc_prob": 0, "sinc_prob2": 0, "final_sinc_prob": 0}
    for found, before, values in ((settings, original, wanted), (settings["kernel_info"], original["kernel_info"], kernels)):
        for key, value in values.items():
            assert np.allclose(found[key], value, atol=1e-9), key
        assert all(found[key] == before[key] for key in before if key not in values and key != "kernel_info")


def test_mixed_set():
    source, images = training(), mixed()
    assert images.ids == source.ids and {row["severity"] for row in images.rows} == {"harsh", "mild"}
    split, mild = v2_subset.builder(), Degradation(images.folder / "mild_degradation.yaml")
    changed = {"severity", "seed", "lq_sha256", "first_run_enlargement"}
    for old, new in zip(source.rows, images.rows, strict=True):
        assert new["severity"] == v2_mixed.severity(new["id"])
        assert {k: v for k, v in new.items() if k not in changed} == {k: v for k, v in old.items() if k not in changed}
        stored = images.low_quality_path(new).read_bytes()
        assert images.folder in images.low_quality_path(new).parents
        if new["severity"] == "harsh":
            assert {**old, "severity": "harsh"} == new and stored == source.low_quality_path(old).read_bytes()
            continue
        assert new["seed"] == v2_mixed.mild_seed(new["id"]) != old["seed"] and new["lq_sha256"] != old["lq_sha256"]
        with data.one_thread():
            small = split.low_quality(mild, v2_subset.read_image(new["hq"]), new["seed"])[1]
        assert np.array_equal(common.verified(images.low_quality_path(new), new["lq_sha256"]), small)
    counts = images.record["counts"]
    assert counts["harsh"]["images"] + counts["mild"]["images"] == len(images.ids)
    assert images.record["words"] == source.record["words"]
    again = v2_mixed.build_training(scratch() / "again", source, 1)
    assert again.manifest_sha256 == images.manifest_sha256
    refused(ValueError, v2_mixed.build_training, scratch() / "x", images)  # not from a mixed set
    refused(ValueError, v2_mixed.build_training, source.folder, source)


def test_a_changed_source_is_refused():
    from test_v2_data_side import build

    source = build()
    row = next(row for row in source.rows if v2_mixed.severity(row["id"]) == "harsh")
    source.low_quality_path(row).write_bytes(b"x")
    assert row["id"] in refused(ValueError, v2_mixed.build_training, scratch() / "mixed", source, 1)


def label(images):
    texts = [word["text"] for row in images.rows for word in row["instances"] if word["text"].isascii()]
    journal = common.Journal(images.folder, "readings_low_quality", v2_readings.identity(images, "low_quality"), images.ids)
    v2_readings.run(images, "low_quality", journal, lambda: (StandInParseq(texts), StandInTrocr(["-"] * len(texts))), "cpu")
    return journal.finish(describe=lambda rows: v2_readings.statistics(images, rows))


def test_labels_targets_and_stream_of_the_mixed_set():
    source, images = training(), v2_mixed.build_training(scratch() / "mixed", training(), 2)
    n = len(images.ids)
    assert label(images)["images"] == n and images.product("readings_low_quality")[0]["by_size"]["all"]["readable"] == n
    table = v2_targets.readable_by_severity(images.rows, images.product("readings_low_quality")[1])
    assert sum(part["all"][0] for part in table.values()) == sum(part["all"][1] for part in table.values()) == n
    assert sum(part["images"] for part in table.values()) == n and v2_targets.readable_by_severity(source.rows, {}) == {}
    first = v2_data.StoredData("low_quality", "all_words", 123, source.folder)
    second = v2_data.StoredData("low_quality", "abstain_unreadable", 123, images.folder)
    for k in range(2 * n):  # the same crops at the same places; the same picture if the coin said harsh
        a, b = first.presentation(k), second.presentation(k)
        assert a["id"] == b["id"] and a["answer"] == b["answer"]
        assert np.array_equal(np.asarray(a["image"]), np.asarray(b["image"])) == (v2_mixed.severity(a["id"]) == "harsh")


def test_mild_panel():
    import panel

    images = v2_mixed.build_panel(scratch() / "development_mild")
    rows = panel.panel_rows()
    assert images.ids == [row["id"] for row in rows] and images.record["words"] == 270
    mine = v2_data.DevelopmentPanel("low_quality", "all_words", folder=images.folder)
    harsh = [np.asarray(panel.low_quality_image(row)) for row in rows]
    mild = diagnostic_panels.load(v2_mixed.DIAGNOSTIC, "mild", rows)
    assert mine.rows == rows and mine.readable is None
    for row, image, other in zip(mild, mine.images, harsh, strict=True):
        assert np.array_equal(np.asarray(image), np.asarray(diagnostic_panels.image_of("mild", row)))
        assert not np.array_equal(np.asarray(image), other)
    refused(SystemExit, v2_data.DevelopmentPanel, "low_quality", "abstain_unreadable", folder=images.folder)
    # a stand-in that reads no word: labels exist, every word is abstained from
    journal = common.Journal(images.folder, "readings_low_quality", v2_readings.identity(images, "low_quality"), images.ids)
    v2_readings.run(images, "low_quality", journal, lambda: (StandInParseq(["-"] * 270), StandInTrocr(["-"] * 270)), "cpu")
    journal.finish()
    mine = v2_data.DevelopmentPanel("low_quality", "abstain_unreadable", folder=images.folder)
    assert sum(target.answer is None for target in mine.targets) == 5 and not any(any(v) for v in mine.readable.values())
    assert all(not record["text"] for target in mine.targets for record in target.records)


assert Path(v2_mixed.DIAGNOSTIC / "panels/mild").is_dir()
