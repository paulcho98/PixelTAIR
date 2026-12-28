"""The condition folder, its refusals, `prepare`, finished results and the condition builders."""
import json
import shutil
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
from PIL import Image

import build_conditions
import condition_folder
import conditioning
import conventions
import driver
import score_conditions
from conventions import common
from test_word_table import box, refuses

ROWS = [{"id": i, "lq": "x", "hq": "x", "evaluator_filename": i + ".png",
         "instances": [{"text": "ALPHA", "polygon": box(0, 0)}, {"text": "\u00d6Z", "polygon": box(0, 100)}, {"text": "b-2", "polygon": box(0, 200)}]}
        for i in ("one", "two")]


def write_condition(folder, hints=None, value=0, weights="w", size=512):
    folder = Path(folder)
    (folder / "C4").mkdir(parents=True)
    for row in ROWS:
        Image.fromarray(np.full((size, size, 3), value, dtype=np.uint8)).save(folder / "C4" / (row["id"] + ".png"))
    (folder / "run.json").write_text(json.dumps({"weights_sha256": weights}))
    hints = hints or {}
    (folder / "hints.jsonl").write_text("".join(json.dumps({"id": r["id"], "instances": hints.get(r["id"], [])}) + "\n" for r in ROWS))
    (folder / "COMPLETE").write_text("2\n")
    return folder


def hint(text="ALPHA", polygon=None, **more):
    return dict({"text": text, "polygon": polygon or box(0, 0)}, **more)


def in_folder(test):
    def run():
        with tempfile.TemporaryDirectory() as folder:
            test(Path(folder).resolve())
    return run


@in_folder
def test_valid_folders(tmp):
    assert condition_folder.validate(write_condition(tmp / "a"), ROWS)["hint_kind"] == "none"
    assert condition_folder.validate(write_condition(tmp / "b", {"one": [hint()]}), ROWS)["hint_kind"] == "reader"
    assert condition_folder.validate(write_condition(tmp / "c", {"one": [hint(instance_index=0)]}), ROWS)["hint_kind"] == "ground_truth"


@in_folder
def test_incomplete_or_wrong_folders_are_refused(tmp):
    def broken(name, change, **kwargs):
        folder = write_condition(tmp / name, **kwargs)
        change(folder)
        assert refuses(condition_folder.validate, folder, ROWS), name
    broken("complete", lambda f: (f / "COMPLETE").unlink())
    broken("count", lambda f: (f / "COMPLETE").write_text("3"))
    broken("missing_image", lambda f: (f / "C4/one.png").unlink())
    broken("extra_image", lambda f: shutil.copy(f / "C4/one.png", f / "C4/three.png"))
    broken("missing_row", lambda f: (f / "hints.jsonl").write_text(json.dumps({"id": "one", "instances": []}) + "\n"))
    broken("small_images", lambda f: None, size=256)


@in_folder
def test_wrong_hints_are_refused(tmp):
    cases = {
        "mixed": [hint(instance_index=0), hint("x")], "twice": [hint(instance_index=0), hint(instance_index=0)],
        "outside": [hint(instance_index=3)], "other_polygon": [hint(polygon=box(1, 0), instance_index=0)],
        "not_conditionable": [hint("\u00d6Z", box(0, 100), instance_index=1)], "empty": [hint("")],
        "over_the_limit": [hint("w%d" % n) for n in range(33)]}
    for name, hints in cases.items():
        assert refuses(condition_folder.validate, write_condition(tmp / name, {"one": hints}), ROWS), name


@in_folder
def test_hints_must_be_what_the_runner_recorded(tmp):
    folder = write_condition(tmp / "a", {"one": [hint(instance_index=0)]})
    record = folder / "C4/one.json"
    record.write_text(json.dumps({"instances": [{"text": "ALPHA", "polygon": box(0, 0)}]}))
    condition_folder.validate(folder, ROWS)
    record.write_text(json.dumps({"instances": []}))
    assert refuses(condition_folder.validate, folder, ROWS)


def plan_arguments(tmp, output="out", **changes):
    values = dict(set="tiny", manifest=None, condition=["no_text=%s" % (tmp / "no_text"), "given=%s" % (tmp / "given")], existing=[],
                  no_text="no_text", pair=["given:no_text"], same_hints=[], identical=[], title=None, output=tmp / output)
    return Namespace(**dict(values, **changes))


def with_tiny_set(test):
    """The set `tiny`: ROWS with clean images in the temporary folder."""
    @in_folder
    def run(tmp):
        before = dict(conventions.MANIFESTS), common.check_image_paths
        Image.fromarray(np.zeros((512, 512, 3), dtype=np.uint8)).save(tmp / "clean.jpg")
        rows = [dict(row, hq=str(tmp / "clean.jpg")) for row in ROWS]
        (tmp / "tiny.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        conventions.MANIFESTS["tiny"] = (tmp / "tiny.jsonl", "realtext", None)
        common.check_image_paths = lambda *a: None
        try:
            write_condition(tmp / "no_text")
            write_condition(tmp / "given", {"one": [hint(instance_index=0)]}, value=9)
            test(tmp)
        finally:
            conventions.MANIFESTS.clear()
            conventions.MANIFESTS.update(before[0])
            common.check_image_paths = before[1]
    return run


@with_tiny_set
def test_prepare_twice_and_after_a_change(tmp):
    score_conditions.prepare(plan_arguments(tmp))
    score_conditions.prepare(plan_arguments(tmp))
    plan = conventions.Plan(tmp / "out")
    assert plan.data["smoke"] and plan.image("given", "one")[0, 0, 0] == 9 and plan.hints("given")["two"] == []
    shutil.copy(tmp / "no_text/C4/one.png", tmp / "given/C4/one.png")
    assert refuses(plan.image, "given", "one")
    assert refuses(score_conditions.prepare, plan_arguments(tmp))


@with_tiny_set
def test_prepare_with_more_conditions_keeps_the_rest(tmp):
    score_conditions.prepare(plan_arguments(tmp))
    (tmp / "out/summary").mkdir()
    write_condition(tmp / "more", value=5)
    more = plan_arguments(tmp)
    more.condition = more.condition + ["more=%s" % (tmp / "more")]
    more.pair = more.pair + ["more:no_text"]
    score_conditions.prepare(more)
    assert not (tmp / "out/summary").exists() and (tmp / "out/summary_of_2_conditions").is_dir()
    assert list(conventions.Plan(tmp / "out").conditions) == ["no_text", "given", "more"]
    assert refuses(score_conditions.prepare, plan_arguments(tmp))  # fewer than before


@with_tiny_set
def test_prepare_refusals(tmp):
    write_condition(tmp / "other_weights", weights="v")
    write_condition(tmp / "other_hints", {"two": [hint(instance_index=0)]})
    two = plan_arguments(tmp).condition
    for name, changes in {
        "weights": dict(condition=two + ["other=%s" % (tmp / "other_weights")]),
        "hints": dict(condition=two + ["other=%s" % (tmp / "other_hints")], same_hints=["given", "other"]),
        "pixels": dict(identical=["given:no_text"]), "pair": dict(pair=["given:absent"]), "itself": dict(pair=["given:given"]),
        "reference_with_hints": dict(no_text="given"), "twice": dict(condition=two + two[:1]),
    }.items():
        assert refuses(score_conditions.build_plan, plan_arguments(tmp, **changes)), name
    score_conditions.build_plan(plan_arguments(tmp, same_hints=["given"], identical=["given:given"]))


@with_tiny_set
def test_no_summary_without_the_reproduction(tmp):
    score_conditions.prepare(plan_arguments(tmp))
    assert refuses(score_conditions.summary, conventions.Plan(tmp / "out"))
    common.write_json(tmp / "out/reproduction.json", {"passed": True, "inputs": {"code": "older"}})
    assert refuses(score_conditions.summary, conventions.Plan(tmp / "out"))


@in_folder
def test_finished_results_are_kept_or_refused(tmp):
    path = tmp / "a/result.json"
    assert conventions.finished(path, {"images": 1}) is None
    conventions.save(path, {"images": 1}, value=3)
    assert conventions.finished(path, {"images": 1})["value"] == 3
    assert refuses(conventions.finished, path, {"images": 2}) and refuses(conventions.finished, path, {"images": 1, "code": 1})
    assert refuses(conventions.save, path, {"images": 1})


@in_folder
def test_an_interrupted_attempt_is_not_used(tmp):
    (tmp / "attempt-1").mkdir()
    assert driver.finished_attempt(tmp, "testr") is None and conventions.next_attempt(tmp).name == "attempt-2"
    common.write_json(tmp / "attempt-2/scores/testr/C4.json", {})
    assert driver.finished_attempt(tmp, "testr").name == "attempt-2" and conventions.next_attempt(tmp).name == "attempt-3"


@in_folder
def test_an_evaluation_of_other_images_is_refused(tmp):
    common.write_json(tmp / "experiment.json", {"manifest_sha256": "m", "cells": {"C4": {"one": "a"}}})
    common.write_json(tmp / "scores/testr/C4.json", {})
    driver.check_evaluation(tmp, "C4", "testr", {"image_sha256": {"one": "a"}}, "m")
    assert refuses(driver.check_evaluation, tmp, "C4", "testr", {"image_sha256": {"one": "b"}}, "m")
    assert refuses(driver.check_evaluation, tmp, "C4", "testr", {"image_sha256": {"one": "a"}}, "n")


def test_built_conditions():
    rows = [dict(ROWS[0], id="image%d" % n) for n in range(400)]
    found = build_conditions.given_words(rows)
    assert found == build_conditions.given_words(rows) != build_conditions.given_words(rows, "another salt")
    assert all([w["instance_index"] for w in found["complete_oracle"][row["id"]]] == [0, 2] for row in rows)
    assert not any(found["no_text"].values())
    half = sum(map(len, found["partial_oracle_half"].values()))
    assert 340 < half < 460 and all(w["instance_index"] != 1 for given in found["partial_oracle_half"].values() for w in given)
    truth = {0: "ALPHA", 2: "b-2"}
    noisy = [(truth[w["instance_index"]], w["text"]) for given in found["noisy_strings"].values() for w in given]
    changed = [(a, b) for a, b in noisy if a != b]
    assert len(noisy) == 800 and 190 < len(changed) < 290
    for a, b in changed:
        assert sum(x != y for x, y in zip(a, b)) == 1 and len(a) == len(b) and common.normalize_text(a) != common.normalize_text(b)
        assert all(x.isdigit() == y.isdigit() and x.isupper() == y.isupper() and (x != "-" or y == "-") for x, y in zip(a, b))


def test_a_word_without_letters_is_never_corrupted():
    assert build_conditions.corrupted("&!", "x") is None


def test_the_selection_is_that_of_the_runner():
    import preflight

    oracle = preflight.load_oracle()
    assert preflight.expected_text(oracle, "C4") == conditioning.CONFIG and oracle.GRID == conditioning.GRID
    items = ROWS[0]["instances"] + [hint("w%d" % n) for n in range(40)]
    assert oracle.cell_instances("C4", items, 0, "x")[0] == [items[n] for n in conditioning.selected(items)]
