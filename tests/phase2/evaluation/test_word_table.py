"""Hint status, groups, sizes, wrong hints, totals, bootstrap pairs and the two background references."""
import numpy as np

import background
import background_errors
import conventions
import effects
import word_table as wt


def box(x, y, w=60, h=30):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def refuses(call, *args, **kwargs):
    try:
        call(*args, **kwargs)
    except (SystemExit, ValueError, KeyError):
        return True
    return False


ROWS = [
    {"id": "one", "instances": [{"text": "ALPHA", "polygon": box(0, 0)}, {"text": "Beta!", "polygon": box(0, 100, h=20)},
                                {"text": "\u00d6Z", "polygon": box(0, 200)}]},
    {"id": "two", "instances": [{"text": "&", "polygon": box(0, 0, h=50)}]},
    {"id": "three", "instances": [{"text": "gamma", "polygon": box(0, 0, h=10)}, {"text": "delta", "polygon": box(0, 100)}]},
]
PLACES = {"one": [[0, "alpha"], None, [1, "OZ"]], "two": [None], "three": [[0, "gomma"], [1, "delta"]]}


def condition(readings, places=None, exact=(), detected=(), against=None):
    """`readings`: {(id, index): (parseq, trocr, trocr finished)}; the others read as nothing."""
    words, outcomes = {}, {}
    for row in ROWS:
        words[row["id"]] = []
        for index, instance in enumerate(row["instances"]):
            read = instance["text"] not in ("&", "\u00d6Z")
            a, b, end = readings.get((row["id"], index), ("", "", True))
            words[row["id"]].append({"read": read, "scorable": read, "parseq": a if read else None,
                                     "trocr": b if read else None, "trocr_finished": end if read else None})
    for spotter in conventions.SPOTTERS:
        found = {row["id"]: [{"detected": (row["id"], n) in detected or (row["id"], n) in exact, "exact": (row["id"], n) in exact,
                              "text": None} for n in range(len(row["instances"]))] for row in ROWS}
        per_image = {i: {"gt": len(f), "det": len(f) + 1, "tp_det": sum(w["detected"] for w in f), "tp_e2e": sum(w["exact"] for w in f)}
                     for i, f in found.items()}
        outcomes[spotter] = {"words": found, "per_image": per_image}
    return {"outcomes": outcomes, "words": words, "against": against,
            "places": places or {row["id"]: [None] * len(row["instances"]) for row in ROWS}}


def test_hint_status():
    assert wt.hint_status("ALPHA", None) == "none"
    assert wt.hint_status("ALPHA", "alpha!") == "right"
    assert wt.hint_status("ALPHA", "ALPHB") == "wrong"
    assert wt.hint_status("&", "&") == "right" and wt.hint_status("&", "+") == "wrong"


def test_size_strata_are_closed_on_the_left():
    names = [conventions.stratum(side) for side in (15.99, 16, 24, 32, 47.99, 48)]
    assert names == [conventions.STRATA[n] for n in (0, 1, 2, 3, 3, 4)]


def test_groups_and_the_words_that_cannot_be_given():
    words = wt.Words(ROWS, {"given": condition({}, PLACES), "plain": condition({})})
    assert [row["group"] for row in words.tables["given"]] == ["hinted", "unhinted", "not_conditionable", "unhinted", "hinted", "hinted"]
    assert words.tables["given"][2]["hint_text"] == "OZ" and words.tables["given"][2]["conditionable"] is False
    (name, shared, hints), = words.assignments()
    assert (name, shared) == ("given", ["given"])
    masks = {k: v.astype(int).tolist() for k, v in wt.group_masks([s for s, _ in hints], words.conditionable, words.image).items()}
    assert masks == {
        "hinted": [1, 0, 0, 0, 1, 1], "unhinted": [0, 1, 0, 1, 0, 0],
        "unhinted_in_partially_guided_images": [0, 1, 0, 0, 0, 0],  # "two" has no hinted word at all
        "hinted_right_string": [1, 0, 0, 0, 0, 1], "hinted_wrong_string": [0, 0, 0, 0, 1, 0],
        "not_conditionable": [0, 0, 1, 0, 0, 0]}


def test_the_same_hints_make_one_grouping():
    words = wt.Words(ROWS, {"a": condition({}, PLACES), "b": condition({}, PLACES), "plain": condition({})})
    assert [(name, shared) for name, shared, _ in words.assignments()] == [("a", ["a", "b"])]


def test_wrong_hints_and_unfinished_readings():
    readings = {("three", 0): ("GOMMA", "gamma", True), ("one", 0): ("alpha", "ALPHA", False)}
    words = wt.Words(ROWS, {"given": condition(readings, PLACES), "plain": condition({("three", 0): ("gomma", "", True)})})
    row = words.tables["given"][4]
    assert (row["parseq_correct"], row["parseq_reads_hint"], row["trocr_correct"], row["trocr_reads_hint"]) == (False, True, True, False)
    first = words.tables["given"][0]
    assert first["parseq_correct"] and not first["trocr_correct"]  # the reading never ended
    _, _, hints = words.assignments()[0]
    mask = wt.group_masks([s for s, _ in hints], words.conditionable, words.image)["hinted_wrong_string"]
    counts = {name: wt.counts(words.word_metrics(name, mask, hints)["parseq_reads_hint"]) for name in words.tables}
    assert counts == {"given": {"hits": 1, "words": 1}, "plain": {"hits": 1, "words": 1}}


def test_accuracy_counts_scorable_words_and_spotters_all():
    words = wt.Words(ROWS, {"given": condition({("one", 0): ("ALPHA", "ALPHA", True)}, exact=[("two", 0)])})
    metrics = words.word_metrics("given", np.ones(6, dtype=bool))
    assert wt.counts(metrics["parseq_correct"]) == {"hits": 1, "words": 4}
    assert wt.counts(metrics["testr_exact"]) == {"hits": 1, "words": 6}


def test_totals_must_be_the_official_ones():
    entry = condition({}, exact=[("one", 0)], detected=[("one", 1)])
    table = wt.table_rows("x", ROWS, entry)
    per_image = entry["outcomes"]["testr"]["per_image"]
    counts = {key: sum(c[key] for c in per_image.values()) for key in ("gt", "det", "tp_det", "tp_e2e")}
    p, r = (counts["tp_e2e"] / counts["det"], counts["tp_e2e"] / counts["gt"])
    q, s = (counts["tp_det"] / counts["det"], counts["tp_det"] / counts["gt"])
    scores = {"e2e": {"precision": p, "recall": r, "f1": 2 * p * r / (p + r)}, "detection": {"precision": q, "recall": s, "f1": 2 * q * s / (q + s)}}
    official = {spotter: {"per_image": per_image, "totals": counts, "scores": scores} for spotter in conventions.SPOTTERS}
    assert wt.check_totals("x", table, entry["outcomes"], official)["testr"]["totals"] == counts
    table[0]["testr_exact"] = False
    assert refuses(wt.check_totals, "x", table, entry["outcomes"], official)
    # two errors that cancel in the total are found image by image
    table[3]["testr_exact"] = table[3]["testr_detected"] = True
    table[1]["testr_detected"] = False
    assert refuses(wt.check_totals, "x", table, entry["outcomes"], official)


def test_differences_are_paired():
    weights = effects.bootstrap_weights(3, 2000)
    a, b = effects.Metric([2, 0, 1], [3, 1, 2]), effects.Metric([1, 0, 1], [3, 1, 2])
    same = wt.difference(a, a, weights)
    assert (same["difference"], same["ci_low"], same["ci_high"], same["interval_excludes_0"]) == (0, 0, 0, False)
    found = wt.difference(a, b, weights)
    draws = (weights @ [2, 0, 1] - weights @ [1, 0, 1]) / (weights @ [3, 1, 2])
    assert abs(found["difference"] - 1 / 6) < 1e-12
    assert np.allclose([found["ci_low"], found["ci_high"]], np.percentile(draws, [2.5, 97.5]))
    assert effects.REPLICATES == 10000 and effects.SEED == 20261223


def test_summary_has_first_minus_second():
    against = {"no_text": {i: errors(4) for i in ("one", "two", "three")}, "clean": {i: errors(1) for i in ("one", "two", "three")}}
    conditions = {"given": condition({("one", 1): ("beta", "beta", True)}, PLACES, against=against),
                  "plain": condition({}, against={"clean": {i: errors(4) for i in ("one", "two", "three")}})}
    result = wt.summarize(wt.Words(ROWS, conditions), [("given", "plain")], replicates=200)
    def pick(**where):
        return [r for r in result["differences"] if all(r[k] == v for k, v in where.items())]
    row, = pick(group="unhinted", size="all sizes", metric="trocr_correct")
    assert (row["first"], row["second"], row["difference"]) == (1.0, 0.0, 1.0)  # "&" is not scorable
    row, = pick(metric="psnr_out_pooled")  # the no-text condition has no invariance, so only fidelity is compared
    assert row["against"] == "clean" and abs(row["difference"] - 10 * np.log10(4)) < 1e-9
    assert {(r["condition"], r["against"]) for r in result["background"]} == {("given", "no_text"), ("given", "clean"), ("plain", "clean")}


def errors(mse):
    return {"in": {"squared_error": 0, "values": 0}, "out": {"squared_error": mse * 300, "values": 300},
            "lpips_in": None, "lpips_out": 0.1, "lpips_out_isolated": 0.05}


def test_psnr_mean_and_pooled():
    metrics = wt.background_metrics([errors(0), errors(65025)])
    assert metrics["psnr_out_image_mean"].value() == 50.0  # 100 (capped) and 0
    assert abs(metrics["psnr_out_pooled"].value() - 10 * np.log10(2)) < 1e-9
    assert np.isnan(metrics["psnr_in_image_mean"].value())


class FakePlan:
    """One image: text box of 60x30, no-text 10, clean 20, the condition 10 outside the text and 50 inside."""

    rows, no_text = [{"id": "one", "instances": [{"polygon": box(0, 0)}]}], "no_text"

    def image(self, name, image_id):
        picture = np.full((512, 512, 3), 10, dtype=np.uint8)
        if name != "no_text":
            picture[background.text_mask([box(0, 0)])] = 50
        return picture

    def clean(self, row):
        return np.full((512, 512, 3), 20, dtype=np.uint8)


def test_both_background_references():
    plan = FakePlan()
    found = background_errors.compare(plan, "given", None, "cpu")
    assert found["no_text"]["one"]["out"]["squared_error"] == 0 and found["no_text"]["one"]["in"]["squared_error"] > 0
    outside = found["clean"]["one"]["out"]
    assert outside["squared_error"] == 100 * outside["values"] and outside["values"] < 3 * 512 * 512
    assert list(background_errors.compare(plan, "no_text", None, "cpu")) == ["clean"]
