"""The second readability standard of reader version 2 (v2_reader_readable*.py), with the miniature model. No card."""

import copy
import functools
import json
import os
import subprocess
import sys
from pathlib import Path

import diagnostic_ladder as ladder
import diagnostic_run
import forward
import miniature
import numpy as np
import paths
import test_data
import test_v2_data_side as side
import v2_common as common
import v2_data
import v2_reader_readable as reader_pass
import v2_reader_readable_report as report
import v2_reader_readable_rule as rule
import v2_targets
from PIL import Image
from test_v2_data_side import refused, replaced, scratch
from test_v2_launchers import start

REVIEWED = Path("/storage/pixeltair_phase2_reader/trees/reader_v2_data_r2")
LAUNCHER = "reader_v2_reader_readable.sh"


@functools.lru_cache(maxsize=None)
def reader():
    return miniature.reader()


def quiet(text):
    pass


def small_development(count=6):
    """The first panel images, two of the panel's images without a target, and one image outside of the panel."""
    images = copy.copy(side.development())
    panel = sorted((r for r in images.rows if r["panel_position"] is not None), key=lambda r: r["panel_position"])
    phrases = [r for r in panel if r["id"] in ("sa_748095_crop_0", "sa_791937_crop_0")]
    images.rows = [*panel[:count], *phrases, next(r for r in images.rows if r["panel_position"] is None)]
    images.ids = [row["id"] for row in images.rows]
    return images


@functools.lru_cache(maxsize=None)
def stored():
    """What the miniature reader itself says about the small panel, in the form of stored_panel()."""
    exact, losses, without = {}, {}, {}
    for row in small_development().rows[:-1]:
        found = ladder.read_row(reader(), row, {"harsh": diagnostic_run.panel.low_quality_image(row)}, ("harsh",))
        if "without_target" in found:
            without[row["id"]] = found["without_target"]
            continue
        words, _, _ = ladder.collect([row], {row["id"]: found}, reader().tokenizer)
        exact.update({(w["id"], w["index"]): w["harsh_exact"] for w in words})
        losses[row["id"]] = found["harsh"]["mean"]
    return {"exact": exact, "losses": losses, "without_target": without}


def work(images, part=0, parts=1, load=None, truth=None, log=quiet):
    return reader_pass.work(images, part, parts, "cpu", load or (lambda *a: reader()), truth or stored(), small_development(), log)


def named(name, folder=None):
    return side.build((folder or scratch()) / name)


@functools.lru_cache(maxsize=None)
def labelled():
    """A training set with both kinds of labels; the reader's are made up: words 1 and 2 are readable for it."""
    images = named("training")
    assert work(images) == 0
    texts = [row["instances"][0]["text"] for row in images.rows]
    side.readings(images, "low_quality", [texts[0], *["-"] * (len(texts) - 1)], [texts[0], texts[1], *["x"] * (len(texts) - 2)])
    rows = images.product(rule.PRODUCT)[1]
    for n, name in enumerate(images.ids):
        for word in rows[name]["words"]:
            word.update(image_exact=n in (1, 2, 3), hidden_exact=n == 3, readable=n in (1, 2))
    path = images.folder / f"{rule.PRODUCT}.jsonl"
    common.write_lines(path, [rows[name] for name in images.ids])
    record = json.loads((images.folder / f"{rule.PRODUCT}.json").read_text())
    common.write_json(images.folder / f"{rule.PRODUCT}.json", {**record, "sha256": common.file_sha256(path)})
    return images


def presentations(images, shown=4):
    source = test_data.reader_data()
    return rule.first_run_presentations(images, source, source.split, shown)


# ---------------------------------------------------------------- the rule


def test_exactness_arithmetic():
    ids, predicted, losses = [5, 6, 7, 8, 9], [5, 6, 0, 8, 9], [0.1, 0.3, 2.0, 0.5, 0.7]
    found = rule.word_scores([[0, 1], [2, 3], [4]], ids, predicted, losses)
    assert [exact for exact, _ in found] == [True, False, True]
    assert np.allclose([loss for _, loss in found], [0.2, 1.25, 0.7])
    for image, hidden, wanted in ((True, False, True), (True, True, False), (False, False, False), (False, True, False)):
        assert rule.readable({"image_exact": image, "hidden_exact": hidden}) is wanted


def test_labels_are_those_of_the_ladder_word_by_word():
    images = small_development()
    for row in images.rows[:3]:
        found, means = reader_pass.label(reader(), images, row, ("image", "hidden", "blank"))
        shown = reader_pass.pictures(images, row, ("image", "hidden", "blank"))
        assert np.array_equal(np.asarray(shown["image"]), np.asarray(diagnostic_run.panel.low_quality_image(row)))
        assert np.array_equal(np.asarray(shown["blank"]), np.asarray(Image.new("RGB", (512, 512), (128,) * 3)))
        records = {row["id"]: ladder.read_row(reader(), row, shown, ("image", "hidden", "blank"))}
        places = ladder.word_tokens(reader().tokenizer, ladder.target_of(row).answer)
        for entry, place in zip(ladder.target_of(row).records, places, strict=True):
            word = found["words"][entry["index"]]
            assert word["tokens"] == len(place)
            for name in ("image", "hidden", "blank"):
                part = records[row["id"]][name]
                assert word[f"{name}_exact"] == all(part["predicted"][n] == part["token_ids"][n] for n in place)
                assert abs(word[f"{name}_nll"] - sum(part["loss"][n] for n in place) / len(place)) < 1e-5
        assert means["image"] == records[row["id"]]["image"]["mean"] != means["hidden"]
    phrase = next(row for row in images.rows if row["id"] == "sa_748095_crop_0")
    found, means = reader_pass.label(reader(), images, phrase, ("image", "hidden"))
    assert means is None and len(found["words"]) == len(phrase["instances"]) and not any(w["readable"] for w in found["words"])


def test_words_come_back_in_the_order_of_the_manifest():
    """The answer's order is another one; perfect and useless predictions are put on known words."""
    texts, boxes = ["Right", "left", "below"], [(300, 10, 400, 50), (10, 12, 100, 52), (10, 100, 100, 140)]
    row = {"id": "x", "instances": [{"text": t, "polygon": test_data.polygon(*b).tolist()} for t, b in zip(texts, boxes)]}
    known = {"image": {"Right", "below"}, "hidden": {"below"}}

    def losses(model, picture, answer):
        ids, kinds = forward.answer_tokens(reader().tokenizer, answer)
        places = ladder.word_tokens(reader().tokenizer, answer)
        order = ["left", "Right", "below"]
        name = "hidden" if (np.asarray(picture) == rule.FILL).any() else "image"
        right = {n for text, place in zip(order, places, strict=True) if text in known[name] for n in place}
        return {"mean": 1.0, "token_ids": ids, "kinds": kinds, "loss": [1.0] * len(ids), "predicted": [t if n in right else -1 for n, t in enumerate(ids)]}

    with replaced(ladder, losses=losses), replaced(common, input_image=lambda *a: np.zeros((512, 512, 3), np.uint8)):
        found, _ = reader_pass.label(reader(), None, row, ("image", "hidden"))
    assert [(w["image_exact"], w["hidden_exact"], w["readable"]) for w in found["words"]] == [(True, False, True), (False, False, False), (True, True, False)]


# ---------------------------------------------------------------- the text-hidden input


def test_fill():
    array = np.random.default_rng(0).integers(0, 100, (512, 512, 3), dtype=np.uint8)
    before, box = array.copy(), test_data.polygon(100, 200, 180, 220)
    hidden = rule.text_hidden(array, [box, test_data.polygon(300, 300, 340, 340)])
    assert np.array_equal(array, before) and np.array_equal(hidden, rule.text_hidden(array, [box, test_data.polygon(300, 300, 340, 340)]))
    painted = (hidden == rule.FILL).all(2)
    assert painted[200:221, 100:181].all() and painted[210, 92] and not painted[210, 91] and painted[228, 140] and not painted[229, 140]
    assert not painted[192, 92] and painted[320, 320]  # the brush is round; both words at once
    assert np.array_equal(hidden[~painted], array[~painted])
    for wrong in (array[:128, :128], array.astype(np.float32)):
        refused(ValueError, rule.text_hidden, wrong, [])


def test_fill_of_difficult_outlines():
    upper = [[100 + 20 * n, 100] for n in range(8)]
    lower = [[240 - 20 * n, 140] for n in range(8)]
    straight = rule.text_mask([upper + lower], 0)
    assert straight[120, 110:230].all()
    twisted = rule.text_mask([upper + lower[::-1]], 0)  # the lower edge the wrong way round: the outline crosses itself
    assert twisted[105, 125:215].all() and twisted[135, 125:215].all()  # its two halves
    assert not twisted[120, 110:140].any() and not twisted[120, 200:230].any()  # not the scene beside the crossing
    crop = next(row for row in side.development().rows if row["id"] == "sa_1068054_crop_0")  # a real crossed outline
    assert not rule.text_mask([word["polygon"] for word in crop["instances"]])[51, 466]
    assert rule.text_mask([[[-40, 10], [-3, 10], [-3, 30], [-40, 30]]])[20, :6].all()  # outside, its margin inside
    assert not rule.text_mask([]).any()


def test_every_annotated_word_is_painted_over():
    for row in side.development().rows[:100]:
        mask = rule.text_mask([word["polygon"] for word in row["instances"]])
        for word in row["instances"]:
            for x, y in np.asarray(word["polygon"]):
                if 0 <= x < 511.5 and 0 <= y < 511.5:
                    assert mask[int(round(y)), int(round(x))]


# ---------------------------------------------------------------- the pass


def test_real_stored_results_of_the_panel():
    truth = reader_pass.stored_panel()
    assert (len(truth["exact"]), sum(truth["exact"].values()), len(truth["losses"]), len(truth["without_target"])) == (229, 56, 59, 5)


def test_panel_check_refuses_another_reader():
    images, lines = small_development(), []
    assert reader_pass.panel_check(reader(), images, stored(), lines.append) and "PASSED" in lines[0]
    for change in ("exact", "losses", "without_target", "missing"):
        truth = copy.deepcopy(stored())
        if change == "exact":
            key = next(iter(truth["exact"]))
            truth["exact"][key] = not truth["exact"][key]
        elif change == "losses":
            truth["losses"][next(iter(truth["losses"]))] += 2e-4
        elif change == "without_target":
            truth["without_target"].popitem()
        else:
            truth["exact"].popitem()
        assert not reader_pass.panel_check(reader(), images, truth, quiet), change
        folder = named("training")
        assert work(folder, truth=truth) == 3 and not (folder.folder / f"{rule.PRODUCT}.json").exists()
        assert not any(path.stat().st_size for path in (folder.folder / "work").glob(f"{rule.PRODUCT}.part-*"))


def test_resume_and_parts_give_the_same_file():
    whole, halves, cut = (named("training") for _ in range(3))
    assert work(whole) == 0
    assert work(halves, 0, 2) == 0 and not (halves.folder / f"{rule.PRODUCT}.json").exists() and work(halves, 1, 2) == 0
    calls, original = [], reader_pass.label

    def stopped(model, images, row, names):
        if names != ("image",):
            calls.append(row["id"])
            if len(calls) == 4:
                raise KeyboardInterrupt
        return original(model, images, row, names)

    with replaced(reader_pass, label=stopped):
        refused(KeyboardInterrupt, work, cut)
    path = next((cut.folder / "work").glob(f"{rule.PRODUCT}.part-*"))
    path.write_bytes(path.read_bytes()[:-10])  # killed in the middle of a line
    with replaced(reader_pass, label=lambda *a: (a[3] != ("image",) and calls.append(a[2]["id"])) or original(*a)):
        assert work(cut) == 0
    assert calls[4:] == cut.ids[2:]
    products = [(images.folder / f"{rule.PRODUCT}.jsonl").read_bytes() for images in (whole, halves, cut)]
    assert products[0] == products[1] == products[2]
    record = whole.product(rule.PRODUCT)[0]
    assert record["identity"]["hidden"] == {"frame": 512, "fill": 128, "dilation": 8} and record["identity"]["inputs"] == ["image", "hidden"]
    assert record["by_size"]["all"]["words"] == len(whole.ids)
    assert work(whole, load=lambda *a: 1 / 0) == 0  # finished: the model is not loaded again


def test_the_two_training_sets_share_equal_inputs():
    folder = scratch()
    first, second = named("training", folder), named("training_mixed_severity", folder)
    assert work(first) == 0
    second.rows[0]["lq_sha256"], second.rows[1]["instances"][0]["text"] = "0" * 64, "other"
    journal = common.Journal(second.folder, rule.PRODUCT, reader_pass.identity(second, stored()), second.ids)
    reader_pass.copy_shared(second, journal, quiet)
    assert journal.todo == [0, 1]
    rows = journal.done()
    for name, row in first.product(rule.PRODUCT)[1].items():
        assert name in second.ids[:2] or rows[name] == {**row, "copied_from": "training"}
    third = named("training_mixed_severity")
    journal = common.Journal(third.folder, rule.PRODUCT, reader_pass.identity(third, stored()), third.ids)
    reader_pass.copy_shared(third, journal, quiet)
    assert len(journal.todo) == len(third.ids)  # no other set there


# ---------------------------------------------------------------- union, targets, dataset


def test_union():
    images = labelled()
    first, second, both = rule.recognizer_labels(images)[1], rule.teacher_labels(images)[1], rule.union(images, "low_quality")
    assert [first[name][0] for name in images.ids[:4]] == [True, True, False, False]
    assert [second[name][0] for name in images.ids[:4]] == [False, True, True, False]
    assert [both[1][name][0] for name in images.ids[:4]] == [True, True, True, False] and set(both[1]) == set(images.ids)
    refused(ValueError, rule.union, images, "preview")
    shown, rows = presentations(images)
    seen = {name for name, row in rows.items() if row["seen_by_the_teacher"]}
    used, unseen = rule.union(images, "low_quality", True)
    for name in images.ids:
        assert unseen[name][0] == (first[name][0] or second[name][0] and name not in seen)
    assert used["only_unseen_by_the_teacher"] and used[f"{rule.PRESENTATIONS}_sha256"] == shown["sha256"]


def test_dataset_with_the_union():
    images = labelled()
    old = v2_data.StoredData("low_quality", "abstain_unreadable", 123, images.folder)
    new = v2_data.StoredData("low_quality", "abstain_unreadable", 123, images.folder, standard=rule.UNION)
    assert "readability" not in old.split and {**new.split, "readability": None} == {**old.split, "readability": None}
    assert new.split["readability"]["standard"] == rule.UNION
    for k in range(len(images.ids)):
        a, b = old.presentation(k), new.presentation(k)
        assert np.array_equal(np.asarray(a["image"]), np.asarray(b["image"])) and a["id"] == b["id"]
        assert (a["answer"] != b["answer"]) == (a["id"] == images.ids[2])
    refused(ValueError, v2_data.StoredData, "low_quality", "all_words", 123, images.folder, rule.UNION)
    refused(ValueError, v2_data.StoredData, "low_quality", "abstain_unreadable", 123, images.folder, "other")
    refused(ValueError, v2_data.StoredData, "low_quality", "abstain_unreadable", 123, images.folder, only_unseen=True)


SHOW = """
import hashlib, json, sys
sys.path.insert(0, sys.argv[1] + "/scripts/phase2/reader")
import v2_data
result = []
for rule in ("all_words", "abstain_unreadable", "drop_unreadable"):
    data = v2_data.StoredData("low_quality", rule, 123, sys.argv[2])
    result.append(json.dumps(data.split))
    for k in range(2 * len(data.kept)):
        item = data.presentation(k)
        result.append(json.dumps([item["id"], item["k"], item["seed"], item["answer"], item["records"], hashlib.sha256(item["image"].tobytes()).hexdigest()]))
for rule in ("all_words", "abstain_unreadable"):
    panel = v2_data.DevelopmentPanel("low_quality", rule)
    result.append(json.dumps([panel.targets, sorted(panel.readable.items()), [hashlib.sha256(i.tobytes()).hexdigest() for i in panel.images]]))
print(v2_data.__file__.startswith(sys.argv[1]), len(result), hashlib.sha256("\\n".join(result).encode()).hexdigest())
"""


def test_default_outputs_are_those_of_the_reviewed_tree():
    found = [subprocess.run([sys.executable, "-B", "-c", SHOW, str(tree), str(labelled().folder)], check=True, capture_output=True, text=True, cwd=scratch(),
                            env={**os.environ, "PYTHONPATH": ""}).stdout.split() for tree in (REVIEWED, paths.TREE)]  # fmt: skip
    assert found[0] == found[1] and found[0][0] == "True" and int(found[0][1]) > 20, found
    assert (REVIEWED / "scripts/phase2/reader/v2_targets.py").read_bytes() == (paths.HERE / "v2_targets.py").read_bytes()


# ---------------------------------------------------------------- leak check


def test_presentation_numbers_are_those_of_the_stream():
    images, source = named("training"), test_data.reader_data()
    shown, rows = presentations(images)
    first = [source.presentation(k)["id"] for k in range(len(source.kept))]
    assert all(first[row["k"]] == name and row["seen_by_the_teacher"] == (row["k"] < 4) for name, row in rows.items())
    assert shown["seen_by_the_teacher"] == len(set(first[:4]) & set(images.ids))
    refused(ValueError, rule.first_run_presentations, named("training"), source, {**source.split, "kept": 1}, 4)
    refused(ValueError, rule.first_run_presentations, named("training"), source, source.split, 100)


def test_leak_arithmetic():
    share, variance = rate = rule.rate([(1, 2), (0, 2), (2, 2), (1, 2)])
    assert share == 0.5 and abs(variance - (0 + 1 + 1 + 0) / 64 * 4 / 3) < 1e-12, rate
    single = rule.rate([(1, 1), (0, 1)] * 500)  # words on their own: the binomial variance
    assert abs(single[1] - 0.25 / 999) < 1e-9
    line = rule.compare([(1, 1)] * 60 + [(0, 1)] * 40, [(1, 1)] * 30 + [(0, 1)] * 70 + [(0, 0)] * 5)
    assert abs(line["difference"] - 0.3) < 1e-12 and 0.16 < line["low"] < 0.18 and line["unseen"]["crops"] == 100
    assert rule.compare([(1, 1)], [(0, 1), (1, 1)])["difference"] is None


class Many:
    """300 crops with one word each, for the leak check."""

    def __init__(self):
        box = test_data.polygon(10, 10, 90, 30).tolist()
        self.folder, self.ids = scratch(), [f"c{n}" for n in range(300)]
        self.rows = [{"id": name, "severity": "harsh" if n % 2 else "mild", "instances": [{"text": "a", "polygon": box}]} for n, name in enumerate(self.ids)]
        self.seen = {name: {"seen_by_the_teacher": n % 3 == 0} for n, name in enumerate(self.ids)}
        self.shown = {"images": 300, "seen_by_the_teacher": 100, "identity": {"shown_by_the_checkpoint": 48000}}

    def product(self, name):
        return {"sha256": "x"}, self.teacher


def test_leak_check_says_it_loudly():
    images = Many()
    for leaks in (True, False):
        good = {name: (n % 3 == 0 and n % 10 < 8) if leaks else n % 5 == 0 for n, name in enumerate(images.ids)}
        images.teacher = {name: {"words": [{"readable": x, "image_exact": x, "hidden_exact": False}]} for name, x in good.items()}
        text = report.leak_report(images, (images.shown, images.seen))
        result = json.loads((images.folder / f"{rule.PRODUCT}_leak_check.json").read_text())
        assert result["contaminated"] is leaks and ("WARNING: SEEN CROPS" in text) is leaks and set(result["tables"]) == {"all", "harsh", "mild"}


# ---------------------------------------------------------------- reports


def test_development_report():
    def word(image, hidden, blank):
        return {"tokens": 1, "image_exact": image, "image_nll": 0.1, "hidden_exact": hidden, "hidden_nll": 1.0, "blank_exact": blank, "blank_nll": 2.0,
                "readable": image and not hidden}  # fmt: skip

    kinds = [(1, 0, 0, 1), (1, 0, 0, 0), (1, 1, 0, 0), (1, 1, 1, 0), (0, 1, 0, 0), (0, 0, 0, 1)]  # image, hidden, blank, recognizers
    words = [{"id": "x", "index": n, "text": "a", "size": common.sizes()[n % 5], "panel": True, "parseq": "", "trocr": "", "recognizers": bool(r), **word(bool(i), bool(h), bool(b))}
             for n, (i, h, b, r) in enumerate(kinds)]  # fmt: skip
    table = report.table(words)
    assert table["all"] == {"words": 6, "recognizers": 2, "reader": 2, "both": 1, "either": 3, "added": 1, "image_exact": 4, "scene_guess": 2, "not_blank": 3,
                            "only_blank_fails": 1, "control": 1}  # fmt: skip
    assert all(table["all"][key] == sum(table[size][key] for size in common.sizes()) for key in table["all"])


def test_development_report_from_a_real_pass():
    images = small_development()
    images.folder = scratch()
    assert work(images) == 0
    readings = common.ImageSet(common.FOLDER / "development").product("readings_low_quality")[1]
    rows = [readings[name] for name in images.ids]
    side.fake_product(images, "readings_low_quality", rows)
    text = report.development_report(images)
    record = json.loads((images.folder / f"{rule.PRODUCT}.json").read_text())
    assert record["identity"]["inputs"] == ["image", "hidden", "blank"] and record["images_without_target"] == 2
    assert "2 images have none" in text and "| all | " in text


def test_target_report():
    images = labelled()
    presentations(images)
    text = report.target_report(images, reader().tokenizer)
    result = json.loads((images.folder / f"targets_low_quality_{rule.UNION}.json").read_text())["standards"]
    good = [result[name]["words_and_readable_words_by_size"]["all"][1] for name in (rule.RECOGNIZERS, rule.UNION)]
    entries = [result[name]["rules"]["abstain_unreadable"] for name in (rule.RECOGNIZERS, rule.UNION)]
    n = len(images.ids)
    assert good == [2, 3] and [(e["entries"], e["entries_with_empty_text"]) for e in entries] == [(n, n - 2), (n, n - 3)] and len(result) == 3, text


# ---------------------------------------------------------------- launcher, places


def test_launcher():
    cases = [((card, "development"), {}, "one of 4 to 7") for card in ("0", "1", "2", "3", "8", "4,5")]
    cases += [(("5", "development"), {"guard": None}, "run_guarded.sh 5"), (("5", "development"), {"guard": "6"}, "run_guarded.sh 5"),
              (("5", "development"), {"used": "500"}, "in use"), (("5", "development"), {"running": "4711"}, "has a process"),
              (("5", "development"), {"tree": ""}, "TREE must be"), (("5", "development"), {"damage": True}, "was changed"),
              (("5", "development"), {"free": "4"}, "GB free"), (("5", "development"), {}, "has no v2_reader_readable.py"),
              (("5", "../runs"), {}, "not the name of a set"), (("5",), {}, "usage"), (("5", "training", "1"), {}, "usage")]  # fmt: skip
    for arguments, options, message in cases:
        code, text, _ = start(LAUNCHER, *arguments, **options)
        assert code == 1 and message in text and "PROGRAM" not in text, (arguments, options, text)


def test_launcher_programs():
    """With a stand-in for python and a set that does not exist, so that no report follows."""
    import test_v2_launchers as launchers

    original = subprocess.run

    def with_program(command, **options):
        done = original(command, **options)
        if "sha256sum" in str(command):
            place = Path(options["cwd"]) / "scripts/phase2/reader"
            place.mkdir(parents=True)
            (place / "v2_reader_readable.py").write_text("x")
        return done

    with replaced(launchers.subprocess, run=with_program):
        code, text, _ = start(LAUNCHER, "6", "no_such_set", "1", "4")
        assert code == 0 and "v2_reader_readable.py --set no_such_set --device cuda:0 --part 1 --parts 4 card=6" in text and "_report.py" not in text, text
        line = next(line for line in text.splitlines() if line.startswith("PROGRAM"))
        assert all(place.startswith(str(common.SCRATCH) + "/") for place in line.split(" in=")[1].split()[1:])
        assert text.strip().endswith("READER_V2_READER_READABLE_EXIT 0")
        code, text, _ = start(LAUNCHER, "6", "no_such_set", code="3")
        assert code == 3 and text.count("PROGRAM") == 1 and text.strip().endswith("READER_V2_READER_READABLE_EXIT 3")


def test_nothing_is_written_elsewhere():
    images = Many()
    images.folder, images.manifest_sha256 = Path("/work/not_there"), "x"
    refused(ValueError, report.write, images, "x", {}, [])
    refused(ValueError, common.Journal, images.folder, rule.PRODUCT, {}, images.ids)
    assert not images.folder.exists()
