"""The second readability standard of reader version 2: "readable for a reader that was trained on degraded images". CPU.

THE RULE. The first run's reader (step 3,000) is given the true answer of the crop (all words, teacher-forced) twice:
    image    with the stored degraded input as the reader sees it (512x512, v2_common.input_image)
    hidden   with the same 512x512 image in which every annotated word is painted over (text_hidden below)
A word is readable if each of its transcript tokens is the most likely token with `image` and not each of them with `hidden`.
The tokens of a word are those of diagnostic_ladder.word_tokens (at least one character of the word), as in words.csv there.

STANDARDS for the targets: "recognizers" (v2_common.readable; the default, nothing of it changes) and
"recognizers_or_trained_reader", the union with the rule above. only_unseen leaves the rule off (the recognizers stay)
for the crops that the first run had been shown by step 3,000, whatever the degradation it was shown.

What the two standards do not share: the recognizers write the word freely from a crop cut at its true box, compared without
case and with an edge mark forgiven; the reader sees the whole image and is told every box, the words before and the letters
before (optimistic), but each token must be exact, case and marks included (strict).
"""

import json

import paths  # first: it puts this tree on the path

import cv2
import numpy as np

import v2_common as common

RECOGNIZERS, UNION = STANDARDS = ("recognizers", "recognizers_or_trained_reader")
PRODUCT = "trained_reader_low_quality"  # in the folder of the set, beside readings_low_quality
PRESENTATIONS = "first_run_presentations"
FILL = 128  # the mid-grey of the diagnostic's blank image
# Pixels of the 512 frame = 2 pixels of the stored 128x128 input. Measured on 120 development crops (degraded twice with one
# seed, once with the words inpainted): the RMS trace of the letters is 63 grey levels inside the polygons, 21 up to 4 px
# outside, 15 up to 8 px, 13 up to 12 px, and 10 to 12, the level of the changed noise, everywhere farther out.
DILATION = 8

RUN = paths.OUTPUT / "runs/native_reader_lq_lora"
CHECKPOINT = RUN / "checkpoints/step-03000"


# ---------------------------------------------------------------- the input without letters


def text_mask(polygons, dilation=DILATION):
    """bool [512, 512]: the polygons of all words, each `dilation` px larger on every side (a round brush).

    Nothing but the polygons and their margin is painted, also where an outline crosses itself.
    """
    # With a border as wide as the margin: a word may end outside of the image and its margin still reach into it.
    mask = np.zeros((512 + 2 * dilation, 512 + 2 * dilation), np.uint8)
    for polygon in polygons:
        points = np.rint(np.asarray(polygon, dtype=np.float64).reshape(-1, 2)).astype(np.int32) + dilation
        cv2.fillPoly(mask, [points], 1)
    y, x = np.ogrid[-dilation : dilation + 1, -dilation : dilation + 1]
    mask = cv2.dilate(mask, (x * x + y * y <= dilation * dilation).astype(np.uint8))
    return mask[dilation : dilation + 512, dilation : dilation + 512].astype(bool)


def text_hidden(array, polygons):
    """A copy of the uint8 [512, 512, 3] image that the reader is given, with all words painted over in flat grey.

    The reader itself enlarges what it is given to 1024x1024 (Lanczos), this image like the other.
    """
    if array.shape != (512, 512, 3) or array.dtype != np.uint8:
        raise ValueError(f"Expected the 512x512 input, not {array.shape} {array.dtype}")
    array = array.copy()
    array[text_mask(polygons)] = FILL
    return array


# ---------------------------------------------------------------- the rule and the union


def word_scores(places, token_ids, predicted, losses):
    """[(every token of the word is the most likely one, mean loss of its tokens)]; places: token numbers per word."""
    return [(all(predicted[n] == token_ids[n] for n in place), sum(losses[n] for n in place) / len(place)) for place in places]


def readable(word):
    """THE RULE, from a word of the product."""
    return bool(word["image_exact"] and not word["hidden_exact"])


def teacher_labels(images, only_unseen=False):
    """({name of the file: hash}, {id: [bool per word]}) by the rule alone."""
    record, rows = images.product(PRODUCT)
    files, seen = {PRODUCT: record["sha256"]}, {}
    if only_unseen:
        shown, presentations = images.product(PRESENTATIONS)
        files[PRESENTATIONS] = shown["sha256"]
        seen = {name: row["seen_by_the_teacher"] for name, row in presentations.items()}
    return files, {name: [bool(word["readable"]) and not seen.get(name) for word in row["words"]] for name, row in rows.items()}


def recognizer_labels(images):
    record, rows = images.product("readings_low_quality")
    return record["sha256"], {name: [word["readable"] for word in row["words"]] for name, row in rows.items()}


def union(images, image_input, only_unseen=False):
    """(what goes into the identity of a run, {id: [bool per word]}) of the standard UNION."""
    if image_input != "low_quality":
        raise ValueError(f"The trained reader has only labelled the low-quality input, not {image_input}")
    readings_sha256, first = recognizer_labels(images)
    files, second = teacher_labels(images, only_unseen)
    labels = {name: [a or b for a, b in zip(first[name], second[name], strict=True)] for name in images.ids}
    return {"standard": UNION, "only_unseen_by_the_teacher": only_unseen, "readings_sha256": readings_sha256,
            **{f"{name}_sha256": value for name, value in files.items()}}, labels  # fmt: skip


# ---------------------------------------------------------------- what the first run had been shown


def presentation_numbers(source, ids):
    """{id: k of its presentation in epoch 0} of data.ReaderData; every id must be one of the crops trained on."""
    place = {name: n for n, name in enumerate(source.kept_ids)}
    order = np.empty(len(source.kept), dtype=np.int64)
    order[source.permutation(0)] = np.arange(len(order))
    return {name: int(order[place[name]]) for name in ids}


def first_run_presentations(images, source=None, split=None, shown=None):
    """Writes the product PRESENTATIONS of a training set once. source, split, shown: the first run's, or the tests'."""
    if (images.folder / f"{PRESENTATIONS}.json").is_file():
        return images.product(PRESENTATIONS)
    if source is None:
        import data
        import yaml

        config = yaml.safe_load((RUN / "reader_config.yaml").read_text())
        checkpoint = json.loads((CHECKPOINT / "checkpoint.json").read_text())
        source = data.ReaderData(paths.TRAIN_DATA, paths.DEGRADATION, paths.EXCLUDE_IDS, paths.EXCLUDE_SHA256, config["seed"])
        split, shown = config["data"]["split"], checkpoint["k"]
        if config["accumulation"] * checkpoint["step"] != shown:
            raise ValueError("checkpoint.json does not say how many presentations the adapter had been shown")
    if source.split != split:
        raise ValueError("This is not the stream of the first run")
    if shown > len(source.kept):
        raise ValueError("More than one epoch was shown")
    numbers = presentation_numbers(source, images.ids)
    rows = [{"id": name, "k": numbers[name], "seen_by_the_teacher": numbers[name] < shown} for name in images.ids]
    path = images.folder / f"{PRESENTATIONS}.jsonl"
    common.write_lines(path, rows)
    common.write_json(images.folder / f"{PRESENTATIONS}.json", {
        "identity": {"manifest_sha256": images.manifest_sha256, "run": str(RUN), "seed": source.seed, "shown_by_the_checkpoint": shown,
                     "kept_ids_sha256": source.split["kept_ids_sha256"]},
        "images": len(rows), "seen_by_the_teacher": sum(row["seen_by_the_teacher"] for row in rows), "sha256": common.file_sha256(path)})  # fmt: skip
    return images.product(PRESENTATIONS)


def rate(crops):
    """(share, its variance) of [(hits, words)] per crop, the words of a crop not being independent."""
    table = np.asarray([crop for crop in crops if crop[1]], dtype=np.float64).reshape(-1, 2)
    if len(table) < 2:
        return None, None
    hits, words = table.sum(0)
    share = hits / words
    return share, float(((table[:, 0] - share * table[:, 1]) ** 2).sum() / words**2 * len(table) / (len(table) - 1))


def compare(seen, unseen, z=1.96):
    """The two rates and seen minus unseen with its interval; [(hits, words)] per crop."""
    result = {name: {"crops": sum(w > 0 for _, w in part), "words": sum(w for _, w in part), "hits": sum(h for h, _ in part), "rate": rate(part)[0]}
              for name, part in (("seen", seen), ("unseen", unseen))}  # fmt: skip
    (a, va), (b, vb) = rate(seen), rate(unseen)
    if a is None or b is None:
        return {**result, "difference": None, "low": None, "high": None}
    half = z * (va + vb) ** 0.5
    return {**result, "difference": a - b, "low": a - b - half, "high": a - b + half}


KEYS = ("readable", "image_exact", "hidden_exact")


def leak_check(images, teacher, presentations):
    """Is a crop that the first run had been shown more often "readable" for it? The stream's order is random, so without
    memorisation the two groups have equal rates. teacher, presentations: {id: row} of the two products."""
    severities = sorted({row["severity"] for row in images.rows if "severity" in row})
    result = {}
    for part in ("all", *severities):
        rows = [row for row in images.rows if part in ("all", row.get("severity"))]
        result[part] = {}
        for key in KEYS:
            lines = {}
            for size in ("all", *common.sizes()):
                groups = {True: [], False: []}
                for row in rows:
                    words = [word for word, item in zip(teacher[row["id"]]["words"], row["instances"], strict=True)
                             if size == "all" or common.size_of(item) == size]  # fmt: skip
                    groups[presentations[row["id"]]["seen_by_the_teacher"]].append((sum(word[key] for word in words), len(words)))
                # Five sizes are looked at: 99 % intervals for them, 95 % for all words.
                lines[size] = compare(groups[True], groups[False], 1.96 if size == "all" else 2.576)
            result[part][key] = lines
    raised = [f"{part}, {size}" for part in result for size, line in result[part]["readable"].items() if line["low"] is not None and line["low"] > 0]
    return {"seen_crops_are_more_often_readable_in": raised, "contaminated": bool(raised), "tables": result}
