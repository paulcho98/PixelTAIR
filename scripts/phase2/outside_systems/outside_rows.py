"""Finished rows, ours and those of other systems, as the arrays of p1's readout.py, and the tables made of them (CPU).

A row is loaded by p1's summarize.load_row, which checks every stage and that all of them were made from the same images.
Definitions, all of p1 or of the presentation tables:
  end-to-end F1            official scorer, official threshold, no lexicon
  words read exactly       ground-truth words whose matched detection has exactly their text
  word size                shorter side of the minimum-area rectangle in the 512x512 image, readout.STRATA
  fixed crops              crop at the ground-truth polygon; letters and digits, case-insensitive; eligible words
  recovered words          eligible words that both recognizers read on the clean crop and neither on the low-quality one
"""
if __name__ == "__main__":
    raise SystemExit("not a program: imported by the programs of this folder")

import outside_setup as setup  # isort: skip  first: folders and paths

import csv
import json
import math

from outside_setup import common, study

import crop_reads  # p1
import image_quality as phase1_quality  # p1
import outside_images
import readout  # p1
import summarize  # p1
from scripts.phase1.ves_audit import tables

READERS = {"independent": "TrOCR (never used in training)", "parseq": "PARSeq (the OCR loss trains against it)"}
NO_TEXT = "no text given"
TAGS = "automatic tags from the low-quality input, no supplied transcription"  # osediff_2x2: prompt policy lq_tags
PHASE1_LABELS = {  # row of p1: (system, text given at test), named as in the presentation tables
    study.LOW_QUALITY: ("low-quality input itself", "-"),
    study.CLEAN: ("clean image", "-"),
    "scalesr_released": ("released ScaleSR (zero-shot)", NO_TEXT),
    "scalesr_no_text": ("no text", NO_TEXT),
    "scalesr_no_text_ocr_loss": ("no text + OCR loss", NO_TEXT),
    "osediff_released": ("OSEDiff released (zero-shot)", TAGS),
    "osediff_baseline": ("OSEDiff trained", TAGS),
    "osediff_ocr_loss": ("OSEDiff trained + OCR loss", TAGS),
}


def label(name):
    if name in setup.REGISTRY:
        entry = setup.REGISTRY[name]
        return entry["title"], "%s: %s" % (entry["text_given"], entry["text_form"])
    return PHASE1_LABELS[name]


# ---------------------------------------------------------------- loading


def phase1_rows(test_set, limit=None, names=tuple(PHASE1_LABELS)):
    """{row of p1: arrays}; on a smoke only what p1 made for the same first images."""
    scope, found = setup.phase1_scope(test_set, limit), {}
    for name in names:
        missing = []
        row = summarize.load_row(scope, name, missing)
        if row is not None and not missing:
            found[name] = row
        elif limit is None:
            raise SystemExit("the saved Phase-1 row %s on %s is not complete: %s" % (name, scope.title, missing))
    return found


def outside_row(name, scope):
    missing = []
    row = summarize.load_row(scope, name, missing)
    if row is None or missing:
        raise SystemExit("not finished: %s" % "; ".join(line for _, line in missing))
    return row


def quality(name, scope):
    """{measure: mean over the images} of a finished row of the registry."""
    digest = study.digest_of_images(study.images(scope, name))
    folder, _ = summarize.stage("image_quality", scope, name, phase1_quality.FILES, digest,
                                model_files_sha256=phase1_quality.MODEL_FILES)
    record = common.read_json(folder / "scores.json")
    reference = common.read_json(study.pinned(study.RUNS / "iqa_unit/released_weights" / scope.test_set / "no_text.json"))
    for key in ("script_sha256", "versions", "card"):  # as summarize.quality requires of all rows of a table
        if record[key] != reference[key]:
            raise SystemExit("image quality of %s was scored with another %s than our rows" % (name, key))
    with open(str(folder / "scores.csv"), newline="", encoding="utf-8") as handle:
        values = {line["id"]: line for line in csv.DictReader(handle)}
    return {measure: math.fsum(float(values[one][measure]) for one in scope.ids) / len(scope.ids)
            for measure in summarize.MEASURES}


# ---------------------------------------------------------------- tables: {name: arrays} -> lines


def described(name, labels):
    system, text = labels.get(name) or label(name)
    return {"system": system, "text given at test": text}


def headline(rows, labels={}):
    """One line per row: both spotters, both recognizers. None where a row has not been scored."""
    found = []
    for name, row in rows.items():
        if not row["detections"]:
            continue  # the clean images were never given to the spotters
        line, words = described(name, labels), len(row["image"])
        line["ground-truth words"] = words
        for spotter, title in readout.SPOTTER_NAMES.items():
            detections = int(row["detections"][spotter].sum())
            exact, matched = (int(row["correct"]["%s %s" % (spotter, part)].sum()) for part in ("exact", "detected"))
            line.update({
                "%s end-to-end F1 %%" % title: readout.percent(2 * exact, detections + words),
                "%s words read exactly" % title: exact, "%s detections" % title: detections,
                "%s end-to-end precision %%" % title: readout.percent(exact, detections),
                "%s end-to-end recall %%" % title: readout.percent(exact, words),
                "%s detection F1 %%" % title: readout.percent(2 * matched, detections + words)})
        line["eligible crops"] = int(row["eligible"].sum())
        for reader in READERS:
            hits = row["correct"].get(reader)
            short = "TrOCR" if reader == "independent" else "PARSeq"
            line["fixed crops, %s: correct" % short] = None if hits is None else int(hits[row["eligible"]].sum())
            line["fixed crops, %s %%" % short] = None if hits is None else readout.percent(
                hits[row["eligible"]].sum(), row["eligible"].sum())
        found.append(line)
    return found


def by_size(rows, notion, labels={}):
    """Per row: how many words of every size are correct under a notion of readout.py ("testr exact", "parseq", ...)."""
    found = []
    for name, row in rows.items():
        hits = row["correct"].get(notion)
        if hits is None:
            continue
        line, counted = described(name, labels), readout.counted(row, notion)
        for number, title in enumerate(readout.STRATA):
            words = counted & (row["stratum"] == number)
            line.update({title + ": words": int(words.sum()), title + ": correct": int(hits[words].sum()),
                         title + ": %": readout.percent(hits[words].sum(), words.sum())})
        line.update({"all: words": int(counted.sum()), "all: correct": int(hits[counted].sum()),
                     "all: %": readout.percent(hits[counted].sum(), counted.sum())})
        found.append(line)
    return found


def recovered(rows, labels={}):
    """Words that cannot be read in the input but on the clean image (the primary population of readout.unreadable_input):
    how many each recognizer reads after the restoration, and by size. Needs the low-quality and the clean row."""
    if study.LOW_QUALITY not in rows or study.CLEAN not in rows:
        return []
    low, clean = rows[study.LOW_QUALITY], rows[study.CLEAN]
    words = low["eligible"].copy()
    for reader in READERS:
        words &= ~low["correct"][reader] & clean["correct"][reader]
    found = []
    for name, row in rows.items():
        if name in (study.LOW_QUALITY, study.CLEAN) or not set(READERS) & set(row["correct"]):
            continue
        line = dict(described(name, labels), words=int(words.sum()))
        for reader, short in (("independent", "TrOCR"), ("parseq", "PARSeq")):
            hits = row["correct"].get(reader)
            line["read by %s" % short] = None if hits is None else int(hits[words].sum())
            for number, title in enumerate(readout.STRATA):
                size = words & (row["stratum"] == number)
                line["%s, %s" % (short, title)] = None if hits is None else "%d of %d" % (hits[size].sum(), size.sum())
        found.append(line)
    return found


def all_tables(rows, labels={}):
    """[(file name, heading, lines)] of one test set."""
    found = [("spotting_and_fixed_crops", "End to end and fixed crops", headline(rows, labels))]
    for spotter, title in readout.SPOTTER_NAMES.items():
        for part, text in (("exact", "read exactly"), ("detected", "detected")):
            found.append(("words_%s_by_size_%s" % (text.replace(" ", "_"), spotter), "Words %s by word size, %s" % (text, title),
                          by_size(rows, "%s %s" % (spotter, part), labels)))
    for reader, title in READERS.items():
        found.append(("fixed_crops_by_size_%s" % ("trocr" if reader == "independent" else "parseq"),
                      "Fixed crops by word size, reader %s" % title, by_size(rows, reader, labels)))
    found.append(("words_recovered_from_unreadable_input", "Words that are unreadable in the input: read after restoration",
                  recovered(rows, labels)))
    return found


# ---------------------------------------------------------------- the last step of a row


def stage_folders(name, scope):
    return [scope.folder / stage / name for stage in (
        "restorations", "evaluations", "words/testr", "words/abcnetv2", "crop_reads", "image_quality")]


def finish(name, entry, scope):
    """tables/ and, last, complete.json of one row on one test set."""
    code = setup.code()
    references = phase1_rows(scope.test_set, scope.limit, (study.LOW_QUALITY, study.CLEAN))
    row = outside_row(name, scope)
    measures = quality(name, scope)
    folder = setup.writable_folder(scope.folder / "tables")
    folder.mkdir(exist_ok=True)
    made = all_tables({**references, name: row})
    status = study.status(scope.limit)
    for file, _, lines in made:
        if lines:
            tables.write_csv(folder / (file + ".csv"), [{"test set": scope.title, "status": status, **line} for line in lines])
    outside_images.require_same_source(name, entry, scope)  # last, right before the row counts as finished
    source = common.read_json(scope.folder / "restorations" / name / "complete.json")["source"]
    common.write_json(scope.folder / "complete.json", dict(
        study.label(scope, name), status=status, registry_entry=entry, source=source, code=code,
        images_digest=study.digest_of_images(study.images(scope, name)),
        results=headline({name: row})[0], image_quality=measures,
        stages={str(path.relative_to(scope.folder)): common.sha256(path / "complete.json") for path in stage_folders(name, scope)},
        tables={path.name: common.sha256(path) for path in sorted(folder.glob("*.csv"))}), indent=2)
    print(json.dumps(headline({name: row})[0], indent=2, ensure_ascii=False))
    print("complete: %s" % scope.folder)


def complete(name, scope):
    """complete.json of a row, if it is finished, of the present registry entry's folder, and neither its steps nor
    the images in that folder changed."""
    path = scope.folder / "complete.json"
    if not path.is_file():
        return None
    record, entry = common.read_json(path), setup.REGISTRY[name]
    study.require(record, study.label(scope, name), "%s is of something else" % path)
    if record["source"]["image_folder"] != entry["images"][scope.test_set] or record["code"]["phase1"] != setup.PHASE1_CODE:
        raise SystemExit("%s was made from another image folder or with other Phase-1 code" % path)
    for stage, sha256 in record["stages"].items():
        if common.sha256(scope.folder / stage / "complete.json") != sha256:
            raise SystemExit("%s changed after the row was finished" % (scope.folder / stage))
    outside_images.require_same_source(name, entry, scope)
    return record
