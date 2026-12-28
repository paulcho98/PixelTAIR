"""Do the per-word outcomes and the totals of this module reproduce evaluations that exist? (CPU)

    python reproduce_existing.py --output FOLDER

Three evaluations on Real-Text: `bind_ocr_loss` at step 5,000 without text and with the ground-truth words, and
Phase 1's restoration conditioned on the native reader's words from the low-quality image. Required for each:
words read exactly, words detected, detections, precision, recall and F1 counted from the per-word table equal
the official score files of TESTR and ABCNet v2, in total and image by image. Where the harness saved a PARSeq
crop score, its number of correct words equals the one counted here, in all and by size, and so does the
accuracy in its cells.csv. The totals of TESTR must also be those written down below, so that a wrong folder is
noticed. score_conditions.py runs this first, and prints no summary without a passed record of the same code.
"""
import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import conventions
from conventions import RUNS, SPOTTERS, common

import driver

CODE = ("reproduce_existing.py", "official_outcomes.py", "word_table.py", "conditioning.py", "crop_readings.py")
TRAINED = RUNS / "trained_scores/bind_ocr_loss/step-5000/eval/realtext"
EXISTING = {  # name: (evaluation, cell, TESTR words read exactly and detections)
    "no_text": (TRAINED, "C0", (813, 1183)),
    "ground_truth_words": (TRAINED, "C4", (1343, 1856)),
    "native_reader_words_low_quality": (RUNS / "phase1/native_reader/hard_strings/native_low_quality/eval", "C4", (869, 1310)),
}
SAVED_BINS = {"below 16 px": ("<8", "8-12", "12-16"), "16 to below 24 px": ("16-24",), "24 to below 32 px": ("24-32",),
              "32 to below 48 px": ("32-48",), "48 px and above": ("48+",)}


def score_file(evaluation, spotter, cell):
    return Path(evaluation) / "scores" / spotter / (cell + ".json")


def inputs():
    files = {}
    for name, (evaluation, cell, _) in EXISTING.items():
        paths = [score_file(evaluation, spotter, cell) for spotter in SPOTTERS] + [evaluation / "experiment.json"]
        paths += [p for p in (evaluation / "crops" / (cell + ".json"), evaluation / "cells.csv") if p.exists()]
        files[name] = {str(path): common.sha256(path) for path in paths}
    return {"files": files, "code": conventions.code_digest(*CODE)}


def usable_word():
    """OCRLoss.usable without loading the recognizer: it asks it only which characters it can encode."""
    from scalesr.losses.ocr import OCRLoss, Recognizer

    return OCRLoss({}, SimpleNamespace(can_encode=lambda text: Recognizer.can_encode(None, text))).usable


def saved_crop_words(rows, saved):
    """Entries as those of crop_readings.py, with the PARSeq readings of a crop score of the harness."""
    import crop_readings
    import crops as crop_score

    selected, _ = crop_score.select_instances(rows)
    texts = {(name, item["index"]): item["reading"] for name, items in saved["per_image"].items() for item in items}
    if set(texts) != {(name, index) for name, found in selected.items() for index in found}:
        raise SystemExit("the crop score holds other words than its selection rule gives")
    return crop_readings.word_entries(rows, selected, usable_word(), {"parseq": texts, "independent": dict.fromkeys(texts)}, set())


def check_crops(name, table, evaluation, cell, saved):
    """PARSeq: correct words by size as in the saved items, and the accuracy of cells.csv."""
    items = [item for found in saved["per_image"].values() for item in found]
    read = [row for row in table if row["parseq_reading"] is not None]
    found, wanted = {}, {}
    for size, bins in SAVED_BINS.items():
        words = [row for row in read if row["size"] == size]
        found[size] = [sum(row["parseq_correct"] for row in words), len(words)]
        old = [item for item in items if item["bin"] in bins]
        wanted[size] = [sum(item["correct"] for item in old), len(old)]
    correct = sum(row["parseq_correct"] for row in read)
    with open(evaluation / "cells.csv", newline="") as handle:
        accuracy = [float(r["value"]) for r in csv.DictReader(handle) if (r["cell"], r["metric"]) == (cell, "crop_acc_all")]
    if found != wanted or len(accuracy) != 1 or abs(correct / len(read) - accuracy[0]) > 1e-12:
        raise SystemExit("%s: PARSeq counted %s, saved %s, accuracy %s against %s" % (
            name, found, wanted, correct / len(read), accuracy))
    scorable = [row for row in read if row["scorable"]]
    return {"correct": correct, "words": len(read), "accuracy": correct / len(read), "by_size": found,
            "scorable_correct": sum(row["parseq_correct"] for row in scorable), "scorable_words": len(scorable)}


def reproduce(folder):
    """The record; stops if anything differs."""
    import word_table

    found = {}
    for name, (evaluation, cell, known) in EXISTING.items():
        rows = common.read_json(evaluation / "experiment.json")["rows"]
        outcomes, official = {}, {}
        for spotter in SPOTTERS:
            path = Path(folder) / "reproduction" / spotter / (name + ".json")
            made_from = {"score_file": common.sha256(score_file(evaluation, spotter, cell)),
                         "code": conventions.code_digest("official_outcomes.py")}
            outcomes[spotter] = driver.outcomes(path, made_from, evaluation, cell, spotter, "realtext")
            official[spotter] = common.read_json(score_file(evaluation, spotter, cell))["results"]["none"]
        crops, words = evaluation / "crops" / (cell + ".json"), None
        saved = common.read_json(crops) if crops.exists() else None
        if saved is not None:
            words = saved_crop_words(rows, saved)
        nowhere = {row["id"]: [None] * len(row["instances"]) for row in rows}
        table = word_table.table_rows(name, rows, {"outcomes": outcomes, "words": words, "places": nowhere})
        result = word_table.check_totals(name, table, outcomes, official)
        totals = result["testr"]["totals"]
        if (totals["tp_e2e"], totals["det"]) != known:
            raise SystemExit("%s: TESTR %s, expected %s words read exactly and %s detections" % (name, totals, *known))
        found[name] = {"evaluation": str(evaluation), "cell": cell, "spotters": result,
                       "parseq": None if saved is None else check_crops(name, table, evaluation, cell, saved)}
    return found


def describe(found):
    lines = []
    for name, entry in found.items():
        for spotter, result in entry["spotters"].items():
            count, scores = result["totals"], result["scores"]
            lines.append("%s, %s: %d words read exactly, %d words detected, %d detections; detection P/R/F1 %s; end-to-end %s" % (
                name, conventions.SPOTTER_NAMES[spotter], count["tp_e2e"], count["tp_det"], count["det"],
                *(" / ".join("%.2f" % (100 * scores[task][key]) for key in ("precision", "recall", "f1")) for task in ("detection", "e2e"))))
        if entry["parseq"] is not None:
            lines.append("%s, PARSeq crops: %d of %d (%.2f %%); scorable words %d of %d" % (
                name, entry["parseq"]["correct"], entry["parseq"]["words"], 100 * entry["parseq"]["accuracy"],
                entry["parseq"]["scorable_correct"], entry["parseq"]["scorable_words"]))
    return "\n".join(lines)


def ensure(folder):
    """The passed record in `folder`, made now if there is none."""
    path, made_from = Path(folder) / "reproduction.json", inputs()
    if conventions.finished(path, made_from) is None:
        conventions.save(path, made_from, evaluations=reproduce(folder), passed=True)
    return conventions.finished(path, made_from)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(describe(ensure(args.output.resolve())["evaluations"]))
    print("REPRODUCTION PASSED: equal to the official score files and the saved crop scores")


if __name__ == "__main__":
    sys.exit(main())
