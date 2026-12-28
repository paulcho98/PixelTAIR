"""Finished rows of other systems beside our own rows, one set of tables per test set (CPU).

    python outside_summary.py [--test-sets realtext ...] [--rows ROW ...] [--limit 8]

Writes a new folder RESULTS/summaries/<all | smoke_N>_<time>/ with summary.md and one CSV per table and test set. Rows of
the registry that are not finished are listed, not left out silently. Our own rows: those without text from the
finished Phase-1 stages; those with ground-truth text from the saved evaluations (outside_our_words.py first). The
latter have PARSeq readings, and TrOCR readings only for bind + OCR loss on Real-Text; "-" means not scored.
"""
import sys

sys.dont_write_bytecode = True  # before anything is imported
import outside_setup as setup  # isort: skip  first: folders and paths

import argparse
import json
import time

import startup  # p1
from outside_setup import common, study
from study import layout

import numpy as np  # isort: skip
import crop_reads  # p1
import outside_our_words as ours
import outside_rows
from scripts.phase1.ves_audit import tables

NOTE = """TESTR and ABCNet v2 with their official scorers and thresholds, no lexicon. Real-Text 847 images / 1,857 words; SA-Text
1,000 images / 2,206 words per level. Word size: shorter side in the 512 px image. Fixed crops: at the ground-truth
polygons, letters and digits, case-insensitive; PARSeq is the recognizer of our OCR loss and not neutral, TrOCR is.
Rows with ground-truth text measure writing a given word legibly, not recovering an unknown one, and the FORM of
the text differs: a caption or sentence is not the same help as words with their boxes. "-": not scored.
Our rows: one training run (one seed) per configuration, averaged weights of step 5,000."""


def our_text_rows(test_set, clean):
    """{name: arrays} of our rows that were given ground-truth text. `clean`, the row of the clean images, says which
    words are eligible, which depends on the ground truth only."""
    scope, found = setup.phase1_scope(test_set), {}
    keys = [(row["id"], index) for row in scope.rows for index in range(len(row["instances"]))]
    texts = [instance["text"] for row in scope.rows for instance in row["instances"]]
    for name, (_, _, run, cell) in ours.OUR_TEXT_ROWS.items():
        row = {key: clean[key] for key in ("image", "stratum", "eligible")}
        row.update(correct={}, detections={})
        for spotter in study.SPOTTERS:
            words = ours.saved(name, test_set, spotter)
            if words is None:
                raise SystemExit("run outside_our_words.py --spotter %s --test-sets %s first" % (spotter, test_set))
            if [(word["id"], word["instance_index"]) for word in words["words"]] != keys:
                raise SystemExit("%s: other words than in the manifest" % name)
            row["detections"][spotter] = np.array([words["per_image"][one]["det"] for one in scope.ids])
            for part in ("detected", "exact"):
                row["correct"]["%s %s" % (spotter, part)] = np.array([word[part] for word in words["words"]])
        evaluation = ours.evaluation(name, test_set)
        run_id = (evaluation / "RUN_ID").read_text().strip()
        crops = common.read_artifact(evaluation / "crops" / (cell + ".json"), run_id, "crops", cell)["per_image"]
        readings = {(one, item["index"]): item["reading"] for one, items in crops.items() for item in items}
        if any(key not in readings for key, eligible in zip(keys, clean["eligible"]) if eligible):
            raise SystemExit("%s: an eligible word has no PARSeq reading" % name)
        row["correct"]["parseq"] = np.array([crop_reads.is_correct({"text": text, "parseq": readings.get(key, "")}, "parseq")
                                             for key, text in zip(keys, texts)])
        if (run, cell, test_set) == ("bind_ocr_loss", "C4", "realtext"):  # Diagnostic B read this row with both
            path = study.pinned(layout.OUTPUTS / "reads/reads.jsonl")
            lines = [json.loads(line) for line in path.read_text().splitlines()]
            read = {(line["id"], line["instance_index"]): dict(
                text=line["text"], independent=line["after_ves"]["independent"],
                independent_finished="after_ves" not in line["unfinished"])
                for line in lines if (line["run"], line["condition"]) == ("bind_ocr_loss", "bind")}
            row["correct"]["independent"] = np.array([crop_reads.is_correct(read[key], "independent") for key in keys])
        found[name] = row
    return found


def markdown(lines):
    """Counts beside their percentages, so that a table fits a page."""
    short = []
    for line in lines:
        cells = {"system": line["system"], "text given at test": line["text given at test"]}
        if "TESTR detections" in line:
            for title in ("TESTR", "ABCNet v2"):
                cells["%s F1 (read exactly / detections)" % title] = "%s (%d / %d)" % (
                    line["%s end-to-end F1 %%" % title], line["%s words read exactly" % title], line["%s detections" % title])
                cells["%s detection F1" % title] = line["%s detection F1 %%" % title]
            for reader in ("TrOCR", "PARSeq"):
                value = line["fixed crops, %s %%" % reader]
                cells["fixed crops, %s" % reader] = "-" if value is None else "%s (%d)" % (value, line["fixed crops, %s: correct" % reader])
        elif "all: words" in line:
            for key in line:
                if key.endswith(": %"):
                    size = key[:-3]
                    cells["%s (%d words)" % (size, line[size + ": words"])] = "%s (%d)" % (line[key], line[size + ": correct"])
        else:
            cells.update({key: value for key, value in line.items() if key not in cells and not key.startswith("PARSeq, ")})
        short.append(cells)
    return tables.markdown(short)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("--test-sets", nargs="+", choices=list(study.TEST_SETS), default=list(study.TEST_SETS))
    parser.add_argument("--rows", nargs="+", choices=list(setup.REGISTRY),
                        default=[name for name, entry in setup.REGISTRY.items() if entry["kind"] == "outside"])
    parser.add_argument("--limit", type=int, help="the limit of a smoke; without our rows that were given text")
    args = parser.parse_args()
    startup.no_card()
    code = setup.code()
    text, files, used, not_finished = [], [], {}, []
    for test_set in args.test_sets:
        rows = outside_rows.phase1_rows(test_set, args.limit)
        labels, measures = {}, []
        if args.limit is None:
            rows.update(our_text_rows(test_set, rows[study.CLEAN]))
            labels = {name: value[:2] for name, value in ours.OUR_TEXT_ROWS.items()}
        for name in args.rows:
            if test_set not in setup.REGISTRY[name]["images"]:
                not_finished.append("%s, %s: no images" % (study.TEST_SETS[test_set][0], study.ROWS[name]))
                continue
            _, scope = setup.choose(name, test_set, args.limit)
            record = outside_rows.complete(name, scope)
            if record is None:
                not_finished.append("%s, %s: not scored yet" % (scope.title, study.ROWS[name]))
                continue
            rows[name] = outside_rows.outside_row(name, scope)
            used["%s/%s" % (test_set, name)] = common.sha256(scope.folder / "complete.json")
            measures.append(dict(outside_rows.described(name, labels), **{
                key: round(value, 4) for key, value in record["image_quality"].items()}))
        if args.limit is None:  # our rows without text; the names are p1's
            reference = summarize_quality(test_set, rows)
            measures = reference + measures
        title = study.TEST_SETS[test_set][0]
        text.append("\n## %s\n" % title)
        for file, heading, lines in [*outside_rows.all_tables(rows, labels), (
                "image_quality", "Image quality, UniT definitions, means over the images", measures)]:
            if lines:
                files.append(("%s_%s.csv" % (test_set, file), [{"test set": title, "status": study.status(args.limit), **line}
                                                               for line in lines]))
                text.append("### %s\n\n%s" % (heading, tables.markdown(lines) if file == "image_quality" else markdown(lines)))
    scope_name = "all" if args.limit is None else "smoke_%d" % args.limit
    folder = study.new_folder(setup.RESULTS / "summaries" / ("%s_%s" % (scope_name, time.strftime("%Y%m%d_%H%M%S"))))
    for name, lines in files:
        tables.write_csv(folder / name, lines)
    head = ["# Restorations of other systems beside ours, scored by the same evaluation\n"]
    if args.limit:
        head.append("**SMOKE on the first %d images. NOT A RESULT.**\n" % args.limit)
    if not_finished:
        head.append("Not in the tables:\n\n" + "".join("- %s\n" % line for line in not_finished))
    head.append(NOTE + "\n")
    common.write_text(folder / "summary.md", "\n".join(head + text))
    common.write_json(folder / "run.json", {"command": sys.argv, "code": code, "limit": args.limit, "rows": used,
                                            "not_in_the_tables": not_finished}, indent=2)
    print("%d rows of other systems; summary: %s" % (len(used), folder / "summary.md"))


def summarize_quality(test_set, rows):
    import summarize  # p1

    titles = {study.ROWS[name]: name for name in outside_rows.PHASE1_LABELS}
    return [dict(outside_rows.described(titles[line["row"]], {}), **{key: line[key] for key in summarize.MEASURES})
            for line in summarize.quality(setup.phase1_scope(test_set), rows)]


if __name__ == "__main__":
    layout.finish("OUTSIDE_SYSTEMS_SUMMARY", main)
