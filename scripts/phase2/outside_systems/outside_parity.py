"""Does this path give the saved Phase-1 numbers for images that Phase 1 has scored? (CPU)

    python outside_parity.py --row parity_low_quality_input --test-set realtext [--limit 8]

Compares a finished parity row with the saved row that was made from the same images. Exit code 0: everything equal.
Exit code 3: something differs (listed). Compared exactly:
    the images; for both spotters all counts image by image and the scores, without and with lexicon; per ground-truth
    word detected / read exactly / the text; per ground-truth word the readings of PARSeq and TrOCR.
Image quality: saved for the released ScaleSR only; equal if every mean agrees to 4 decimals, as the tables print it.
Said, not judged: predictions of the spotters that differ although all of the above is equal.
With --limit N the saved scores are cut to the first N images. The crop readings are then compared with the saved smoke
of p1 on the same N images (it made one of 8), because the reading batches depend on the number of images.
"""
import sys

sys.dont_write_bytecode = True  # before anything is imported
import outside_setup as setup  # isort: skip  first: folders and paths

import argparse
import csv
import json

import startup  # p1
from outside_setup import common, study
from study import layout

PAIRS = {"parity_low_quality_input": study.LOW_QUALITY, "parity_released_scalesr_no_text": "scalesr_released"}


def compare(what, found, expected, differences):
    """Two dicts, key by key."""
    different = sorted(key for key in set(found) | set(expected) if found.get(key, "missing") != expected.get(key, "missing"))
    print("%-58s %6d compared, %d different" % (what, len(expected), len(different)))
    if not expected:
        differences.append("%s: nothing to compare with" % what)
    if different:
        differences.append("%s: %d differ, e.g. %s: found %r, saved %r" % (
            what, len(different), different[0], found.get(different[0]), expected.get(different[0])))


def predictions(evaluation, spotter, ids):
    return {one: common.read_json(evaluation / "spotting" / spotter / study.CELL / (one + ".json"))["predictions"] for one in ids}


def words_file(scope, name, spotter):
    folder = scope.folder / "words" / spotter / name
    study.finished(folder, scope, name, ["words.json"])
    return {"%s %d" % (word["id"], word["instance_index"]): [word["detected"], word["exact"], word["read"]]
            for word in common.read_json(folder / "words.json")["words"]}


def readings(scope, name):
    import crop_reads  # p1

    folder = scope.folder / "crop_reads" / name
    study.finished(folder, scope, name, crop_reads.FILES)
    return {"%s %d" % (word["id"], word["instance_index"]): word for word in map(
        json.loads, (folder / "reads.jsonl").read_text().splitlines())}


def quality_means(path, ids):
    with open(str(path), newline="", encoding="utf-8") as handle:
        lines = {line.pop("id"): line for line in csv.DictReader(handle)}
    return {measure: "%.4f" % (sum(float(lines[one][measure]) for one in ids) / len(ids)) for measure in lines[ids[0]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("--row", choices=list(PAIRS), required=True)
    parser.add_argument("--test-set", choices=list(study.TEST_SETS), required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    startup.no_card()
    setup.code()
    import outside_rows

    _, new = setup.choose(args.row, args.test_set, args.limit)
    if outside_rows.complete(args.row, new) is None:
        raise SystemExit("not finished: %s" % new.folder)
    old, before = setup.phase1_scope(args.test_set, args.limit), PAIRS[args.row]
    differences = []
    compare("images (sha256)", {one: sha256 for one, (_, sha256) in study.images(new, args.row).items()},
            {one: sha256 for one, (_, sha256) in study.images(old, before).items()}, differences)
    made, saved = study.evaluation(new, args.row), study.evaluation(old, before)
    for spotter in study.SPOTTERS:
        found = common.read_json(study.score_file(new, args.row, spotter))["results"]
        expected = common.read_json(study.score_file(old, before, spotter))["results"]
        for lexicon in expected:
            what = "%s, %s lexicon" % (spotter, "without" if lexicon == "none" else "with the full")
            compare(what + ": counts per image", found[lexicon]["per_image"],
                    {one: expected[lexicon]["per_image"][one] for one in new.ids}, differences)
            if args.limit is None:
                for part in ("totals", "scores"):
                    compare("%s: %s" % (what, part), found[lexicon][part], expected[lexicon][part], differences)
        print("%s without lexicon: %s" % (spotter, found["none"]["totals"]))
        a, b = predictions(made, spotter, new.ids), predictions(saved, spotter, new.ids)
        print("for information, %s: the raw predictions of %d of %d images differ" % (
            spotter, sum(a[one] != b[one] for one in new.ids), len(new.ids)))
        if args.limit is None or (old.folder / "words" / spotter / before).exists():
            compare("%s: words detected, read exactly, text" % spotter, words_file(new, args.row, spotter),
                    words_file(old, before, spotter), differences)
    compare("fixed crops: readings of both recognizers", readings(new, args.row), readings(old, before), differences)
    if before == "scalesr_released":
        path = study.pinned(study.RUNS / "iqa_unit/released_weights" / args.test_set / "no_text.csv")
        compare("image quality, means to 4 decimals", quality_means(new.folder / "image_quality" / args.row / "scores.csv", new.ids),
                quality_means(path, new.ids), differences)
    else:
        print("image quality: nothing saved for this row, not compared")
    print("PARITY %s: %s on %s%s" % ("FAILED" if differences else "PASSED", args.row, new.title,
                                     "" if args.limit is None else ", first %d images" % args.limit))
    for line in differences:
        print("- " + line)
    return 3 if differences else 0


if __name__ == "__main__":
    layout.finish("OUTSIDE_SYSTEMS_PARITY", main)
