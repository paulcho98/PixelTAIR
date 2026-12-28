"""Per ground-truth word, detected and read exactly, for OUR rows that were given text (CPU, about 5 s each).

    TESTR_PYTHON outside_our_words.py --spotter testr --test-sets realtext ...
    ABCNET_PYTHON outside_our_words.py --spotter abcnetv2 --test-sets realtext ...

Phase 1 made these files for the rows without text only. The spotters' saved answers are matched again by p1's
official_words.words_of, which stops unless the result equals the saved score file image by image.
Writes RESULTS/our_rows_with_text/<test set>/<spotter>/<row>.json; a file that is there and of the same scores is kept.
"""
import sys

sys.dont_write_bytecode = True  # before anything is imported
import outside_setup as setup  # isort: skip  first: folders and paths

import argparse

import startup  # p1
from outside_setup import common, study
from study import layout

FOLDER = setup.RESULTS / "our_rows_with_text"
SENTENCE, BIND = "oracle text, sentence", "oracle text, bind"
OUR_TEXT_ROWS = {  # name: (configuration, text given, run, folder name of the condition)
    "released_scalesr_sentence": ("released ScaleSR (zero-shot)", SENTENCE, None, "C1"),
    "released_scalesr_bind": ("released ScaleSR (zero-shot)", BIND, None, "C4"),
    "sentence": ("sentence", SENTENCE, "sentence", "C1"),
    "sentence_ocr_loss": ("sentence + OCR loss", SENTENCE, "sentence_ocr_loss", "C1"),
    "bind": ("bind", BIND, "bind", "C4"),
    "bind_ocr_loss": ("bind + OCR loss", BIND, "bind_ocr_loss", "C4"),
}


def evaluation(name, test_set):
    run = OUR_TEXT_ROWS[name][2]
    base = study.RUNS if run is None else study.RUNS / "trained_scores" / run / "step-5000"
    return base / "eval" / test_set


def score_file(name, test_set, spotter):
    return evaluation(name, test_set) / "scores" / spotter / (OUR_TEXT_ROWS[name][3] + ".json")


def saved(name, test_set, spotter):
    """The finished file of one row, or None."""
    path = FOLDER / test_set / spotter / (name + ".json")
    if not path.is_file():
        return None
    record = common.read_json(path)
    if record["score_file_sha256"] != common.sha256(score_file(name, test_set, spotter)):
        raise SystemExit("%s was made from other scores" % path)
    return record


def main():
    import official_words  # p1; it needs the environment of the spotter

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("--spotter", choices=study.SPOTTERS, required=True)
    parser.add_argument("--test-sets", nargs="+", choices=list(study.TEST_SETS), default=list(study.TEST_SETS))
    args = parser.parse_args()
    startup.no_card()
    setup.code()
    for test_set in args.test_sets:
        scope = setup.phase1_scope(test_set)
        for name, (system, text, _, cell) in OUR_TEXT_ROWS.items():
            if saved(name, test_set, args.spotter):
                continue
            study.CELL = cell  # official_words reads the condition from here
            source = score_file(name, test_set, args.spotter)
            sha256 = common.sha256(source)
            result = official_words.words_of(evaluation(name, test_set), args.spotter, scope, False)
            if common.sha256(source) != sha256:
                raise SystemExit("%s changed meanwhile" % source)
            path = setup.writable_folder(FOLDER / test_set / args.spotter / (name + ".json"))
            common.write_json(path, dict(result, score_file=str(source), score_file_sha256=sha256))
            print("%s, %s, %s, %s: %s, equal to the score file" % (
                scope.title, system, text, args.spotter, result["totals"]), flush=True)


if __name__ == "__main__":
    layout.finish("OUTSIDE_SYSTEMS_OUR_WORDS", main)
