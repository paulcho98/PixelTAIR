"""The same condition of several checkpoints side by side, with paired differences (CPU).

    python compare_evaluations.py --output NEW_FOLDER --evaluation partial_cond_gate=FOLDER \
        --evaluation partial_all_ocr=FOLDER --evaluation partial_random_gate=FOLDER --condition partial_oracle_half \
        --pair partial_cond_gate:partial_all_ocr --pair partial_cond_gate:partial_random_gate

--evaluation is a finished output folder of score_conditions.py; its results are checked and loaded again. The
evaluations must be of the same ground-truth manifest and have been given the same words in this condition.
The groups (unhinted words of partially guided images, ...) are therefore the same words for every checkpoint.
"""
import argparse
import sys
from pathlib import Path

import conventions
from conventions import common

import score_conditions
import summary_text
import word_table

CODE = ("compare_evaluations.py", "score_conditions.py", "word_table.py", "summary_text.py", "conditioning.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evaluation", action="append", required=True, metavar="NAME=FOLDER")
    parser.add_argument("--condition", required=True)
    parser.add_argument("--pair", action="append", default=[], metavar="FIRST:SECOND")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    folders = dict(score_conditions.named(value) for value in args.evaluation)
    pairs = [score_conditions.named(value, ":") for value in args.pair]
    if len(folders) != len(args.evaluation) or not {name for pair in pairs for name in pair} <= set(folders):
        raise SystemExit("an evaluation is given twice, or a pair names one that is not given")
    rows = given = None
    conditions, totals, inputs = {}, {}, {"condition": args.condition, "code": conventions.code_digest(*CODE)}
    for name, folder in folders.items():
        folder = Path(folder).resolve()
        if not (folder / "summary/summary.json").is_file():
            raise SystemExit("%s has no summary: it is not finished" % folder)
        plan, found, counted = score_conditions.load(folder)
        if plan.data["smoke"]:
            raise SystemExit("%s is a smoke run" % folder)
        words = plan.hints(args.condition)
        if rows is None:
            rows, given = plan.rows, words
        if plan.rows != rows or words != given:
            raise SystemExit("%s: other ground truth or other given words than in the first evaluation" % name)
        conditions[name], totals[name] = found[args.condition], counted[args.condition]
        inputs[name] = common.sha256(folder / "summary/summary.json")
    output = args.output.resolve()
    if conventions.finished(output / "summary.json", inputs) is None:
        words = word_table.Words(rows, conditions)
        result = word_table.summarize(words, pairs)
        notes = ["condition %s, %d images, %d ground-truth words" % (args.condition, len(rows), len(words.image))]
        notes += ["%s: %s" % item for item in folders.items()]
        markdown = summary_text.text("Checkpoints under " + args.condition, notes, list(conditions), totals, result, pairs)
        score_conditions.write_tables(output, words, result, {"inputs": inputs, "totals": totals}, markdown)
    print((output / "summary.md").read_text())


if __name__ == "__main__":
    sys.exit(main())
