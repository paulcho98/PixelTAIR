"""What one spotter found for every ground-truth word, under the official matching (CPU, the spotter's python).

    TESTR_PYTHON official_outcomes.py --spotter testr --evaluation RUN_EVAL_FOLDER --cell C4 --dataset realtext \
        --inputs '{"...": "..."}' --output NEW.json

Phase 1's ves_audit/official_matching.py is used as it is: it scores the saved spotting again with the official
code, keeps the matches, and stops unless the result is the saved score file, image by image and in total.
It names its spotter and dataset in two module constants, which are set here.
`detected`: some spotted word was matched to this ground-truth word. `exact`: and its string agrees under the
official rule (case-insensitive, one leading and/or trailing special character of the truth may be missing).
"""
import argparse
import json
from pathlib import Path

import conventions
from conventions import common

import official  # noqa: F401  scripts/eval of this tree, before Phase 1 asks for it
import score_spotting  # noqa: F401


def outcomes(evaluation, cell, spotter, dataset):
    matching = conventions.phase1_file("scripts/phase1/ves_audit/official_matching.py")
    if matching.common is not common:
        raise RuntimeError("Phase 1 uses another copy of the harness")
    matching.SPOTTER, matching.DATASET = spotter, dataset
    rows, instances, result = matching.evaluated_instances(evaluation, cell)
    words = {row["id"]: [instances[row["id"], index] for index in range(len(row["instances"]))] for row in rows}
    return words, result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spotter", choices=conventions.SPOTTERS, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--dataset", choices=common.DATASETS, required=True)
    parser.add_argument("--inputs", type=json.loads, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    words, result = outcomes(args.evaluation.resolve(), args.cell, args.spotter, args.dataset)
    conventions.save(args.output, args.inputs, words=words, per_image=result["per_image"],
                     totals=result["totals"], scores=result["scores"])
    print("%s, %s: %s" % (args.evaluation, args.spotter, result["totals"]), flush=True)


if __name__ == "__main__":
    main()
