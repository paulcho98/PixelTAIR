"""Which ground-truth word each hint of a condition belongs to (CPU, the TESTR python).

    TESTR_PYTHON hint_places.py --plan OUTPUT --condition NAME --inputs '{...}' --output NEW.json

Ground-truth-derived hints carry the index of their word. For a reader's candidates the place is decided by
the OFFICIAL LOCALIZATION RULE, with the candidates in the role of the spotted words: coordinates cut to whole
pixels, regions that are no valid polygon left out; the ground-truth words in the order of the manifest each
take the first candidate, in the order given to the model, that is not taken yet and has IoU above 0.5. So a
candidate belongs to at most one word. The rule is `match_image` of Phase 1's native_reader/score_localized.py;
on Real-Text it is compared with the official scorer itself, image by image, and must give the same matches.

Writes per image, per ground-truth word: null or [number of the hint in the image's list, its string].
"""
import argparse
import json
from pathlib import Path

import conventions
from conventions import common

import official
import score_spotting  # noqa: F401


def reader_places(rows, hints, with_official):
    rule = conventions.phase1_file("scripts/phase1/native_reader/score_localized.py")
    with official.scratch_directory() as work:
        matches = rule.score(rows, hints, with_official, work)["matches"]
    places = {}
    for row in rows:
        given = hints[row["id"]]
        # match_image numbers the valid regions only.
        valid = [n for n, hint in enumerate(given) if rule.valid([(int(x), int(y)) for x, y in hint["polygon"]])]
        found = [None] * len(row["instances"])
        for truth, index, _ in matches[row["id"]]:
            found[truth] = [valid[index], given[valid[index]]["text"]]
        places[row["id"]] = found
    return places


def indexed_places(rows, hints):
    places = {}
    for row in rows:
        found = [None] * len(row["instances"])
        for number, hint in enumerate(hints[row["id"]]):
            found[hint["instance_index"]] = [number, hint["text"]]
        places[row["id"]] = found
    return places


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--inputs", type=json.loads, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = conventions.Plan(args.plan)
    hints, kind = plan.hints(args.condition), plan.conditions[args.condition]["hint_kind"]
    with_official = plan.dataset == "realtext"  # the Phase-1 function knows the archive of this set only
    if kind == "reader":
        places, rule = reader_places(plan.rows, hints, with_official), "official localization"
        rule += ", compared with the official scorer" if with_official else ", manifest rule only"
    else:
        places, rule = indexed_places(plan.rows, hints), "the index of the word"
    given = sum(map(len, hints.values()))
    placed = sum(place is not None for found in places.values() for place in found)
    conventions.save(args.output, args.inputs, places=places, rule=rule, hints=given, placed=placed)
    print("%s: %d hints, %d at the place of a ground-truth word (%s)" % (args.condition, given, placed, rule))


if __name__ == "__main__":
    main()
