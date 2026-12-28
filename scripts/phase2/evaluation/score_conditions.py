"""Score the restorations of several conditions of one set: spotters, fixed crops, background, per-word table.

    python score_conditions.py all --output OUT --card N --set realtext \
        --condition text_only_kv=FOLDER --condition correct_image_grounded_kv=FOLDER ... \
        --existing no_text=IMAGES,RUN_EVAL_FOLDER,C0 [--existing NAME=IMAGES,RUN_EVAL_FOLDER,CELL,HINTS.jsonl] \
        --no-text no_text --pair correct_image_grounded_kv:text_only_kv ...

--condition is a CONDITION folder (condition_folder.py). --existing is a restoration that the harness has
scored before: its spotter results are used, and only crops and background are computed here. --no-text names
the condition that invariance is measured against; it must come from the same weights.

Stages, in this order (`all` runs them; each can be given alone, then only --output and --card are needed):
  prepare     CPU  checks every folder, writes OUT/plan.json with the hash of every image
  reproduce   CPU  this code reproduces three existing evaluations (reproduce_existing.py)
  hints       CPU  which ground-truth word each hint belongs to
  spotters    GPU  scripts/eval/run_eval.py --external, one folder per condition and spotter
  outcomes    CPU  detected / read exactly per ground-truth word, equal to the official score files
  crops       GPU  PARSeq and TrOCR on fixed crops
  background  GPU  PSNR and LPIPS against the no-text restoration and against the clean image
  summary     CPU  OUT/summary/: words.csv, words.json, the tables, summary.md
A result is one file written at once: after an interruption the same command goes on with what is missing. A
finished result is not computed again, and if its inputs or its code changed, the stage stops.
`prepare` may be repeated with MORE conditions and pairs, everything else unchanged: the results so far stay and
an earlier summary is renamed to summary_of_<n>_conditions.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import conventions
from conventions import HERE, SPOTTERS, common

import condition_folder
import driver
import reproduce_existing

STAGES = ("prepare", "reproduce", "hints", "spotters", "outcomes", "crops", "background", "summary")
GPU_STAGES = ("spotters", "crops", "background")
NAME = re.compile(r"[a-z][a-z0-9_]*$")


# ---------------------------------------------------------------- prepare

def named(value, separator="="):
    name, found, rest = value.partition(separator)
    if not found or not NAME.match(name) or not rest:
        raise SystemExit("expected NAME%sVALUE with a name of small letters, digits and _: %r" % (separator, value))
    return name, rest


def existing_entry(value, rows, manifest_sha256):
    parts = value.split(",")
    if len(parts) not in (3, 4):
        raise SystemExit("--existing needs IMAGES,RUN_EVAL_FOLDER,CELL[,HINTS]: %r" % value)
    images, evaluation, cell = Path(parts[0]).resolve(), Path(parts[1]).resolve(), parts[2]
    run = common.read_json(images.parent / "run.json")
    entry = {"images": str(images), "image_sha256": condition_folder.check_images(images, [row["id"] for row in rows]),
             "hints": None, "hints_sha256": None, "hint_kind": "none", "weights_sha256": run.get("weights_sha256"),
             "evaluation": str(evaluation), "cell": cell}
    hints = {row["id"]: [] for row in rows}
    if len(parts) == 4:
        hints, entry["hint_kind"], entry["hints_sha256"] = condition_folder.parse_hints(parts[3], rows)
        entry["hints"] = str(Path(parts[3]).resolve())
    condition_folder.check_records(images, hints)
    for spotter in SPOTTERS:
        driver.check_evaluation(evaluation, cell, spotter, entry, manifest_sha256)
    crops = evaluation / "crops" / (cell + ".json")
    if crops.is_file():
        entry.update(saved_crops=str(crops), saved_crops_sha256=common.sha256(crops))
    return entry


def same_images(conditions, first, second, ids):
    """Ids whose pixels differ; the files are compared first."""
    a, b = conditions[first], conditions[second]
    different = [i for i in ids if a["image_sha256"][i] != b["image_sha256"][i]]
    return [i for i in different if (common.decode_image((Path(a["images"]) / (i + ".png")).read_bytes())
                                     != common.decode_image((Path(b["images"]) / (i + ".png")).read_bytes())).any()]


def given_words(entry, rows):
    if entry["hints"] is None:
        return [[] for _ in rows]
    hints = condition_folder.parse_hints(entry["hints"], rows)[0]
    return [[(hint["text"], hint["polygon"]) for hint in hints[row["id"]]] for row in rows]


def build_plan(args):
    manifest, dataset, level = conventions.MANIFESTS[args.set]
    manifest = (args.manifest or manifest).resolve()
    data = manifest.read_bytes()
    rows, digest = common.parse_manifest(data, str(manifest)), hashlib.sha256(data).hexdigest()
    common.check_image_paths(rows, dataset, level)
    conditions = {}
    for kind, values in (("condition", args.condition), ("existing", args.existing)):
        for value in values:
            name, rest = named(value)
            if name in conditions:
                raise SystemExit("condition %s is given twice" % name)
            conditions[name] = condition_folder.validate(rest, rows) if kind == "condition" else existing_entry(rest, rows, digest)
    pairs, identical = ([list(named(value, ":")) for value in values] for values in (args.pair, args.identical))
    unknown = ({args.no_text} | {name for pair in pairs + identical for name in pair} | set(args.same_hints)) - set(conditions)
    if unknown:
        raise SystemExit("not among the conditions: %s" % ", ".join(sorted(map(str, unknown))))
    if len(set(map(tuple, pairs))) != len(pairs) or any(a == b for a, b in pairs):
        raise SystemExit("--pair is repeated or compares a condition with itself")
    if conditions[args.no_text]["hint_kind"] != "none":
        raise SystemExit("%s was given hints and cannot be the no-text reference" % args.no_text)
    if len({entry["weights_sha256"] for entry in conditions.values()} - {None}) > 1:
        raise SystemExit("the conditions come from different weights: %s" % {n: e["weights_sha256"] for n, e in conditions.items()})
    words = [given_words(conditions[name], rows) for name in args.same_hints]
    if any(found != words[0] for found in words):
        raise SystemExit("--same-hints: the hints of %s are not all the same" % ", ".join(args.same_hints))
    for first, second in identical:
        different = same_images(conditions, first, second, [row["id"] for row in rows])
        if different:
            raise SystemExit("%s must reproduce %s: %d of %d images differ (%s)" % (
                first, second, len(different), len(rows), ", ".join(different[:5])))
    return {"set": args.set, "dataset": dataset, "level": level, "manifest": str(manifest), "manifest_sha256": digest,
            "smoke": len(rows) != common.DATASETS[dataset]["images"], "title": args.title or args.set,
            "conditions": conditions, "no_text": args.no_text, "pairs": pairs, "same_hints": args.same_hints,
            "identical": identical, "clean_sha256": {row["id"]: common.sha256(row["hq"]) for row in rows}}


def extends(plan, saved):
    """What differs between two plans, apart from additions to the conditions, pairs and checks."""
    different = [key for key in set(plan) | set(saved)
                 if key not in ("conditions", "pairs", "same_hints", "identical") and plan.get(key) != saved.get(key)]
    different += ["condition " + name for name, entry in saved["conditions"].items() if plan["conditions"].get(name) != entry]
    return sorted(different + [key for key in ("pairs", "same_hints", "identical") if any(v not in plan[key] for v in saved[key])])


def prepare(args):
    if not args.set or not args.no_text or not (args.condition or args.existing):
        raise SystemExit("prepare needs --set, --no-text and the conditions")
    plan, path = build_plan(args), args.output / "plan.json"
    if path.exists():
        saved = common.read_json(path)
        if saved == plan:
            print("prepared before, nothing changed", flush=True)
            return
        different = extends(plan, saved)
        if different:
            raise SystemExit("%s was prepared for other inputs (%s): use a new output folder" % (args.output, ", ".join(different)))
        if (args.output / "summary").exists():
            kept = args.output / ("summary_of_%d_conditions" % len(saved["conditions"]))
            if kept.exists():
                raise SystemExit("%s exists already" % kept)
            (args.output / "summary").rename(kept)
            print("the earlier summary is now %s" % kept)
    common.write_json(path, plan)
    print("prepared: %d images, conditions %s" % (len(plan["clean_sha256"]), ", ".join(plan["conditions"])), flush=True)
    for name, entry in plan["conditions"].items():
        if entry["weights_sha256"] is None:
            print("WARNING: %s does not state its weights" % name, flush=True)


# ---------------------------------------------------------------- the stages after it

def outcomes(plan, name, spotter):
    """(per-word outcomes, the official result without lexicon) of a scored condition."""
    entry = plan.conditions[name]
    folder = entry["evaluation"] or driver.finished_attempt(plan.output / "spotting" / name / spotter, spotter)
    if folder is None:
        raise SystemExit("%s was not scored with %s yet: run the stage `spotters`" % (name, spotter))
    scores = driver.check_evaluation(folder, entry["cell"], spotter, entry, plan.data["manifest_sha256"])
    inputs = {"images": plan.digest(name), "manifest": plan.data["manifest_sha256"], "score_file": common.sha256(scores),
              "code": conventions.code_digest("official_outcomes.py")}
    result = driver.outcomes(plan.output / "outcomes" / spotter / (name + ".json"), inputs, folder, entry["cell"], spotter, plan.dataset)
    return result, common.read_json(scores)["results"]["none"]


def hint_places(plan, name):
    path = plan.output / "hint_places" / (name + ".json")
    inputs = {"hints": plan.conditions[name]["hints_sha256"], "manifest": plan.data["manifest_sha256"],
              "code": conventions.code_digest("hint_places.py")}
    if conventions.finished(path, inputs) is None:
        driver.call("testr", [HERE / "hint_places.py", "--plan", plan.output, "--condition", name,
                              "--inputs", json.dumps(inputs), "--output", path])
    return conventions.finished(path, inputs)


def required(path, inputs, stage):
    result = conventions.finished(path, inputs)
    if result is None:
        raise SystemExit("%s is missing: run the stage `%s`" % (path, stage))
    return result


def load(output):
    """(plan, {condition: everything word_table needs}, {condition: totals}) of an evaluation whose stages are
    finished. The per-word table is compared with the official score files."""
    import background_errors
    import crop_readings
    import word_table

    plan, conditions, totals = conventions.Plan(output), {}, {}
    for name in plan.conditions:
        found = {spotter: outcomes(plan, name, spotter) for spotter in SPOTTERS}
        crops = required(plan.output / "crops" / (name + ".json"), crop_readings.inputs(plan, name), "crops")
        errors = required(plan.output / "background" / (name + ".json"), background_errors.inputs(plan, name), "background")
        conditions[name] = {"outcomes": {s: result for s, (result, _) in found.items()}, "words": crops["words"],
                            "places": hint_places(plan, name)["places"], "against": errors["against"]}
        table = word_table.table_rows(name, plan.rows, conditions[name])
        totals[name] = word_table.check_totals(name, table, conditions[name]["outcomes"], {s: saved for s, (_, saved) in found.items()})
    return plan, conditions, totals


def write_tables(folder, words, result, content, markdown):
    """summary.json is written last: a folder that has it is complete."""
    import effects

    tables = [row for table in words.tables.values() for row in table]
    common.write_text(folder / "words.csv", effects.to_csv(tables))
    common.write_json(folder / "words.json", tables)
    for name, file in (("conditions", "conditions.csv"), ("words", "words_by_group.csv"), ("background", "background.csv"),
                       ("differences", "differences.csv")):
        common.write_text(folder / file, effects.to_csv(result[name]))
    common.write_text(folder / "summary.md", markdown)
    common.write_json(folder / "summary.json", dict(content, tables=result))


def summary(plan):
    import summary_text
    import word_table

    folder, path = plan.output / "summary", plan.output / "reproduction.json"
    if not path.is_file():
        raise SystemExit("no summary: the stage `reproduce` has not passed")
    reproduction = conventions.finished(path, reproduce_existing.inputs())
    if reproduction.get("passed") is not True:
        raise SystemExit("no summary: this code has not reproduced the existing evaluations")
    plan, conditions, totals = load(plan.output)
    parts = {"%s/%s" % (kind, name): common.sha256(plan.output / kind / (name + ".json")) for name in conditions
             for kind in ("crops", "background", "hint_places", *("outcomes/" + spotter for spotter in SPOTTERS))}
    inputs = {"plan": plan.sha256, "parts": parts,
              "code": conventions.code_digest("score_conditions.py", "word_table.py", "summary_text.py", "conditioning.py")}
    if conventions.finished(folder / "summary.json", inputs) is None:
        words = word_table.Words(plan.rows, conditions)
        result = word_table.summarize(words, plan.pairs)
        smoke = "SMOKE on %d images, not a result" % len(plan.ids) if plan.data["smoke"] else "%d images" % len(plan.ids)
        weights = {e["weights_sha256"] for e in plan.conditions.values()} - {None}
        notes = ["%s, %d ground-truth words: %d conditionable, %d scorable on fixed crops" % (
                     smoke, len(words.image), int(words.conditionable.sum()), int(words.scorable.sum())),
                 "weights: %s" % (", ".join(sorted(weights)) or "not stated"),
                 "no-text reference: %s" % plan.no_text,
                 "existing evaluations reproduced: %s" % ", ".join(reproduction["evaluations"])]
        notes += ["same pixels in all images: %s and %s" % tuple(pair) for pair in plan.data["identical"]]
        markdown = summary_text.text("Evaluation of " + plan.data["title"], notes, list(conditions), totals, result, plan.pairs)
        write_tables(folder, words, result, {"inputs": inputs, "totals": totals}, markdown)
    print((folder / "summary.md").read_text())


def run_stage(stage, args):
    if stage == "prepare":
        return prepare(args)
    plan = conventions.Plan(args.output)
    if stage == "reproduce":
        print(reproduce_existing.describe(reproduce_existing.ensure(plan.output)["evaluations"]), flush=True)
    elif stage == "hints":
        for name in plan.conditions:
            hint_places(plan, name)
    elif stage == "spotters":
        for spotter in SPOTTERS:
            for name, entry in plan.conditions.items():
                if entry["evaluation"] is None:
                    driver.spot(plan, name, spotter, args.card)
    elif stage == "outcomes":
        for name in plan.conditions:
            for spotter in SPOTTERS:
                outcomes(plan, name, spotter)
    elif stage in ("crops", "background"):
        python, script = ("main", "crop_readings.py") if stage == "crops" else ("lpips", "background_errors.py")
        conventions.require_free_card(args.card)
        driver.call(python, [HERE / script, "--plan", plan.output], args.card)
    else:
        summary(plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("stage", choices=("all",) + STAGES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--card", help="nvidia-smi index, for the GPU stages")
    parser.add_argument("--set", choices=conventions.MANIFESTS)
    parser.add_argument("--manifest", type=Path, help="a cut ground-truth manifest of the set (smoke)")
    parser.add_argument("--condition", action="append", default=[], metavar="NAME=FOLDER")
    parser.add_argument("--existing", action="append", default=[], metavar="NAME=IMAGES,RUN_EVAL_FOLDER,CELL[,HINTS]")
    parser.add_argument("--no-text", metavar="NAME")
    parser.add_argument("--pair", action="append", default=[], metavar="FIRST:SECOND", help="difference first - second")
    parser.add_argument("--same-hints", nargs="+", default=[], metavar="NAME", help="stop unless these had the same hints")
    parser.add_argument("--identical", action="append", default=[], metavar="FIRST:SECOND", help="stop unless all pixels agree")
    parser.add_argument("--title")
    args = parser.parse_args()
    args.output = args.output.resolve()
    stages = STAGES if args.stage == "all" else (args.stage,)
    if set(stages) & set(GPU_STAGES) and not (args.card or "").isdigit():
        raise SystemExit("--card must be an nvidia-smi index")
    for stage in stages:
        print("== %s" % stage, flush=True)
        run_stage(stage, args)


if __name__ == "__main__":
    sys.exit(main())
