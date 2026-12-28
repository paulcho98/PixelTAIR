"""One step of the scoring of one registered row on one test set. phase2/launch/score_outside_system.sh runs them all.

    python outside_run.py STEP --row terediff_ground_truth_caption --test-set realtext [--limit 8] [--card 7]

    images    check the image folder, make the folder that is scored     CPU
    score     both spotters with the official scorers                    card
    words     per word: detected, read exactly (--spotter, in the        CPU
              spotter's own environment)
    crops     every ground-truth word read by PARSeq and TrOCR           card
    quality   the eight UniT image-quality measures                      card
    finish    checks all steps again, tables/*.csv, complete.json        CPU

Every step is the one of the Phase-1 evaluation. `words` and `crops` call its programs; `score` and `quality` repeat the
main() of its score.py and image_quality.py around the same functions, because these two accept only their own row names.
A finished step is kept (its files are checked again by whatever reads them). The folder of an interrupted step is moved
to SCRATCH/interrupted, never reused and never deleted.
"""
import sys

sys.dont_write_bytecode = True  # before anything is imported
import outside_setup as setup  # isort: skip  first: folders and paths

import argparse
import subprocess
import time

import startup  # p1
from outside_setup import common, study
from study import layout

STEPS = ("images", "score", "words", "crops", "quality", "finish")


def finished_before(folder):
    """Whether a step is there and complete; what an interrupted one left is moved away."""
    if (folder / "complete.json").is_file():
        print("finished before: %s" % folder)
        return True
    if folder.exists():
        name = "_".join(folder.relative_to(setup.RESULTS).parts + (time.strftime("%Y%m%d_%H%M%S"),))
        target = setup.writable_folder(setup.SCRATCH / "interrupted" / name)
        target.parent.mkdir(parents=True, exist_ok=True)
        setup.writable_folder(folder).rename(target)
        print("an interrupted step was moved to %s" % target)
    return False


def images(args, entry, scope):
    startup.no_card()
    import outside_images

    folder = study.restoration_folder(scope, args.row)
    if finished_before(folder):
        outside_images.require_same_source(args.row, entry, scope)  # refuses another or a regenerated folder
        study.images(scope, args.row)  # refuses images that changed meanwhile
        return
    outside_images.prepare(args.row, entry, scope)


def score(args, entry, scope):
    """main() of p1's score.py."""
    import score as phase1_score  # p1

    folder = scope.folder / "evaluations" / args.row
    if finished_before(folder):
        return
    found = study.images(scope, args.row)
    card = study.claim_card(args.card)
    study.start(folder, scope, args.row, images_digest=study.digest_of_images(found), card=args.card)
    command = ["--dataset", scope.dataset, *(["--level", str(scope.level)] if scope.level else [])]
    command += ["--manifest", str(scope.manifest(folder)), "--predictions", str(study.restoration_folder(scope, args.row))]
    command += ["--cells", study.CELL, "--gpu", card, "--out", str(folder / "harness")]
    command += ["--external", "--stages", "spot", "score", *(["--smoke"] if args.limit else [])]
    code = phase1_score.run_harness(command)
    if code:
        raise SystemExit("the harness ended with %s" % code)
    study.scored(scope, args.row)  # the same images, spotter weights, configuration, ground truth and lexicons as our rows
    study.finish(folder, scope, args.row, study.EVALUATION_FILES, spotting_digests=study.spotting_digests(scope, args.row))


def phase1_program(module, *arguments):
    """main() of a Phase-1 program with these arguments; the rows of the registry are in its list of rows."""
    before, sys.argv = sys.argv, [module.__file__, *map(str, arguments)]
    try:
        code = module.main()
    finally:
        sys.argv = before
    if code:
        raise SystemExit("%s ended with %s" % (module.__name__, code))


def scope_arguments(args):
    return ["--test-set", args.test_set, *(["--limit", args.limit] if args.limit else [])]


def words(args, entry, scope):
    import official_words  # p1; it needs the environment of the spotter

    if not args.spotter:
        raise SystemExit("words needs --spotter")
    if not finished_before(scope.folder / "words" / args.spotter / args.row):
        phase1_program(official_words, "--spotter", args.spotter, *scope_arguments(args), "--rows", args.row)


def crops(args, entry, scope):
    if not finished_before(scope.folder / "crop_reads" / args.row):
        import crop_reads  # p1

        phase1_program(crop_reads, *scope_arguments(args), "--rows", args.row, "--device", "cuda:0")


def quality(args, entry, scope):
    """main() of p1's image_quality.py."""
    import image_quality as phase1_quality  # p1

    folder = scope.folder / "image_quality" / args.row
    if finished_before(folder):
        return
    digest = study.digest_of_images(study.images(scope, args.row))
    study.claim_card(args.card)
    made_with = {"images_digest": digest, "model_files_sha256": phase1_quality.require_models()}
    study.start(folder, scope, args.row, **made_with, environment={
        **phase1_quality.CACHES, **phase1_quality.PROXIES, "unset": phase1_quality.UNSET})
    command = [phase1_quality.PYTHON, str(study.CHILD), str(phase1_quality.SCRIPT), "--manifest", str(scope.manifest(folder))]
    command += ["--images", str(study.restoration_folder(scope, args.row) / study.CELL)]
    command += ["--output", str(folder / "scores.csv"), "--device", "cuda:0"]
    given = phase1_quality.environment()
    study.claim_card(args.card)
    subprocess.run(command, check=True, env=given)
    if study.digest_of_images(study.images(scope, args.row)) != digest:
        raise SystemExit("the images changed while they were scored")
    record = common.read_json(folder / "scores.json")
    if (record["manifest_sha256"], record["number_of_images"]) != (scope.manifest_sha256, len(scope.ids)):
        raise SystemExit("%s is of another manifest" % (folder / "scores.json"))
    study.finish(folder, scope, args.row, phase1_quality.FILES, **made_with)


def finish(args, entry, scope):
    startup.no_card()
    import outside_rows

    if (scope.folder / "complete.json").is_file():
        outside_rows.complete(args.row, scope)  # refuses changed images
        print("finished before: %s" % scope.folder)
        return
    finished_before(scope.folder / "tables")  # without a complete.json of their own: those of an interrupted step
    outside_rows.finish(args.row, entry, scope)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("--row", required=True)
    parser.add_argument("--test-set", required=True)
    parser.add_argument("--limit", type=int, help="smoke: only the first N images; not a result")
    parser.add_argument("--card", help="index as in nvidia-smi, for score and quality")
    parser.add_argument("--spotter", choices=study.SPOTTERS, help="for words")
    args = parser.parse_args()
    if args.step in ("score", "quality") and not args.card:
        raise SystemExit("%s needs --card" % args.step)
    setup.code()  # refuses changed Phase-1 code
    entry, scope = setup.choose(args.row, args.test_set, args.limit)
    {"images": images, "score": score, "words": words, "crops": crops, "quality": quality, "finish": finish}[args.step](
        args, entry, scope)


if __name__ == "__main__":
    layout.finish("OUTSIDE_SYSTEMS_" + (sys.argv[1].upper() if len(sys.argv) > 1 else "RUN"), main)
