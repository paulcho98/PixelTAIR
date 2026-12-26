"""Evaluate the predictions of one dataset on one GPU, from scratch, into a new folder.

    python scripts/eval/run_eval.py --dataset satext --level 2 --manifest m.jsonl \
        --predictions out/ --cells C0 C1 C2 C3 C4 C5 C6 C7 C4u --gpu 0 --out eval_satext_lv2/

--predictions is a finished output folder of scripts/oracle_text.py. One invocation is one
evaluation: --out must not exist or be empty, nothing is reused, and nothing is resumed. After
a crash, start again with a new folder. The driver draws a run id; every file a stage writes
carries it together with stage, cell and spotter, and every reader insists on them.

Order: preflight (CPU, always), then for each spotter and cell spot (GPU) and score (CPU), then
crops (GPU), background (GPU) and effects (CPU). --stages selects stages of this invocation:
score needs spot, and effects needs everything unless --smoke is given. TAIR_eval is only
imported: bytecode writing is off and every process works in a temporary directory. Runs of the
same spotter are serialized with a lock file, also across drivers.

Smoke test: write a reduced manifest (for example the first lines of the full one) and give
that same file to both programs, because the predictions are tied to the manifest's hash:
    head -n 8 m.jsonl > small.jsonl
    python scripts/oracle_text.py --manifest small.jsonl ...
    python scripts/eval/run_eval.py --manifest small.jsonl --smoke ...
--smoke also allows missing LPIPS and a subset of stages or spotters; its report is always
marked INCOMPLETE.

Reference check on images without oracle records:
    ... --external --stages spot score --cells C0      (images in <predictions>/C0/<id>.png)
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import evalcommon as common
import preflight

HERE = Path(__file__).resolve().parent
ENVS = Path("/envs/conda")
SPOTTER_PYTHON = {"testr": ENVS / "TESTR_tair/bin/python", "abcnetv2": ENVS / "abcnet_tair/bin/python"}
MAIN_PYTHON = "/envs/scalesr/bin/python"  # no lpips
LPIPS_PYTHON = ENVS / "mvr/bin/python"  # torch, cv2 and lpips
STAGES = ("spot", "score", "crops", "background", "effects")
RESULT_STAGES = ("score", "crops", "background")  # what effects.py reads
LOCKS = Path("/tmp")


@contextlib.contextmanager
def spotter_lock(spotter):
    with open(LOCKS / ("pixeltair_eval_%s_%d.lock" % (spotter, os.getuid())), "w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("waiting for another %s run" % spotter, flush=True)
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def claim_folder(folder):
    """Make `folder` the output of this invocation and return the new run id. Creating RUN_ID
    exclusively decides between two drivers that found the same empty folder."""
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise SystemExit("%s is not empty; every evaluation needs a new folder" % folder)
    run_id = uuid.uuid4().hex
    try:
        with open(folder / "RUN_ID", "x") as handle:
            handle.write(run_id + "\n")
    except FileExistsError:
        raise SystemExit("another evaluation has just started in %s" % folder)
    return run_id


def child_environment(gpu):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME") and not k.startswith("EVAL_")}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", CUDA_DEVICE_ORDER="PCI_BUS_ID",
               CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="8")
    return env


def run(python, script, arguments, gpu="", dry_run=False):
    command = [str(python), str(HERE / script)] + [str(a) for a in arguments]
    print("+ CUDA_VISIBLE_DEVICES=%s %s" % (gpu, " ".join(command)), flush=True)
    if not dry_run:
        with tempfile.TemporaryDirectory(prefix="pixeltair_eval_") as work:
            subprocess.run(command, check=True, cwd=work, env=child_environment(gpu))


def require_free_gpu(gpu):
    used = subprocess.run(
        ["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True).stdout.strip()
    if int(used) > 1000:
        raise SystemExit("GPU %s is in use (%s MiB); pass --share-gpu to run anyway" % (gpu, used))


def check_arguments(args):
    for name in ("cells", "stages", "spotters"):
        values = getattr(args, name)
        if len(set(values)) != len(values):
            raise SystemExit("--%s has duplicates" % name)
    if args.smoke and args.cells == ["C0"] and "background" in args.stages and {"spot", "crops"} & set(args.stages):
        print("background is left out: it compares other cells with C0, and only C0 is evaluated")
        args.stages = [stage for stage in args.stages if stage != "background"]
    stages = set(args.stages)
    if args.level not in common.LEVELS[args.dataset]:
        raise SystemExit("--dataset satext needs --level 1, 2 or 3; realtext has no level")
    if args.external and stages != {"spot", "score"}:
        raise SystemExit("--external needs --stages spot score")
    for option, value in (("--weights-sha256", args.weights_sha256), ("--base-model-sha256", args.base_model_sha256)):
        if value is not None and args.external:
            raise SystemExit("%s has no meaning with --external" % option)
        if value is not None and not preflight.is_sha256(value):
            raise SystemExit("%s is not a sha256" % option)
    if "score" in stages and "spot" not in stages:
        raise SystemExit("score needs spot in the same invocation")
    if "background" in stages and set(args.cells) == {"C0"}:
        raise SystemExit("background compares other cells with C0")
    if "effects" in stages:
        if not stages & set(RESULT_STAGES):
            raise SystemExit("effects needs at least one of the stages %s" % ", ".join(RESULT_STAGES))
        if not args.smoke and (stages != set(STAGES) or set(args.spotters) != set(common.SPOTTERS)):
            raise SystemExit("effects needs all stages and both spotters, or --smoke")


def absolute_program(name):
    """Stages run in a temporary directory, so a relative path must be made absolute here.
    Symlinks stay: a virtual environment is recognized by the path of its python."""
    name = str(name)
    path = os.path.abspath(name) if os.path.dirname(name) else shutil.which(name)
    if path is None or not os.path.isfile(path) or not os.access(path, os.X_OK):
        raise SystemExit("python interpreter not found or not executable: %s" % name)
    return os.path.abspath(path)  # `which` returns a relative path for a relative PATH entry


def check_programs(args):
    """Make the interpreters absolute, and find missing files before anything has been spent."""
    args.main_python = absolute_program(args.main_python)
    args.spotter_python = {}
    if "spot" in args.stages:
        args.spotter_python = {spotter: absolute_program(SPOTTER_PYTHON[spotter]) for spotter in args.spotters}
    if "background" in args.stages:
        args.background_python = absolute_program(args.background_python)
    if "crops" in args.stages:
        args.checkpoint = args.checkpoint.resolve()
        try:
            with open(args.checkpoint, "rb") as handle:
                empty = not handle.read(1)
        except OSError as error:
            raise SystemExit("recognizer checkpoint is not readable: %s" % error)
        if empty:
            raise SystemExit("recognizer checkpoint is empty: %s" % args.checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=list(common.DATASETS), required=True)
    parser.add_argument("--level", type=int, help="SA-Text degradation level, required for satext")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--cells", nargs="+", choices=common.CELLS, default=list(common.CELLS))
    parser.add_argument("--gpu", required=True, help="physical GPU index")
    parser.add_argument("--out", required=True, type=Path, help="new or empty folder")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--spotters", nargs="+", choices=common.SPOTTERS, default=list(common.SPOTTERS))
    parser.add_argument("--weights-sha256", help="expected digest of the LoRA if it is not the released one")
    parser.add_argument("--base-model-sha256", help="expected digest of the base model if it is not the pinned one")
    parser.add_argument("--checkpoint", type=Path, default=common.REPO / "weights/parseq-bb5792a6.pt")
    parser.add_argument("--main-python", default=MAIN_PYTHON, help="ScaleSR environment")
    parser.add_argument("--background-python", default=LPIPS_PYTHON, help="environment with torch, cv2 and lpips")
    parser.add_argument("--smoke", action="store_true", help="reduced manifest, stages or LPIPS; always INCOMPLETE")
    parser.add_argument("--external", action="store_true", help="images without oracle records: spot and score only")
    parser.add_argument("--share-gpu", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the commands, touch nothing")
    args = parser.parse_args()
    check_arguments(args)
    check_programs(args)
    if args.dry_run:
        evaluate(args, "DRY-RUN")
        return
    if not args.share_gpu and set(args.stages) & {"spot", "crops", "background"}:
        require_free_gpu(args.gpu)
    evaluate(args, claim_folder(args.out.resolve()))
    print("finished: %s" % args.out.resolve())


def evaluate(args, run_id):
    out = args.out.resolve()
    shared = ["--run-id", run_id, "--experiment", out / "experiment.json"]
    others = [cell for cell in args.cells if cell != "C0"]

    def call(python, script, *arguments, gpu=""):
        run(python, script, arguments, gpu, args.dry_run)

    # C0 is needed as a reference even if it is not evaluated itself, but only for background.
    cells = args.cells + (["C0"] if "background" in args.stages and "C0" not in args.cells else [])
    call(args.main_python, "preflight.py", "--run-id", run_id, "--output", out / "experiment.json",
         "--dataset", args.dataset, *(["--level", args.level] if args.level else []),
         "--manifest", args.manifest.resolve(), "--predictions", args.predictions.resolve(),
         *(["--weights-sha256", args.weights_sha256] if args.weights_sha256 is not None else []),
         *(["--base-model-sha256", args.base_model_sha256] if args.base_model_sha256 is not None else []),
         *(["--smoke"] if args.smoke else []), *(["--external"] if args.external else []), "--cells", *cells)
    if "spot" in args.stages:
        for spotter in args.spotters:
            with contextlib.nullcontext() if args.dry_run else spotter_lock(spotter):
                for cell in args.cells:
                    saved, stage = out / "spotting" / spotter / cell, ["--spotter", spotter, *shared, "--cell", cell]
                    call(args.spotter_python[spotter], "spot.py", *stage, "--output", saved, gpu=args.gpu)
                    if "score" in args.stages:
                        call(args.spotter_python[spotter], "score_spotting.py", *stage, "--predictions", saved,
                             "--output", out / "scores" / spotter / (cell + ".json"))
    if "crops" in args.stages:
        for cell in args.cells:
            call(args.main_python, "crops.py", *shared, "--cell", cell, "--checkpoint", args.checkpoint,
                 "--output", out / "crops" / (cell + ".json"), gpu=args.gpu)
    if "background" in args.stages:
        for cell in others:
            call(args.background_python, "background.py", *shared, "--cell", cell,
                 "--output", out / "background" / (cell + ".json"), gpu=args.gpu)
    if "effects" in args.stages:
        call(args.main_python, "effects.py", *shared, "--output", out, "--cells", *args.cells,
             "--stages", *[stage for stage in RESULT_STAGES if stage in args.stages], "--spotters", *args.spotters)


if __name__ == "__main__":
    sys.exit(main())
