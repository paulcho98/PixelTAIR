"""Starting the programs of one evaluation, each in its environment. Used by score_conditions.py and
reproduce_existing.py; every stage waits for the one before, so there is one process at a time."""
import json
import os
import subprocess
from pathlib import Path

import conventions
from conventions import CELL, HERE, TREE, common

import run_eval

PYTHONS = {"main": run_eval.MAIN_PYTHON, "lpips": run_eval.LPIPS_PYTHON, **run_eval.SPOTTER_PYTHON}


def call(python, command, card=None, **variables):
    """Run a program of this module or of the harness; without a card it sees none."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME") and not k.startswith("EVAL_")}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", CUDA_DEVICE_ORDER="PCI_BUS_ID",
               CUDA_VISIBLE_DEVICES="" if card is None else str(card), **variables)
    command = [str(PYTHONS[python])] + [str(part) for part in command]
    shown = [part if len(part) < 200 else part[:60] + "..." for part in command]
    print("+ %s%s" % ("" if card is None else "[card %s] " % card, " ".join(shown)), flush=True)
    subprocess.run(command, check=True, cwd=str(TREE), env=env)


def outcomes(path, inputs, evaluation, cell, spotter, dataset):
    """The per-word outcomes of one spotter, made unless they exist."""
    if conventions.finished(path, inputs) is None:
        call(spotter, [HERE / "official_outcomes.py", "--spotter", spotter, "--evaluation", evaluation, "--cell", cell,
                       "--dataset", dataset, "--inputs", json.dumps(inputs), "--output", path])
    return conventions.finished(path, inputs)


def check_evaluation(evaluation, cell, spotter, entry, manifest_sha256):
    """A folder of run_eval.py must have scored exactly the images of the plan against this ground truth."""
    evaluation = Path(evaluation)
    experiment = common.read_json(evaluation / "experiment.json")
    if experiment["manifest_sha256"] != manifest_sha256:
        raise SystemExit("%s was scored against another manifest" % evaluation)
    if experiment["cells"].get(cell) != entry["image_sha256"]:
        raise SystemExit("%s scored other images than those of the condition" % evaluation)
    path = evaluation / "scores" / spotter / (cell + ".json")
    if not path.is_file():
        raise SystemExit("%s is missing" % path)
    return path


def finished_attempt(folder, spotter):
    """The evaluation that finished: the score file is the last thing run_eval.py writes, and at once."""
    done = [a for a in conventions.attempts(folder) if (a / "scores" / spotter / (CELL + ".json")).is_file()]
    return done[-1] if done else None


def spot(plan, name, spotter, card):
    """scripts/eval/run_eval.py --external on one condition with one spotter, unless that is finished."""
    folder, entry = plan.output / "spotting" / name / spotter, plan.conditions[name]
    done = finished_attempt(folder, spotter)
    if done is not None:
        check_evaluation(done, CELL, spotter, entry, plan.data["manifest_sha256"])
        if common.read_json(done / "experiment.json")["harness_code"] != common.code_digest(TREE / "scripts/eval"):
            raise SystemExit("%s was scored by another version of the harness: use a new output folder" % done)
        return
    images = Path(entry["images"])
    if images.name != CELL:
        raise SystemExit("%s: a condition is scored from a folder named %s" % (name, CELL))
    arguments = ["--dataset", plan.dataset] + (["--level", plan.level] if plan.level else [])
    arguments += ["--manifest", plan.data["manifest"], "--predictions", images.parent, "--cells", CELL, "--gpu", card]
    arguments += ["--out", conventions.next_attempt(folder), "--external", "--stages", "spot", "score", "--spotters", spotter]
    call("main", [TREE / "scripts/eval/run_eval.py"] + arguments + (["--smoke"] if plan.data["smoke"] else []), card)
