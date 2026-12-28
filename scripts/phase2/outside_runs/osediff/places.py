"""Names, folders and the saved Phase-1 run that the programs of this folder share. Standard library only.

The saved run is `osediff_released`: the released OSEDiff weights, prompted with OSEDiff's own automatic tags of the
low-quality input. Everything made here is compared with it, and nothing of it is written.

    OUTPUT/<setting>/<test set>/                       all images
    OUTPUT/<setting>/smoke_first_<N>_images/<test set>/   the first N images only, never a result
        images/<id>.png   images.jsonl   run.json      complete.json (written last, only when every image is there)
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[3]
RUNS = Path("/work/pixeltair_runs")
PHASE1_RESTORER = Path("/work/ScaleSR-p1/scripts/phase1/osediff_2x2")
OUTPUT = Path("/storage/TAIR/osediff_released")
MANIFESTS = {name: RUNS / "manifests" / (file + ".jsonl") for name, file in (
    ("realtext", "realtext"), ("satext_lv1", "satext_test_lv1"), ("satext_lv2", "satext_test_lv2"),
    ("satext_lv3", "satext_test_lv3"))}
SENTENCE, OWN_TAGS = "ground_truth_sentence_then_tags", "own_tags_only"
SETTINGS = {SENTENCE: "ground-truth words in one sentence, then its automatic tags",
            OWN_TAGS: "its automatic tags only: the saved run again, to show that this path reproduces it"}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def write_json(path, value):
    """Complete or not there at all."""
    path = Path(path)
    unfinished = path.with_name(path.name + ".unfinished")
    unfinished.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(unfinished, path)


def saved_folder(test_set):
    return RUNS / "phase1/osediff_eval/results/all_images" / test_set / "restorations/osediff_released/osediff"


def saved_run(test_set):
    """(run.json, the lines of images.jsonl) of the saved run, after checking that they are finished, belong together
    and belong to the manifest of the test set as it is now."""
    folder = saved_folder(test_set)
    run, log = read_json(folder / "run.json"), read_lines(folder / "images.jsonl")
    if run["status"] != "complete" or run["checkpoint"]["selection"] != "released" or run["arguments"]["prompt_policy"] != "lq_tags":
        raise SystemExit(f"{folder} is not the finished run of the released weights with their tags")
    if run["images_log_sha256"] != sha256(folder / "images.jsonl"):
        raise SystemExit(f"{folder}: images.jsonl is not the one of run.json")
    if run["manifest_sha256"] != sha256(MANIFESTS[test_set]):
        raise SystemExit(f"{MANIFESTS[test_set]} changed after the saved run")
    if [entry["id"] for entry in log] != [row["id"] for row in read_lines(MANIFESTS[test_set])]:
        raise SystemExit(f"{folder} has other images than {MANIFESTS[test_set]}")
    return run, log


def prompts(test_set):
    """(sha256 of the prompt file, its lines), as build_prompts.py wrote them."""
    path = HERE / "prompts" / f"{test_set}.jsonl"
    digest = sha256(path)
    if read_json(HERE / "prompts/summary.json")["test_sets"][test_set]["prompts_sha256"] != digest:
        raise SystemExit(f"{path} is not the file that summary.json describes")
    return digest, read_lines(path)


def output_folder(root, setting, test_set, limit=None):
    if setting not in SETTINGS or test_set not in MANIFESTS:
        raise SystemExit(f"unknown setting or test set: {setting}, {test_set}")
    folder = Path(root) / setting
    return folder / test_set if limit is None else folder / f"smoke_first_{limit}_images" / test_set
