"""Check the oracle predictions of an evaluation and write experiment.json (CPU).

Started by run_eval.py, in the ScaleSR environment, before any GPU work.

The manifest must be the evaluator ground truth (ids, strings, polygons in reading order), and
its LQ paths must be those of the requested dataset and level. The predictions must be a
finished run of scripts/oracle_text.py: run.json names this manifest and the expected LoRA
weights and base model, the run and every evaluated cell have a COMPLETE file with the number of images, and
every cell holds exactly the manifest ids. The record next to each image must say that the image is what the folder
claims: its id and cell, the run of run.json, the text configuration of the cell, and exactly
the instances that the runner's own `cell_instances` derives from the manifest (for C5 with
its seeded permutation of the strings).

A run made with other runner code than the current one is evaluated, but flagged.

Manifest, records and images are read once, as bytes; those bytes are what is validated and
hashed. Later stages verify the hash of the image bytes they decode.

--external is for images that did not come from the oracle runner, e.g. to reproduce an older
spotting score: there are no records to check, and only the spot and score stages follow.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import re
import sys
from pathlib import Path

import evalcommon as common

# What scripts/oracle_text.py writes: OUT/{run.json,COMPLETE}, OUT/<cell>/{<id>.png,<id>.json,COMPLETE}.
RUN_FILE, COMPLETE_FILE = "run.json", "COMPLETE"
RUN_PATHS = ("manifest", "base_model", "weights")
RUN_HASHES = ("manifest_sha256", "base_model_sha256", "weights_sha256", "code_sha256")
RECORD_FIELDS = ("id", "cell", "run", "text", "instances", "shuffled", "changed", "fixed")
RELEASED = common.REPO / "weights/ScaleSR-LoRA/SHA256SUMS"
# base_sha256 of scripts/oracle_text.py for SenseNova-U1.5-8B-MoT at the revision pinned in
# README.md, a2462cc1b549bace2c0896143bbbcbb3fa217c76 (18 files).
RELEASED_BASE = "8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969"


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def released_weights():
    """Digest of the released LoRA, from the checksum file that came with it."""
    lines = [line.split() for line in RELEASED.read_text().splitlines() if line.strip()]
    found = [digest for digest, name in lines if name.lstrip("*") == "scalesr_v1.safetensors"]
    if len(found) != 1 or not is_sha256(found[0]):
        raise ValueError("%s does not list scalesr_v1.safetensors once" % RELEASED)
    return found[0]


def load_oracle():
    """The only place that imports scripts/oracle_text.py (`CELLS`, `cell_instances`, `code_sha256`)."""
    if str(common.REPO) not in sys.path:
        sys.path.insert(0, str(common.REPO))
    spec = importlib.util.spec_from_file_location("oracle_text", common.REPO / "scripts/oracle_text.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def expected_text(oracle, cell):
    from scalesr.instances import text_config

    return text_config(oracle.CELLS[cell])


def same_text(recorded, expected):
    """`prompt_device` says where the understanding branch ran, not what was computed."""
    if expected["mode"] == "none":
        return recorded.get("mode") == "none"  # the other options have no effect
    return {k: v for k, v in recorded.items() if k != "prompt_device"} == {
        k: v for k, v in expected.items() if k != "prompt_device"}


def given_strings(oracle, row, shuffled_instances, seed):
    """The string C5 gave to every manifest instance, None if it was not used. The unshuffled
    cells use the same instances in the same order, which tells the k-th one apart."""
    originals = oracle.cell_instances("C4", row["instances"], seed, row["id"])[0]
    if [i["polygon"] for i in originals] != [i["polygon"] for i in shuffled_instances]:
        raise ValueError("%s: C4 and C5 do not use the same boxes" % row["id"])
    given, start = [None] * len(row["instances"]), 0
    for original, used in zip(originals, shuffled_instances):
        index = next((k for k in range(start, len(given)) if row["instances"][k]["polygon"] == original["polygon"]
                      and row["instances"][k]["text"] == original["text"]), None)
        if index is None:
            raise ValueError("%s: used instances are not the manifest instances in order" % row["id"])
        given[index], start = used["text"], index + 1
    return given


def check_run(run, manifest_sha256, weights_sha256, base_model_sha256, cells):
    """All fields the runner writes, with their types, and the expected manifest and models."""
    names = set(RUN_PATHS) | set(RUN_HASHES) | {"seed", "cells"}
    if not isinstance(run, dict) or set(run) != names:
        raise ValueError("run has the fields %s, expected %s" % (
            sorted(run) if isinstance(run, dict) else run, sorted(names)))
    for key in RUN_PATHS:
        if not isinstance(run[key], str) or not run[key]:
            raise ValueError("run.%s is not a path: %r" % (key, run[key]))
    for key in RUN_HASHES:
        if not is_sha256(run[key]):
            raise ValueError("run.%s is not a sha256: %r" % (key, run[key]))
    if isinstance(run["seed"], bool) or not isinstance(run["seed"], int):
        raise ValueError("run.seed is not an integer: %r" % (run["seed"],))
    listed = run["cells"]
    if not isinstance(listed, list) or not all(isinstance(c, str) and c in common.CELLS for c in listed) or (
            len(set(listed)) != len(listed)):
        raise ValueError("run.cells is not a list of different cells: %r" % (listed,))
    if not set(cells) <= set(listed):
        raise ValueError("run.cells is %r, evaluating %s" % (listed, list(cells)))
    if run["manifest_sha256"] != manifest_sha256:
        raise ValueError("restored from another manifest")
    if run["weights_sha256"] != weights_sha256:
        raise ValueError("weights are %s, expected %s" % (run["weights_sha256"], weights_sha256))
    if run["base_model_sha256"] != base_model_sha256:
        raise ValueError("base model is %s, expected %s" % (run["base_model_sha256"], base_model_sha256))


def expected_model(released, given):
    return {"sha256": released if given is None else given, "released": given in (None, released)}


def check_complete(folder, images):
    path = folder / COMPLETE_FILE
    if not path.is_file():
        raise ValueError("%s is missing: the oracle runner has not finished" % path)
    text = path.read_text().strip()
    if text != str(images):
        raise ValueError("%s says %r images, the manifest has %d" % (path, text, images))


def check_record(record, oracle, cell, row, run):
    """Raise unless `record` belongs to this cell, image and (already checked) run."""
    def require(condition, message):
        if not condition:
            raise ValueError("%s/%s: %s" % (cell, row["id"], message))

    missing = [key for key in RECORD_FIELDS if key not in record]
    require(not missing, "record has no %s" % ", ".join(missing))
    require(record["id"] == row["id"], "record of image %r" % record["id"])
    require(record["cell"] == cell, "record of cell %r" % record["cell"])
    require(record["run"] == run, "run is not that of %s: %s" % (RUN_FILE, record["run"]))
    expected = expected_text(oracle, cell)
    require(same_text(record["text"], expected), "text configuration %s, expected %s" % (record["text"], expected))
    used, shuffled, changed, fixed = oracle.cell_instances(cell, row["instances"], run["seed"], row["id"])
    require(record["instances"] == used, "the instances are not those the runner derives from the manifest")
    require((record["shuffled"], record["changed"], record["fixed"]) == (shuffled, changed, fixed),
            "shuffled, changed, fixed are not %s" % ((shuffled, changed, fixed),))


def build(dataset, level, manifest, predictions, cells, smoke=False, external=False, weights_sha256=None,
          base_model_sha256=None):
    """The content of experiment.json."""
    if external and (weights_sha256 is not None or base_model_sha256 is not None):
        raise ValueError("expected model digests have no meaning for external images")
    predictions = Path(predictions).resolve()
    info = common.DATASETS[dataset]
    data = Path(manifest).read_bytes()
    manifest_sha256 = hashlib.sha256(data).hexdigest()
    rows = common.parse_manifest(data, manifest)
    if len(rows) != info["images"] and not smoke:
        raise ValueError("%s has %d images, the manifest %d" % (dataset, info["images"], len(rows)))
    common.check_image_paths(rows, dataset, level)
    truth = common.read_gt_zip(info["gt_zip"])
    ids = [row["id"] for row in rows]
    common.require_same_ids(ids, set(truth) & set(ids) if smoke else truth, "manifest", str(info["gt_zip"]))
    common.check_manifest_against_gt(rows, truth)

    run = weights = base_model = oracle = current_code = None
    if not external:
        weights = expected_model(released_weights(), weights_sha256)
        base_model = expected_model(RELEASED_BASE, base_model_sha256)
        path = predictions / RUN_FILE
        if not path.is_file():
            raise ValueError("%s is missing: not an output of the oracle runner" % path)
        run = common.read_json(path)
        check_run(run, manifest_sha256, weights["sha256"], base_model["sha256"], cells)
        check_complete(predictions, len(ids))
        oracle = load_oracle()
        current_code = oracle.code_sha256()
    found, given = {}, {}
    for cell in cells:
        folder = predictions / cell
        common.check_prediction_folder(folder, ids)
        if not external:
            check_complete(folder, len(ids))
        found[cell] = {}
        for row in rows:
            path = folder / (row["id"] + ".png")
            image = path.read_bytes()
            common.decode_image(image, path)
            found[cell][row["id"]] = hashlib.sha256(image).hexdigest()
            if external:
                continue
            path = path.with_suffix(".json")
            if not path.is_file():
                raise ValueError("%s is missing: no record for the image" % path)
            record = common.read_json(path)
            check_record(record, oracle, cell, row, run)
            if cell == common.SHUFFLED_CELL:
                given[row["id"]] = given_strings(oracle, row, record["instances"], run["seed"])
    return {
        "dataset": dataset, "level": level, "smoke": smoke, "manifest": str(Path(manifest).resolve()),
        "manifest_sha256": manifest_sha256, "rows": rows, "predictions": str(predictions),
        "run": run, "weights": weights, "base_model": base_model, "current_runner_code": current_code,
        "harness_code": common.code_digest(Path(__file__).resolve().parent), "cells": found, "given": given,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset", choices=list(common.DATASETS), required=True)
    parser.add_argument("--level", type=int)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--cells", nargs="+", choices=common.CELLS, required=True)
    parser.add_argument("--output", required=True, help="experiment.json")
    parser.add_argument("--weights-sha256", help="expected digest if the weights are not the released ones")
    parser.add_argument("--base-model-sha256", help="expected digest if the base model is not the pinned one")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    for name in ("weights_sha256", "base_model_sha256"):
        if getattr(args, name) is not None and not is_sha256(getattr(args, name)):
            raise SystemExit("--%s is not a sha256" % name.replace("_", "-"))
    experiment = build(args.dataset, args.level, args.manifest, args.predictions, args.cells,
                       args.smoke, args.external, args.weights_sha256, args.base_model_sha256)
    common.write_artifact(args.output, args.run_id, "preflight", **experiment)
    print("preflight passed: %d images, cells %s" % (len(experiment["rows"]), " ".join(experiment["cells"])))
    for warning in common.provenance_warnings(experiment):
        print("WARNING: %s" % warning)


if __name__ == "__main__":
    main()
