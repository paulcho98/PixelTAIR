"""Crop recognition: read a rectified crop of the prediction at every ground-truth box.

Started by run_eval.py in the ScaleSR environment. Needs a GPU.

Scored instances (the same for every cell, they depend on the manifest only): the text passes
the spec-section-3 filter and is not empty after `evalcommon.normalize_text`. Whether the
recognizer could encode the raw string (PARSeq has no space) does not matter: it only reads.
A word is correct if the normalized reading equals the normalized reference; CER = summed
edit distance / summed reference length, both normalized.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import evalcommon as common


def load_ocr():
    """The only place that imports scalesr/losses/ocr.py."""
    if str(common.REPO) not in sys.path:
        sys.path.insert(0, str(common.REPO))
    from scalesr.losses.ocr import load_recognizer, rectified_crops

    return load_recognizer, rectified_crops


def select_instances(rows):
    """{id: [instance index, ...]} of the scored instances, and the exclusion counts."""
    counts = {"instances": 0, "failed_text_filter": 0, "empty_after_normalization": 0, "scored": 0}
    selected = {}
    for row in rows:
        keep = []
        for index, instance in enumerate(row["instances"]):
            counts["instances"] += 1
            if not common.passes_text_filter(instance["text"]):
                counts["failed_text_filter"] += 1
            elif not common.normalize_text(instance["text"]):
                counts["empty_after_normalization"] += 1
            else:
                counts["scored"] += 1
                keep.append(index)
        selected[row["id"]] = keep
    return selected, counts


def cell_items(rows, selected, readings):
    """{id: [scored instance, ...]}, fully determined by the manifest and the readings."""
    per_image = {}
    for row in rows:
        chosen, texts = selected[row["id"]], readings[row["id"]]
        if len(chosen) != len(texts):
            raise ValueError("%s: %d readings for %d scored instances" % (row["id"], len(texts), len(chosen)))
        items = []
        for index, reading in zip(chosen, texts):
            instance = row["instances"][index]
            side = common.short_side(instance["polygon"])
            items.append(dict(index=index, text=instance["text"], reading=reading, short_side=round(side, 3),
                              bin=common.size_bin(side), **score_reading(instance["text"], reading)))
        per_image[row["id"]] = items
    return per_image


def score_reading(text, reading):
    reference, hypothesis = common.normalize_text(text), common.normalize_text(reading)
    return {
        "correct": int(hypothesis == reference),
        "edits": common.edit_distance(hypothesis, reference),
        "length": len(reference),
    }


def read_cell(rows, load, selected, recognizer, rectified_crops, device, batch=256):
    """{id: [reading, ...]} aligned with `selected`; `load(id)` returns the RGB image."""
    import torch

    readings = {row["id"]: [] for row in rows}
    pending, owners = [], []

    def flush():
        if pending:
            texts = recognizer.read(torch.cat(pending))
            if len(texts) != len(owners):
                raise RuntimeError("%d readings for %d crops" % (len(texts), len(owners)))
            for owner, text in zip(owners, texts):
                readings[owner].append(text)
            pending.clear()
            owners.clear()

    with torch.inference_mode():
        for row in rows:
            chosen = [row["instances"][k]["polygon"] for k in selected[row["id"]]]
            if not chosen:
                continue
            pixels = torch.from_numpy(load(row["id"])).float().permute(2, 0, 1)
            tensor = pixels[None].to(device) / 127.5 - 1
            crops = rectified_crops(tensor, [(0, polygon) for polygon in chosen], size=(32, 128))
            if tuple(crops.shape) != (len(chosen), 3, 32, 128):
                raise RuntimeError("rectified_crops returned %s for %d polygons" % (tuple(crops.shape), len(chosen)))
            pending.append(crops)
            owners.extend([row["id"]] * len(chosen))
            if len(owners) >= batch:
                flush()
        flush()
    return readings


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    common.add_stage_arguments(parser)
    args = parser.parse_args()
    experiment = common.Experiment(args.experiment, args.run_id)
    if experiment.external:
        raise SystemExit("crop recognition needs predictions of the oracle runner")

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("no GPU visible")
    load_recognizer, rectified_crops = load_ocr()
    recognizer = load_recognizer(args.checkpoint, "cuda")
    selected, counts = select_instances(experiment.rows)
    readings = read_cell(experiment.rows, lambda i: experiment.image(args.cell, i), selected, recognizer,
                         rectified_crops, "cuda")
    package = common.REPO / "scalesr"
    common.write_artifact(
        args.output, args.run_id, "crops", args.cell, counts=counts,
        per_image=cell_items(experiment.rows, selected, readings),
        information=common.information(
            ("torch", "timm", "numpy", "Pillow", "opencv-python-headless"),
            [args.checkpoint, package / "losses/ocr.py", package / "instances.py"], [package / "third_party/parseq"]))
    print("%s: %s" % (args.cell, counts))


if __name__ == "__main__":
    main()
