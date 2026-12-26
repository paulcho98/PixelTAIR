"""Official detection and end-to-end scores of the spotter predictions of one cell (CPU).

Started by run_eval.py with the spotter's own python, after spot.py in the same invocation.
The manifest, the ground-truth archive and the prediction files must hold exactly the same
ids, the manifest instances must be the ground-truth instances, and every prediction file must
have been written by this invocation for this spotter and cell; anything else is an error.
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import evalcommon as common
import official


def subset_archive(source, ids, target):
    """Ground truth of a partial (smoke-test) manifest."""
    with zipfile.ZipFile(source) as archive, zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as out:
        for image_id in ids:
            out.writestr(image_id + ".txt", archive.read(image_id + ".txt"))


def load_records(folder, experiment, cell, spotter):
    """Predictions of spot.py as official records, in manifest order."""
    folder = Path(folder)
    common.require_same_ids(experiment.ids, {p.stem for p in folder.glob("*.json")}, "manifest", str(folder))
    records = []
    for image_id in experiment.ids:
        path = folder / (image_id + ".json")
        saved = common.read_artifact(path, experiment.run_id, "spot", cell, spotter)
        if saved["id"] != image_id or saved["image_sha256"] != experiment.hashes(cell)[image_id]:
            raise ValueError("%s was made from another image" % path)
        for p in saved["predictions"]:
            records.append({"image_id": image_id, "category_id": 1, "polys": p["polygon"],
                            "rec": p["text"], "score": p["score"]})
    return records


def score_predictions(spotter, dataset, rows, records, gt_zip, allow_subset=False, work=None):
    """All id and ground-truth checks, then the official scorer."""
    ids = [row["id"] for row in rows]
    truth = common.read_gt_zip(gt_zip)
    unknown = {r["image_id"] for r in records} - set(ids)
    if unknown:
        raise ValueError("predictions for ids outside the manifest: %s" % sorted(unknown)[:5])
    if allow_subset and set(ids) < set(truth):
        target = Path(work) / "gt_subset.zip"
        subset_archive(gt_zip, ids, target)
        gt_zip, truth = target, common.read_gt_zip(target)
    common.require_same_ids(ids, truth, "manifest", str(gt_zip))
    common.check_manifest_against_gt(rows, truth)
    result = official.score(spotter, dataset, records, gt_zip)
    for mode in result.values():
        common.require_same_ids(ids, mode["per_image"], "manifest", "official per-image output")
        if mode["totals"]["gt"] != sum(len(row["instances"]) for row in rows):
            raise RuntimeError("the official scorer did not use every ground-truth instance")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spotter", choices=common.SPOTTERS, required=True)
    parser.add_argument("--predictions", required=True, help="output folder of spot.py")
    common.add_stage_arguments(parser)
    args = parser.parse_args()

    experiment = common.Experiment(args.experiment, args.run_id)
    info = common.DATASETS[experiment.dataset]
    records = load_records(args.predictions, experiment, args.cell, args.spotter)
    with official.scratch_directory() as work:
        result = score_predictions(args.spotter, experiment.dataset, experiment.rows, records, info["gt_zip"],
                                   allow_subset=experiment.smoke, work=work)
    found = official.spotter_information(args.spotter)
    found.update(common.information((), [info["gt_zip"], info["lexicon"], info["pairs"]]))
    common.write_artifact(args.output, args.run_id, "score", args.cell, args.spotter,
                          saved_detections=len(records), results=result, information=found)
    for mode, value in result.items():
        for task, scores in value["scores"].items():
            print("%s %s: P %.4f R %.4f F %.4f" % ((mode, task) + tuple(scores[k] for k in ("precision", "recall", "f1"))))


if __name__ == "__main__":
    main()
