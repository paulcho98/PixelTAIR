"""Run one text spotter over one cell; one JSON per image. Needs a GPU.

Started by run_eval.py with the spotter's own python. Inference is detectron2's
DefaultPredictor on the repo's evaluation config, i.e. the same resize, channel order, weights
and thresholds as `tools/train_net.py --eval-only`; decoding is the official
`TextEvaluator.instances_to_coco_json`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import evalcommon as common
import official


def to_bgr(rgb):
    """What DefaultPredictor expects, as a contiguous array."""
    return rgb[:, :, ::-1].copy()


def decode(evaluator, spotter, instances, image_id):
    if spotter == "testr":
        records = evaluator.instances_to_coco_json(instances, image_id)
    else:
        # The official decoder looks for "icdar2015" in the file name: never pass a path.
        records = evaluator.instances_to_coco_json(instances, {
            "image_id": image_id, "width": common.IMAGE_SIZE, "height": common.IMAGE_SIZE,
            "file_name": image_id + ".png",
        })
    return [{"polygon": r["polys"], "text": r["rec"], "score": r["score"]} for r in records]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spotter", choices=common.SPOTTERS, required=True)
    common.add_stage_arguments(parser)
    args = parser.parse_args()
    experiment = common.Experiment(args.experiment, args.run_id)
    hashes = experiment.hashes(args.cell)
    cfg = official.load_config(args.spotter)

    import torch
    from detectron2.engine import DefaultPredictor

    if not torch.cuda.is_available():
        raise SystemExit("no GPU visible")
    evaluator = official.make_evaluator(args.spotter, experiment.dataset)  # used for decoding only
    predictor = DefaultPredictor(cfg)
    for number, image_id in enumerate(experiment.ids, 1):
        instances = predictor(to_bgr(experiment.image(args.cell, image_id)))["instances"].to("cpu")
        common.write_artifact(
            Path(args.output) / (image_id + ".json"), args.run_id, "spot", args.cell, args.spotter,
            id=image_id, image_sha256=hashes[image_id],
            predictions=decode(evaluator, args.spotter, instances, image_id))
        if number % 50 == 0 or number == len(experiment.ids):
            print("%s %s %d/%d" % (args.spotter, args.cell, number, len(experiment.ids)), flush=True)


if __name__ == "__main__":
    main()
