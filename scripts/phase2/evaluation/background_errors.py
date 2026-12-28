"""Errors of every condition inside and outside the text, against two references (one GPU, the LPIPS env).

    CUDA_VISIBLE_DEVICES=N LPIPS_PYTHON background_errors.py --plan OUTPUT

`no_text`: against the restoration without text by the same weights (INVARIANCE: what the text changed).
`clean`: against the clean high-quality image, a 512x512 JPEG (FIDELITY). The no-text condition has only this.
Region and errors are scripts/eval/background.py, unchanged: "in" is the union of ALL ground-truth polygons of
the image, not dilated, "out" everything else; summed squared error over 8-bit RGB, AlexNet LPIPS.
One result file per condition, OUTPUT/background/<condition>.json.
"""
import argparse
from pathlib import Path

import conventions
from conventions import common

import background

CODE = ("background_errors.py",)


def references(plan, name):
    return ["clean"] if name == plan.no_text else ["no_text", "clean"]


def inputs(plan, name):
    return {"images": plan.digest(name), "no_text_images": plan.digest(plan.no_text),
            "clean_images": common.digest(plan.data["clean_sha256"]), "manifest": plan.data["manifest_sha256"],
            "code": conventions.code_digest(*CODE)}


def compare(plan, name, model, device):
    result = {reference: {} for reference in references(plan, name)}
    for row in plan.rows:
        mask = background.text_mask([instance["polygon"] for instance in row["instances"]])
        image = plan.image(name, row["id"])
        for reference in result:
            other = plan.clean(row) if reference == "clean" else plan.image(plan.no_text, row["id"])
            result[reference][row["id"]] = background.compare(image, other, mask, model, device)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0", help="cpu: smoke plans only")
    args = parser.parse_args()
    plan, device = conventions.Plan(args.plan), args.device
    if device == "cpu" and not plan.data["smoke"]:
        raise SystemExit("a full evaluation is made on a card")
    todo = [name for name in plan.conditions if conventions.finished(plan.output / "background" / (name + ".json"), inputs(plan, name)) is None]
    if not todo:
        print("background: nothing to do")
        return
    import torch

    torch.set_num_threads(conventions.thread_limit())
    if device != "cpu" and torch.cuda.device_count() != 1:
        raise SystemExit("exactly one card has to be visible")
    model, missing = background.load_lpips(device)
    if missing:
        raise SystemExit("LPIPS is required: %s" % missing)
    for name in todo:
        found = compare(plan, name, model, device)
        conventions.save(plan.output / "background" / (name + ".json"), inputs(plan, name), against=found)
        print("%s: compared with %s" % (name, " and ".join(found)), flush=True)


if __name__ == "__main__":
    main()
