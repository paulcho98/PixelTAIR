"""Direct comparison of a cell with C0: PSNR and LPIPS inside and outside the text boxes.

Started by run_eval.py in an environment with torch, cv2 and lpips. LPIPS is required, except in
a smoke run.

The inside region is the union of all ground-truth polygons of the image (unfiltered),
rasterized once per polygon; outside is the rest. Stored per image and region: the summed
squared error over the 8-bit RGB values, their number, and the mean of the AlexNet LPIPS
spatial map. The map has a receptive field, so changes inside the text leak into "outside";
`lpips_out_isolated` therefore also evaluates the prediction with its text region replaced by
C0, where only changes outside the text can count. A region without pixels gives null.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import evalcommon as common

def text_mask(polygons, size=common.IMAGE_SIZE):
    import cv2
    import numpy as np

    mask = np.zeros((size, size), dtype=np.uint8)
    for polygon in polygons:  # one call each: overlapping polygons must not cancel out
        points = np.round(np.asarray(polygon, dtype=np.float64) * 16).astype(np.int32)
        cv2.fillPoly(mask, [points.reshape(-1, 1, 2)], 1, lineType=cv2.LINE_8, shift=4)
    return mask.astype(bool)


def region_error(a, b, mask):
    import numpy as np

    difference = a[mask].astype(np.int64) - b[mask].astype(np.int64)
    return {"squared_error": int((difference ** 2).sum()), "values": int(difference.size)}


def alexnet_path():
    import torch

    return Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth"


def load_lpips(device):
    """(model, None) or (None, reason). Never downloads weights."""
    try:
        import lpips
    except ImportError as error:
        return None, "not importable: %s" % error
    if not alexnet_path().exists():
        return None, "AlexNet weights are not cached at %s" % alexnet_path()
    return lpips.LPIPS(net="alex", spatial=True, verbose=False).to(device).eval(), None


def lpips_map(model, a, b, device):
    import torch

    with torch.inference_mode():
        x, y = (torch.from_numpy(v.copy()).permute(2, 0, 1)[None].float().to(device) / 127.5 - 1 for v in (a, b))
        return model(x, y)[0, 0].cpu().numpy()


def compare(a, b, mask, model=None, device="cpu"):
    """`a` is the cell, `b` is C0."""
    import numpy as np

    result = {"in": region_error(a, b, mask), "out": region_error(a, b, ~mask)}
    if model is not None:
        values = lpips_map(model, a, b, device)
        isolated = lpips_map(model, np.where(mask[..., None], b, a), b, device)
        result["lpips_in"] = float(values[mask].mean()) if mask.any() else None
        result["lpips_out"] = float(values[~mask].mean()) if (~mask).any() else None
        result["lpips_out_isolated"] = float(isolated[~mask].mean()) if (~mask).any() else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_stage_arguments(parser)
    args = parser.parse_args()
    experiment = common.Experiment(args.experiment, args.run_id)
    if experiment.external or args.cell == "C0":
        raise SystemExit("this stage compares another cell of the oracle runner with C0")

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, missing = load_lpips(device)
    if missing and not experiment.smoke:
        raise SystemExit("LPIPS is required: %s" % missing)
    per_image = {}
    for row in experiment.rows:
        mask = text_mask([instance["polygon"] for instance in row["instances"]])
        cell, reference = (experiment.image(name, row["id"]) for name in (args.cell, "C0"))
        per_image[row["id"]] = compare(cell, reference, mask, model, device)
    names = ("torch", "torchvision", "numpy", "Pillow", "opencv-python", "opencv-python-headless", "lpips")
    common.write_artifact(args.output, args.run_id, "background", args.cell, lpips_missing=missing, per_image=per_image,
                          information=dict(common.information(names, [] if missing else [alexnet_path()]), device=device))
    print("%s: %d images compared with C0%s" % (args.cell, len(per_image), ", NO LPIPS: %s" % missing if missing else ""))


if __name__ == "__main__":
    main()
