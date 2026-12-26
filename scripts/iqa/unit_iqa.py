"""Score a folder of restored images with the image-quality metrics of the UniT evaluation.

    /envs/conda/dit4sr_env/bin/python scripts/iqa/unit_iqa.py \
        --manifest M.jsonl --images FOLDER --output OUT.csv [--device cuda:0]

The definitions are those of DiT4SR/test/test.py, its "Full" column: the pyiqa metrics of lines
166-173 with their default options, on the 8-bit images made into tensors as in lines 456-466,
with TF32 arithmetic (see use_unit_precision), hence only on a CUDA device.
FOLDER holds one <id>.png for every manifest row; the row's `hq` file is the clean image.
OUT.csv gets one row per image and a last row `mean`; OUT.json next to it says what was scored.
Contract: reports/pixeltair/spec_iqa_unit_definitions.md.
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
from importlib import metadata
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import ToTensor

# column name -> pyiqa metric name (`ssimc` is SSIM over the three colour channels)
METRICS = {
    "psnr": "psnr",
    "ssim": "ssimc",
    "lpips": "lpips",
    "dists": "dists",
    "niqe": "niqe",
    "musiq": "musiq",
    "maniqa": "maniqa",
    "clipiqa": "clipiqa",
}


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
RGB_8_BIT = b"\x08\x02"  # bit depth and colour type, bytes 24 and 25 of a PNG file


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_pairs(manifest, folder):
    """[(id, restored path, clean path)] in manifest order.

    Everything that can be refused without computing a metric is refused here: ids that are not
    exactly the folder's .png files, restored images that are not 8-bit RGB (PIL would convert
    them silently), and pairs of different size (nothing is ever resized).
    """
    with open(manifest, encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines if line.strip()]
    ids = [row["id"] for row in rows]
    if not ids:
        raise ValueError(f"{manifest} names no images")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{manifest} names an id more than once")
    expected = {f"{image_id}.png" for image_id in ids}
    present = {path.name for path in Path(folder).iterdir() if path.suffix.lower() == ".png"}
    differences = {"missing": expected - present, "not in the manifest": present - expected}
    for problem, names in differences.items():
        if names:
            raise ValueError(f"{folder}: {len(names)} images {problem}, e.g. {sorted(names)[:3]}")

    pairs = [(row["id"], Path(folder) / f"{row['id']}.png", Path(row["hq"])) for row in rows]
    for image_id, restored, clean in pairs:
        with open(restored, "rb") as file:
            header = file.read(26)
        if header[:8] != PNG_SIGNATURE or header[24:] != RGB_8_BIT:
            raise ValueError(f"{image_id}: the restored image is not an 8-bit RGB PNG file")
        with Image.open(restored) as first, Image.open(clean) as second:  # reads the headers only
            if first.size != second.size:
                raise ValueError(f"{image_id}: restored {first.size}, clean {second.size}")
    return pairs


def load_image(path, device):
    """RGB float32 tensor (1, 3, H, W) in [0, 1], as DiT4SR/test/test.py:456-462."""
    with Image.open(path) as image:
        tensor = ToTensor()(image.convert("RGB"))
    return tensor.to(device=device, dtype=torch.float32).unsqueeze(0).clamp(0.0, 1.0)


def use_unit_precision():
    """Let CUDA compute float32 matrix products and convolutions in TF32, as UniT's process does.

    test.py does not say so itself: it imports pipelines/pipeline_dit4sr.py, that utils/vaehook.py,
    and that utils/devices.py, which switches TF32 on at import (:46-47). PyTorch's default is off
    for matrix products. NIQE sees it most: pyiqa makes the grey image by a float32 matrix product
    and rounds it to whole grey levels, and TF32 moves some pixels to the next level.
    """
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def create_metrics(device):
    import pyiqa  # here, so that the refusals can be tested without pyiqa and its weights

    return {column: pyiqa.create_metric(name, device=device) for column, name in METRICS.items()}


def score_pair(image_id, restored, clean, metrics):
    """{column: value} of one image; the no-reference metrics ignore the clean image."""
    values = {
        column: torch.mean(metric(restored, clean)).item() for column, metric in metrics.items()
    }
    for column, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f"{image_id}: {column} is {value}")
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="the .csv file to create")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    if args.output.suffix != ".csv":
        parser.error("--output must end in .csv")
    device = torch.device(args.device)
    if device.type != "cuda":
        parser.error(f"--device {args.device}: UniT's numbers were computed in TF32, which only"
                     " CUDA cards have; without it NIQE and MUSIQ come out different")
    provenance_path = args.output.with_suffix(".json")
    for path in (args.output, provenance_path):
        if path.exists():
            raise FileExistsError(f"{path} exists")

    pairs = read_pairs(args.manifest, args.images)
    use_unit_precision()
    metrics = create_metrics(device)
    provenance = {
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": file_sha256(args.manifest),
        "images": str(args.images.resolve()),
        "number_of_images": len(pairs),
        "metrics": METRICS,
        "versions": {name: metadata.version(name) for name in ("pyiqa", "torch", "torchvision")},
        "script_sha256": file_sha256(__file__),
        "device": args.device,
        "card": torch.cuda.get_device_name(device),
        # read back after pyiqa is loaded, so this is what the metrics run with
        "tf32_matrix_products": torch.backends.cuda.matmul.allow_tf32,
        "tf32_convolutions": torch.backends.cudnn.allow_tf32,
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }

    rows = []
    for number, (image_id, restored, clean) in enumerate(pairs, 1):
        values = score_pair(
            image_id, load_image(restored, device), load_image(clean, device), metrics
        )
        rows.append({"id": image_id, **values})
        if number % 100 == 0 or number == len(pairs):
            print(f"{number}/{len(pairs)}", flush=True)
    mean = {column: math.fsum(row[column] for row in rows) / len(rows) for column in METRICS}

    # Written only when every image is scored; mode "x" refuses a file that appeared meanwhile.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(provenance_path, "x", encoding="utf-8") as file:
        json.dump(provenance, file, indent=2)
        file.write("\n")
    with open(args.output, "x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, ["id", *METRICS])
        writer.writeheader()
        writer.writerows([*rows, {"id": "mean", **mean}])
    print("mean  " + "  ".join(f"{column} {value:.4f}" for column, value in mean.items()))


if __name__ == "__main__":
    main()
