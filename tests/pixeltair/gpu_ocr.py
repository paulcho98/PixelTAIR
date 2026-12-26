"""Acceptance 11 with the real recognizer, and 12: the share of SA-Text the OCR loss supervises."""

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import test_data  # noqa: E402
import test_ocr  # noqa: E402
import torch  # noqa: E402
from tiny import ROOT  # noqa: E402

from scalesr.config import OCR_DEFAULTS  # noqa: E402
from scalesr.data.satext import SATextDataset  # noqa: E402
from scalesr.infer import image_tensor  # noqa: E402
from scalesr.instances import eligible_text, self_intersects  # noqa: E402
from scalesr.losses.ocr import load_recognizer, rectified_crops  # noqa: E402


def supervision(readable, limit):
    """Counts of one image: the loss uses at most limit of its readable instances."""
    return {
        "readable": readable,
        "supervised": min(readable, limit),
        "images with supervision": int(readable > 0),
        "images above the limit": int(readable > limit),
    }


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def draw(total, images):
    """The images of the probe: always the same ones, at most all of them."""
    return random.Random(0).sample(range(total), min(images, total))


def canonical_dataset(data, exclude_ids):
    """The training images of the experiments: a wrong exclusion list or split is refused."""
    dataset = SATextDataset(
        data, ROOT / "configs/degradation.yaml", exclude_ids, test_data.digest_of_configs()
    )
    test_data.check_split(dataset)
    return dataset


def main():
    from PIL import Image

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="weights/parseq-bb5792a6.pt")
    parser.add_argument("--data", default="/mnt/sdb/text_restoration/tair_published/sa_text")
    parser.add_argument("--exclude-ids", default="configs/pixeltair/satext_test_ids.txt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--images", type=positive, default=2000)
    parser.add_argument(
        "--max-instances",
        type=positive,
        default=OCR_DEFAULTS["max_instances"],
        help="loss.ocr.max_instances",
    )
    args = parser.parse_args()
    dataset = canonical_dataset(args.data, args.exclude_ids)
    recognizer = load_recognizer(args.checkpoint, "cpu")
    test_ocr.recognizer = lambda: recognizer
    for name, test in vars(test_ocr).items():
        if name.startswith("test_"):
            test()
            print(f"ok     11 {name}", flush=True)
    recognizer = load_recognizer(args.checkpoint, args.device)
    encodable = [recognizer.can_encode(text) for text in dataset.texts]
    crossed = sum(
        self_intersects(polygon) for polygon, good in zip(dataset.polygons, encodable) if good
    )
    print(f"{len(dataset)} images (expected 118343), {len(dataset.texts)} instances")
    print(f"{crossed} encodable instances with a self-intersecting polygon (176 with the test set)")
    counts, sample = Counter(), draw(len(dataset), args.images)
    for index in sample:
        items = dataset.instances(index)
        counts["instances"] += len(items)
        counts["text filter"] += sum(eligible_text(item["text"]) for item in items)
        items = [i for i in items if recognizer.can_encode(i["text"]) and not self_intersects(i["polygon"])]
        counts["encodable, simple polygon"] += len(items)
        if items:
            with Image.open(dataset.directory / f"{dataset.ids[index]}.jpg") as image:
                hq = image_tensor(image.convert("RGB"), args.device)
            read = recognizer.read(rectified_crops(hq, [(0, item["polygon"]) for item in items]))
            readable = sum(a == item["text"] for a, item in zip(read, items))
            counts.update(supervision(readable, args.max_instances))
    print(f"12: {len(sample)} images: {dict(counts)}")
    for name in ("readable", "supervised"):
        print(f"12: {name} share {counts[name] / counts['instances']:.3f}")


if __name__ == "__main__":
    with torch.enable_grad():
        main()
