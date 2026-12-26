"""Makes the low-quality validation inputs, once for all runs, and prints their hash.

The images are the SA-Text crops that training leaves out without their being test images. The result
depends on the number of CPU threads, so there is exactly one here.
"""

import argparse
import os

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

import cv2  # noqa: E402
import torch  # noqa: E402

from scalesr.config import VALIDATION_DEFAULTS  # noqa: E402
from scalesr.data.satext import SATextDataset  # noqa: E402
from scalesr.validation import build_inputs  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default="/mnt/sdb/text_restoration/tair_published/sa_text")
    parser.add_argument("--exclude", default="configs/pixeltair/satext_test_ids.txt")
    parser.add_argument("--degradation", default="configs/degradation.yaml")
    parser.add_argument("--output", default=VALIDATION_DEFAULTS["inputs"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    dataset = SATextDataset(args.data, args.degradation, args.exclude)
    found = build_inputs(dataset, args.output)
    print(f"{args.output}: {len(dataset.held_out)} images, validation.inputs_sha256 {found}")
    if found != VALIDATION_DEFAULTS["inputs_sha256"]:
        print("These are NOT the inputs of the default configuration")


if __name__ == "__main__":
    main()
