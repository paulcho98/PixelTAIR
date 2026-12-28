"""Previews: every image of a set restored WITHOUT text by the generator partial_cond_gate, stored as PNG (one GPU).

    python v2_previews.py --set development|training --device cuda:0 [--part 0 --parts 1]

The condition is "no_text" of the evaluation (scripts/phase2/evaluation, cell C4 of scripts/oracle_text.py without any
instance): averaged weights of step 5,000, ScaleSR with that cell's text options, input = the stored 128x128 image,
enlarged x4 with Lanczos by the pipeline itself, colour correction adain. Before the work, the first image is also
restored by oracle_text.run_row, and both results must be the same pixels.
Written: SET/preview/ID.png; previews.jsonl (id, sha256, seconds) and previews.json when all images are done. The same
command continues an interrupted run. Several processes: --part P --parts N takes the images whose position % N is P.
"""

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import paths  # first: it puts this tree on the path

import numpy as np
import torch
from PIL import Image

import v2_common as common
from scalesr.fingerprint import base_sha256, file_sha256

WEIGHTS = Path("/storage/pixeltair_phase2_train/partial_cond_gate/weights/ema-step-5000.safetensors")
WEIGHTS_SHA256 = "173c34371eee16b78f93e5274e33f2c5ce8f41cc66f7c28d5399f990f0b2bf40"  # run.json of the evaluation
BASE_SHA256 = "8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969"  # the same
CELL = "C4"


def oracle():
    folder = str(paths.TREE / "scripts")
    if folder not in sys.path:
        sys.path.append(folder)
    import oracle_text

    if Path(oracle_text.__file__).resolve() != paths.TREE / "scripts/oracle_text.py":
        raise ImportError(f"oracle_text comes from {oracle_text.__file__}")
    return oracle_text


class Generator:
    """The pipeline as scripts/oracle_text.py loads it for cell C4, called without instances."""

    def __init__(self, device):
        from scalesr.instances import text_config
        from scalesr.pipeline import ScaleSR

        text = {**text_config(oracle().CELLS[CELL]), "prompt_device": None}
        self.pipe = ScaleSR.from_pretrained(str(WEIGHTS), device=device, base_model=str(paths.BASE_MODEL), text=text)

    def __call__(self, small):
        """uint8 [128, 128, 3] -> uint8 [512, 512, 3]"""
        return np.array(self.pipe(Image.fromarray(small), instances=None))

    def reference(self, path, name):
        image, _ = oracle().run_row(self.pipe, CELL, {"id": name, "lq": str(path), "instances": []}, 0)
        return np.array(image)


def check_models():
    if file_sha256(WEIGHTS) != WEIGHTS_SHA256:
        raise SystemExit(f"{WEIGHTS} is not the file that was evaluated")
    if base_sha256(paths.BASE_MODEL) != BASE_SHA256:
        raise SystemExit(f"{paths.BASE_MODEL} is not the base model of the evaluation")


def identity(images):
    scalesr = {str(p.relative_to(paths.TREE)): file_sha256(p) for p in sorted((paths.TREE / "scalesr").rglob("*.py"))}
    return {"manifest_sha256": images.manifest_sha256, "weights": str(WEIGHTS), "weights_sha256": WEIGHTS_SHA256,
            "base_model_sha256": BASE_SHA256, "cell": CELL, "instances": "none", "torch": torch.__version__,
            "code": {**common.code_sha256("v2_previews.py", "v2_common.py"), **scalesr,
                     "scripts/oracle_text.py": file_sha256(paths.TREE / "scripts/oracle_text.py")}}  # fmt: skip


def run(images, make_generator, journal):
    """Restores what the journal has to do. make_generator() is called only if there is something."""
    if not journal.todo:
        return
    generator = make_generator()
    rows = [images.rows[n] for n in journal.todo]

    def load(row):
        return common.verified(images.low_quality_path(row), row["lq_sha256"])

    def store(row, array, seconds):
        if array.shape != (512, 512, 3):
            raise ValueError(f"{row['id']}: the restoration is {array.shape}")
        data = common.png(array)
        common.write_bytes(images.preview_path(row["id"]), data)
        return {"id": row["id"], "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "seconds": round(seconds, 4)}

    first = generator(load(rows[0]))  # also the slow first call
    if not np.array_equal(first, generator.reference(images.low_quality_path(rows[0]), rows[0]["id"])):
        raise SystemExit("The restoration is not that of scripts/oracle_text.py: nothing was written")
    print("the first restoration equals that of scripts/oracle_text.py, pixel by pixel", flush=True)
    start, waiting = time.perf_counter(), []
    with ThreadPoolExecutor(1) as reading, ThreadPoolExecutor(3) as writing:
        following = reading.submit(load, rows[0])
        for number, row in enumerate(rows, 1):
            small = following.result()
            if number < len(rows):
                following = reading.submit(load, rows[number])
            began = time.perf_counter()
            array = generator(small)
            waiting.append(writing.submit(store, row, array, time.perf_counter() - began))
            while waiting and (len(waiting) > 12 or waiting[0].done()):
                journal.add(waiting.pop(0).result())
            if number % 500 == 0 or number == len(rows):
                each = (time.perf_counter() - start) / number
                print(f"{number} of {len(rows)} previews, {each:.3f} s each, {each * (len(rows) - number) / 60:.0f} min left", flush=True)
        for future in waiting:
            journal.add(future.result())


def finish(images, journal):
    def check(rows):
        for row in rows:
            if file_sha256(images.preview_path(row["id"])) != row["sha256"]:
                raise ValueError(f"{row['id']}: the stored preview changed")

    return journal.finish(check, lambda rows: {"bytes": sum(row["bytes"] for row in rows)})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", required=True, help="development, training or the name of a trial set")
    parser.add_argument("--device", required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    images = common.ImageSet(common.FOLDER / args.set)
    journal = common.Journal(images.folder, "previews", identity(images), images.ids, args.part, args.parts)
    print(f"{len(journal.todo)} previews to make in this part", flush=True)

    def make():
        check_models()
        return Generator(args.device)

    run(images, make, journal)
    if args.device != "cpu" and torch.cuda.is_initialized():
        print(json.dumps({"peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                          "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)}))  # fmt: skip
    finish(images, journal)


if __name__ == "__main__":
    main()
