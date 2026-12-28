"""Two milder versions of the 64 development images of the panel, as files (CPU, one thread, no model).

    python diagnostic_panels.py --output DIR        writes DIR/panels/{mild,bicubic_only}/ (each refused if it exists)

The harsh panel (panel.py) is the development split of Phase 1: clean 512x512 SA-Text training crops, degraded by
scalesr.data.satext.degraded with configs/degradation.yaml and a recorded seed per image; the reader is given the 128x128
image before the last resize, enlarged to 512x512 (Lanczos, low_quality) and then to 1024x1024 (Lanczos, reader_scale 2).
Both new panels are 128x128 images of the same clean files and go through exactly that.

mild           the same degradation code; every range of configs/degradation.yaml that has a mild end is cut to its mildest
               quarter (MILD_QUARTER below); the low-pass (sinc) kernels, whose cutoff the code fixes and no setting can make
               mild, are off. Kernel families, resize and noise probabilities, and kernel shapes are unchanged. Exact end
               points are impossible: the code refuses a blur range without width.
bicubic_only   the clean image reduced x4 by PIL's bicubic filter (antialiased). No blur, noise or compression.

No definition of the SA-Text test levels exists on this machine (phase1/dev_split/README.md, caveat 3), so level 1 could
not be used. Before anything is written, all 64 harsh images are made again from the clean files and must be the recorded
ones pixel by pixel: that shows that clean files, code and settings are the panel's.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import statistics
import sys
from pathlib import Path

import paths  # first: it puts this tree on the path

import numpy as np
import torch
import yaml
from PIL import Image

import panel

PANELS = ("mild", "bicubic_only")
SALT = "pixeltair-reader-diagnostic-mild-20261228"
BUILDER = paths.PHASE1_TREE / "scripts/phase1/dev_split/build_dev_split.py"
BUILDER_SHA256 = "1a828ab9bd2f30f24a04f6fc3670db03815b2c4672806ce4e0c7ee36808232e4"  # split.json's script_sha256


def quarter(low, high, mild):
    """The quarter of a range next to its mild end ("low" or "high")."""
    width = (high - low) / 4
    return [low, low + width] if mild == "low" else [high - width, high]


def mild_settings(settings):
    """The settings of configs/degradation.yaml at the mild end. Resizing is mildest at factor 1, from either side."""
    mild = copy.deepcopy(settings)
    for key in ("noise_range", "poisson_scale_range", "noise_range2", "poisson_scale_range2"):
        mild[key] = quarter(*settings[key], "low")
    for key in ("jpeg_range", "jpeg_range2"):
        mild[key] = quarter(*settings[key], "high")
    for key in ("resize_range", "resize_range2"):
        low, high = settings[key]
        mild[key] = [quarter(low, 1, "high")[0], quarter(1, high, "low")[1]]
    kernels = mild["kernel_info"]
    for key in ("blur_sigma", "blur_sigma2"):
        kernels[key] = quarter(*settings["kernel_info"][key], "low")
    for key in ("sinc_prob", "sinc_prob2", "final_sinc_prob"):
        kernels[key] = 0.0
    return mild


def builder():
    """The reviewed script that made the development split, for its low_quality(): the image before the last resize."""
    if hashlib.sha256(BUILDER.read_bytes()).hexdigest() != BUILDER_SHA256:
        raise ValueError(f"{BUILDER} is not the script that made the development split")
    import scalesr.data.satext  # noqa: F401  of this tree, before the script puts its own first
    import scalesr.infer  # noqa: F401

    before, variables = list(sys.path), dict(os.environ)
    spec = importlib.util.spec_from_file_location("build_dev_split", BUILDER)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = before
        os.environ.clear()
        os.environ.update(variables)
    paths.check_tree()
    return module


def seed_of(image_id):
    return int.from_bytes(hashlib.sha256(f"{SALT}:{image_id}".encode()).digest()[:4], "big") >> 1


def psnr(first, second):
    error = np.square(np.asarray(first, np.float64) - np.asarray(second, np.float64)).mean()
    return float(10 * np.log10(255**2 / max(error, 1e-10)))


def closeness(rows):
    """Median PSNR of the 512x512 image that the reader is given against the clean one."""
    return statistics.median(psnr(panel.low_quality_image(row), panel.clean_image(row)) for row in rows)


def build(output, rows, log=print):
    folder = Path(output) / "panels"
    taken = [str(folder / name) for name in PANELS if (folder / name).exists()]
    if taken:
        raise SystemExit(f"{taken} exist: the panels are made once")
    torch.set_num_threads(1)
    split, shared = builder(), paths.phase1("shared")
    from scalesr.data.degradation import Degradation
    from scalesr.data.satext import read_image

    recorded = {item["id"]: item for item in map(json.loads, (paths.DEV_SPLIT / "images.jsonl").read_text().splitlines())}
    harsh = Degradation(paths.DEGRADATION)
    for row in rows:
        small = split.low_quality(harsh, read_image(row["hq"]), recorded[row["id"]]["seed"])[1]
        if not np.array_equal(small, np.asarray(Image.open(row["lq"]).convert("RGB"))):
            raise RuntimeError(f"{row['id']}: the recorded harsh image cannot be made again")
    log(f"{len(rows)} of {len(rows)} harsh images made again pixel by pixel from the clean files")
    settings = mild_settings(yaml.safe_load(paths.DEGRADATION.read_text()))
    folder.mkdir(parents=True, exist_ok=True)
    settings_file = folder / "mild_degradation.yaml"
    settings_file.write_text(yaml.safe_dump(settings, sort_keys=False))
    mild = Degradation(settings_file)

    def make(name, row):
        if name == "mild":
            return split.low_quality(mild, read_image(row["hq"]), seed_of(row["id"]))[1]
        return np.asarray(panel.clean_image(row).resize((128, 128), Image.Resampling.BICUBIC))

    common = {
        "source": "clean SA-Text training crops of the Phase-1 development split; no test image",
        "development_manifest_sha256": shared.file_sha256(paths.DEV_MANIFEST),
        "size": "128x128, enlarged by the reader's own path to 512x512 and 1024x1024 (Lanczos twice), as the harsh panel",
        "code": {str(path): shared.file_sha256(path) for path in
                 (Path(__file__).resolve(), BUILDER, paths.TREE / "scalesr/data/degradation.py", paths.TREE / "scalesr/data/degradations.py")},
        "torch": torch.__version__, "cpu_threads": torch.get_num_threads(),
        "median_psnr_of_the_harsh_panel": closeness(rows),
    }  # fmt: skip
    recipes = {
        "mild": {"degradation": "scalesr.data.satext.degraded", "settings": settings, "original_settings": str(paths.DEGRADATION),
                 "original_settings_sha256": shared.file_sha256(paths.DEGRADATION),
                 "seeds": f"first four bytes, big-endian, of sha256('{SALT}:ID'), shifted right by one"},
        "bicubic_only": {"degradation": "PIL Image.resize((128, 128), BICUBIC) of the clean 512x512 image; no random numbers"},
    }  # fmt: skip
    for name in PANELS:
        partial = folder / f".{name}.partial"
        (partial / "lq_128").mkdir(parents=True)
        new, images = [], []
        for row in rows:
            split.save_png(make(name, row), partial / "lq_128" / f"{row['id']}.png")
            new.append({**row, "lq": str(folder / name / "lq_128" / f"{row['id']}.png")})
            images.append({"id": row["id"], "seed": seed_of(row["id"]) if name == "mild" else None,
                           "lq_128_sha256": shared.file_sha256(partial / "lq_128" / f"{row['id']}.png"),
                           "hq_sha256": recorded[row["id"]]["hq_sha256"]})  # fmt: skip
        shared.write_rows(partial / "manifest.jsonl", new)
        partial.rename(folder / name)
        shared.write_json(folder / name / "panel.json", {**common, **recipes[name], "median_psnr": closeness(new),
                                                         "manifest_sha256": shared.file_sha256(folder / name / "manifest.jsonl"),
                                                         "images": images})  # fmt: skip
        log(f"{folder / name}: {len(new)} images")


BLANK = (128, 128, 128)


def image_of(name, row):
    """The 512x512 image that the reader is given (it enlarges every one to 1024x1024 itself). clean: the clean file as
    it is, never reduced; preview: the stored 512x512 restoration as it is; blank: uniform mid-grey."""
    if name == "preview":
        with Image.open(row["preview"]) as image:
            image = image.convert("RGB")
        if image.size != (512, 512):
            raise ValueError(f"{row['preview']} is {image.size}, expected 512x512")
        return image
    if name == "blank":
        return Image.new("RGB", (512, 512), BLANK)
    return panel.clean_image(row) if name == "clean" else panel.low_quality_image(row)


def load(output, name, rows):
    """The rows of a panel: those given (the harsh ones) with other low-quality files. Refuses any other difference."""
    if name in ("harsh", "clean", "blank"):
        return rows
    if name == "preview":
        return load_previews(rows)
    folder, shared = Path(output) / "panels" / name, paths.phase1("shared")
    if not (folder / "panel.json").is_file():
        raise SystemExit(f"{folder} is not there: run diagnostic_panels.py first")
    record, found = shared.evalcommon.read_json(folder / "panel.json"), shared.read_rows(folder / "manifest.jsonl")
    if shared.file_sha256(folder / "manifest.jsonl") != record["manifest_sha256"]:
        raise SystemExit(f"{folder}: the manifest has changed")
    if [{**row, "lq": None} for row in found] != [{**row, "lq": None} for row in rows]:
        raise SystemExit(f"{folder}: other images, words or boxes than the harsh panel")
    for row, image in zip(found, record["images"], strict=True):
        if row["id"] != image["id"] or shared.file_sha256(row["lq"]) != image["lq_128_sha256"]:
            raise SystemExit(f"{row['lq']} has changed")
    return found


PREVIEWS = paths.OUTPUT / "v2/development"
GENERATOR_SHA256 = "173c34371eee16b78f93e5274e33f2c5ce8f41cc66f7c28d5399f990f0b2bf40"  # partial_cond_gate, averaged, step 5,000


def load_previews(rows, folder=PREVIEWS):
    """The harsh rows with "preview", the restoration without text of that very low-quality image by partial_cond_gate, as
    v2_previews.py stored it. Every link is checked by digest: set, previews, generator, low-quality file, preview file."""
    digest, folder = paths.phase1("shared").file_sha256, Path(folder)

    def lines(name):
        return {row["id"]: row for row in map(json.loads, (folder / name).read_text(encoding="utf-8").split("\n")[:-1])}

    record, made = (json.loads((folder / name).read_text()) for name in ("set.json", "previews.json"))
    source = made["identity"]
    if not digest(folder / "manifest.jsonl") == record["manifest_sha256"] == source["manifest_sha256"]:
        raise SystemExit(f"{folder}: the previews are not those of the manifest")
    if digest(folder / "previews.jsonl") != made["sha256"]:
        raise SystemExit(f"{folder}/previews.jsonl is not the recorded one")
    if (source["weights_sha256"], source["cell"], source["instances"]) != (GENERATOR_SHA256, "C4", "none"):
        raise SystemExit(f"{folder}: the previews are not the restorations without text by partial_cond_gate, step 5,000")
    images, previews, found = lines("manifest.jsonl"), lines("previews.jsonl"), []
    for row in rows:
        name = row["id"]
        if name not in images or name not in previews:
            raise SystemExit(f"{name} has no preview")
        if images[name]["lq_sha256"] != digest(row["lq"]):
            raise SystemExit(f"{name}: the preview was made from another low-quality image")
        words = [{key: item[key] for key in ("text", "polygon")} for item in images[name]["instances"]]
        if words != [{key: item[key] for key in ("text", "polygon")} for item in row["instances"]]:
            raise SystemExit(f"{name}: other words or boxes than the harsh panel")
        path = folder / "preview" / f"{name}.png"
        if digest(path) != previews[name]["sha256"]:
            raise SystemExit(f"{path} has changed")
        found.append({**row, "preview": str(path)})
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if paths.OUTPUT.resolve() not in args.output.resolve().parents:
        parser.error(f"--output lies below {paths.OUTPUT}")
    build(args.output.resolve(), panel.panel_rows())


if __name__ == "__main__":
    main()
