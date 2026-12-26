"""The identity of a training run: everything that may change what is trained, by content.

It is stored in every checkpoint. A resumed run has to have the same identity, except for the keys in
OPERATIONAL, which are left out of it. Any other key, also one added later, is compared.
"""

import json
from pathlib import Path

from omegaconf import OmegaConf

from scalesr.fingerprint import base_sha256, file_sha256, files_sha256, sizes_sha256

ROOT = Path(__file__).resolve().parents[1]
OPERATIONAL = (
    "paths.output_dir",
    "text.prompt_device",
    "data.num_workers",
    "data.persistent_workers",
    "data.pin_memory",
    "train.max_steps",
    "train.save_every",
    "train.distributed_timeout_seconds",
    "logging.wandb",
    "logging.project",
    "logging.entity",
    "logging.name",
    "logging.offline",
    "validation.every",
    "validation.images",
    "validation.weights",
    "validation.pictures",
    "validation.inputs",
    "validation.inputs_sha256",
)


def joined(*parts):
    """One mapping out of several; two values for one name would hide one of them."""
    result = {}
    for part in parts:
        twice = sorted(result.keys() & part.keys())
        if twice:
            raise ValueError(f"The configuration gives two values for {twice}")
        result.update(part)
    return result


def flatten(value, name=""):
    if not isinstance(value, dict) or not value:
        return {name: value}
    return joined(
        *(flatten(child, f"{name}.{part}" if name else str(part)) for part, child in value.items())
    )


def code_sha256():
    return files_sha256(ROOT, [*sorted((ROOT / "scalesr").rglob("*.py")), ROOT / "train.py"])


def input_contents(config, dataset):
    """What stands in for each configured path: the content behind it, wherever it is stored."""
    paths, ocr = config.paths, config.loss.ocr
    split = getattr(dataset, "split", {})
    convnext, init = paths.convnextv2_weights, config.train.init_weights
    return {
        "paths.base_model": base_sha256(paths.base_model),
        # Without a path timm downloads the file: there is nothing local to hash.
        "paths.convnextv2_weights": file_sha256(convnext) if convnext else "timm default",
        "paths.dinov3_weights": file_sha256(paths.dinov3_weights),
        "paths.train_data": {
            "images": sizes_sha256(dataset.paths),
            "annotations": split.get("annotations_sha256"),
        },
        "data.exclude_ids": {"retained_ids": split.get("ids_sha256")},
        "data.degradation": file_sha256(config.data.degradation),
        "loss.ocr.checkpoint": file_sha256(ocr.checkpoint) if ocr.ce > 0 or ocr.feat > 0 else "unused",
        "train.init_weights": file_sha256(init) if init else "scratch",
    }


def experiment(config, dataset):
    """Flat mapping from configuration key to effective value; paths are replaced by contents."""
    values = flatten(OmegaConf.to_container(config, resolve=True))
    contents = input_contents(config, dataset)
    kept = {k: v for k, v in values.items() if k not in OPERATIONAL and k not in contents}
    return joined(kept, flatten(contents), {"code": code_sha256()})


def check_resume(directory, stored, wanted):
    """Refuse to continue the checkpoint in directory as another experiment."""
    if "experiment" not in stored:
        raise ValueError(f"{directory} does not record its experiment and cannot be resumed")
    saved, absent = stored["experiment"], "(absent)"
    changed = [
        f"{name}: {saved.get(name, absent)} -> {wanted.get(name, absent)}"
        for name in sorted(saved.keys() | wanted.keys())
        if json.dumps(saved.get(name, absent)) != json.dumps(wanted.get(name, absent))
    ]
    if changed:
        raise ValueError(f"--resume with another configuration than {directory}: {'; '.join(changed)}")
