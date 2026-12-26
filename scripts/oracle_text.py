import argparse
import gc
import hashlib
import json
import random
import time
import unicodedata
from pathlib import Path

import torch
from PIL import Image

from scalesr.fingerprint import base_files, base_sha256, file_sha256, files_sha256
from scalesr.instances import select_instances, text_config
from scalesr.pipeline import ScaleSR

ROOT = Path(__file__).resolve().parents[1]
GRID = (16, 16)
BIND = {"mode": "branch", "slot": "think", "visibility": "bind", "position": False}
CELLS = {
    "C0": {"mode": "none"},
    "C1": {"mode": "global_seq", "slot": "user", "visibility": "all", "position": False},
    "C2": {**BIND, "visibility": "all"},
    "C3": {**BIND, "visibility": "focus"},
    "C4": BIND,
    "C5": BIND,
    "C6": {**BIND, "visibility": "all", "position": True},
    "C7": {**BIND, "position": True},
    "C4u": {**BIND, "slot": "user"},
}


def permute_texts(texts, rng):
    """A random permutation of texts that leaves as few positions as possible with their own string.

    Positions are grouped by string, groups and members in random order, and each takes the string
    found one largest group further on. That fixes max(0, 2 * largest - len(texts)) positions, the
    minimum: the others cannot supply more foreign strings to the largest group.
    """
    groups = {}
    for number, text in enumerate(texts):
        groups.setdefault(text, []).append(number)
    ordered = [groups[text] for text in sorted(groups)]
    rng.shuffle(ordered)
    for group in ordered:
        rng.shuffle(group)
    positions = [number for group in ordered for number in group]
    step = max(map(len, ordered))
    permuted = list(texts)
    for index, number in enumerate(positions):
        permuted[number] = texts[positions[(index + step) % len(positions)]]
    return permuted


def cell_instances(cell, instances, seed, image_id):
    """What a cell conditions on: (instances_used, shuffled, changed, fixed).

    Selection (text filter, polygon on the image, cap) comes first and is the same in all cells with
    text. C5 then permutes the strings of the selected instances, if two of them differ; changed and
    fixed count the instances that got another string and those that kept an equal one. Without a
    shuffle both are 0. Depends on the arguments only; the input is not modified.
    """
    config = text_config(CELLS[cell])
    if config["mode"] == "none":
        return [], False, 0, 0
    used = [item for item, _ in select_instances(instances, config, GRID)]
    texts = [item["text"] for item in used]
    if cell != "C5" or len(set(texts)) < 2:
        return used, False, 0, 0
    permuted = permute_texts(texts, random.Random(f"{seed}:{image_id}"))
    fixed = sum(a == b for a, b in zip(texts, permuted))
    used = [{**item, "text": text} for item, text in zip(used, permuted)]
    return used, True, len(texts) - fixed, fixed


def code_sha256():
    """Hash of the Python sources of the scalesr package and of this script."""
    paths = [*sorted((ROOT / "scalesr").rglob("*.py")), Path(__file__).resolve()]
    return files_sha256(ROOT, paths)


def file_states(args):
    """Size and times of the model files, to notice a change between the hashes and the last load."""
    states = {}
    for path in [Path(args.weights), *base_files(args.base_model)]:
        state = path.stat()
        states[str(path)] = (state.st_ino, state.st_size, state.st_mtime_ns)
    return states


def safe_name(name):
    """Whether ID.png and ID.json are files directly in the folder of a cell."""
    return (
        isinstance(name, str)
        and 0 < len(name.encode(errors="replace")) <= 200
        and name.isprintable()
        and name == name.strip()
        and not name.startswith(".")
        and not set(name) & set('/\\:*?"<>|')
    )


def read_manifest(data):
    rows = [json.loads(line) for line in data.decode().splitlines()]
    names = [row["id"] for row in rows]
    for name in names:
        if not safe_name(name):
            raise ValueError(f"The manifest id {name!r} is not a plain file name")
    # Some file systems ignore case or the Unicode form.
    if not names or len({unicodedata.normalize("NFKC", n).casefold() for n in names}) != len(names):
        raise ValueError("The manifest is empty or has ids that name the same file")
    return rows


def restore(pipe, image, instances):
    if pipe.device.type == "cuda":
        torch.cuda.synchronize(pipe.device)
    start = time.perf_counter()
    result = pipe(image, instances=instances)
    return result, time.perf_counter() - start


def run_row(pipe, cell, row, seed):
    """Restore one manifest row; returns the image and the record written next to it."""
    conditioner = pipe.model.conditioner
    used, shuffled, changed, fixed = cell_instances(cell, row["instances"], seed, row["id"])
    tokens = []
    if conditioner is not None:
        conditioned, tokens = conditioner.describe(used, GRID)
        if conditioned != used:
            raise ValueError(f"The model does not condition on all selected instances: {row['id']}")
    with Image.open(row["lq"]) as image:
        image = image.convert("RGB")
    result, seconds = restore(pipe, image, used or None)
    if result.size != (512, 512):
        raise ValueError(f"Expected a 512x512 output for {row['id']}: {result.size}")
    return result, {
        "id": row["id"],
        "cell": cell,
        "seconds": seconds,
        "shuffled": shuffled,
        "changed": changed,
        "fixed": fixed,
        "instances": used,
        "token_ids": tokens,
        "tokens": sum(map(len, tokens)),
        "text": conditioner.config if conditioner is not None else CELLS["C0"],
    }


def run_cell(args, cell, rows, run):
    output = Path(args.output) / cell
    output.mkdir()
    # Every option, so that none is taken from the text section of the weights.
    text = {**text_config(CELLS[cell]), "prompt_device": args.prompt_device}
    pipe = ScaleSR.from_pretrained(
        args.weights, device=args.device, base_model=args.base_model, text=text
    )
    for number, row in enumerate(rows, 1):
        image, record = run_row(pipe, cell, row, args.seed)
        image.save(output / f"{row['id']}.png")
        (output / f"{row['id']}.json").write_text(
            json.dumps({**record, "run": run}, ensure_ascii=False) + "\n"
        )
        print(f"{cell} [{number}/{len(rows)}] {row['id']}: {record['seconds']:.3f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Run cells of the text-conditioning oracle on a manifest, into a new folder"
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True, help="New or empty; images go to CELL/ID.png")
    parser.add_argument("--cells", required=True, nargs="+", choices=CELLS)
    parser.add_argument("--base-model", default="weights/SenseNova-U1.5-8B-MoT")
    parser.add_argument("--weights", default="weights/ScaleSR-LoRA/scalesr_v1.safetensors")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prompt-device", help="Device of the understanding branch")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the C5 shuffle")
    args = parser.parse_args()
    if len(set(args.cells)) != len(args.cells):
        raise ValueError("--cells names a cell twice")
    output = Path(args.output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"--output must be a new or empty folder: {output}")
    if not Path(args.base_model).is_dir() or not Path(args.weights).is_file():
        raise ValueError("--base-model must be a local folder and --weights a local file")
    manifest = Path(args.manifest).read_bytes()
    rows = read_manifest(manifest)
    states = file_states(args)
    run = {
        "manifest": str(Path(args.manifest).resolve()),
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "weights": str(Path(args.weights).resolve()),
        "weights_sha256": file_sha256(args.weights),
        "base_model": str(Path(args.base_model).resolve()),
        "base_model_sha256": base_sha256(args.base_model),
        "code_sha256": code_sha256(),
        "seed": args.seed,
        "cells": args.cells,
    }
    output.mkdir(parents=True, exist_ok=True)
    with open(output / "run.json", "x") as handle:
        handle.write(json.dumps(run, indent=2, ensure_ascii=False) + "\n")
    for cell in args.cells:
        run_cell(args, cell, rows, run)
        gc.collect()
        torch.cuda.empty_cache()
        if file_states(args) != states:
            raise ValueError(f"Model files changed during the run; {output} is not usable")
        (output / cell / "COMPLETE").write_text(f"{len(rows)}\n")
    (output / "COMPLETE").write_text(f"{len(rows)}\n")


if __name__ == "__main__":
    main()
