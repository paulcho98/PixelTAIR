"""Does the reader-only model give the token ids that the full model gave in Phase 1? (one card, about 5 minutes)

    python parity.py --device cuda:0 --output NEWDIR

Reads the 60 low-quality development images of dev_scale_1227_011607 again at scale 2, made and checked as
dev_scale_selection.py made and checked them, and compares every generated token. Passed: all 60 are equal and the
loaded weights are those of the checkpoint. NEWDIR/parity.json holds the comparison, the inventory of the loaded model
and the memory; readings.jsonl the new raw records; first_logits.safetensors the logits of the first generated
position of every image, as computed (bfloat16). An output folder with a finished parity.json is not written again:
passed and of the same code, it counts as done; anything else is refused. Exit code 0 only if passed.
"""

import argparse
import json
import sys
from pathlib import Path

import loading
import numpy as np
import paths
import torch
from PIL import Image
from reading import observed, read_image

INPUT, SCALE, IMAGES = "low_quality", 2, 60
UNDERSTANDING_TENSORS = 553  # in the headers of the pinned checkpoint


def stored_readings():
    """[record] of Phase 1, in the order of the development manifest."""
    lines = (paths.STORED_READINGS / "raw.jsonl").read_text(encoding="utf-8").split("\n")
    records = [json.loads(line) for line in lines if line]
    chosen = [record for record in records if record["input"] == INPUT and record["scale"] == SCALE]
    if len(chosen) != IMAGES or len({record["id"] for record in chosen}) != IMAGES:
        raise ValueError(f"{paths.STORED_READINGS} does not hold {IMAGES} readings of {INPUT} at scale {SCALE}")
    return chosen


def development_rows(stored):
    """The manifest rows of the stored readings, with the checks that Phase 1 made before reading."""
    shared, protocol = paths.phase1("shared"), paths.phase1("protocol")
    run = shared.evalcommon.read_json(paths.STORED_READINGS / "run.json")
    if run["protocol"][f"scale {SCALE}"] != protocol.description(SCALE):
        raise ValueError("The stored readings were asked for with another prompt or other settings")
    if run["inputs"]["manifest"]["sha256"] != shared.file_sha256(paths.DEV_MANIFEST):
        raise ValueError("The stored readings were made from another manifest")
    rows = shared.read_rows(paths.DEV_MANIFEST, IMAGES)
    if [row["id"] for row in rows] != [record["id"] for record in stored]:
        raise ValueError("The stored readings are not those of the first images of the manifest")
    shared.require_development_rows(rows)
    return rows


def low_quality_image(row, folder=None):
    """The 512x512 input, equal to the one that Phase 1 saved next to its answers."""
    image = paths.phase1("low_quality_inputs").low_quality(row["lq"])
    with Image.open((folder or paths.STORED_READINGS / "images") / f"{row['id']}.{INPUT}.png") as saved:
        if not np.array_equal(np.asarray(image), np.asarray(saved.convert("RGB"))):
            raise ValueError(f"{row['id']}: the input is not the image that Phase 1 read")
    return image


def compare(stored, new):
    """One image: are the generated token ids the same, and where do they first differ?"""
    old, now = stored["token_ids"], new["token_ids"]
    first = next((k for k, (a, b) in enumerate(zip(old, now)) if a != b), min(len(old), len(now)))
    equal = old == now
    other = [key for key in ("answer", "finished", "prompt_tokens", "image_tokens", "image_size") if stored[key] != new[key]]
    return {
        "id": stored["id"],
        "equal": equal and not other,
        "first_difference": None if equal else first,
        "stored_token": None if equal or first >= len(old) else old[first],
        "new_token": None if equal or first >= len(now) else now[first],
        "stored_tokens": len(old),
        "new_tokens": len(now),
        "other_fields_that_differ": other,
    }


def verdict(comparisons, check, expected=IMAGES):
    differing = [entry["id"] for entry in comparisons if not entry["equal"]]
    return {
        "images": len(comparisons),
        "equal": len(comparisons) - len(differing),
        "differing": differing,
        "weights_equal_to_the_checkpoint": check["passed"],
        "passed": len(comparisons) == expected and not differing and check["passed"],
    }


def finished(path, identity):
    """Whether path is the result of a passed check of the same code and weights; raises for any other result."""
    if not path.exists():
        return False
    saved = json.loads(path.read_text())
    if not saved["verdict"]["passed"] or saved["identity"] != identity:
        raise SystemExit(f"{path} is of a failed check or of other code: move the folder away")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", required=True, help="cuda:N")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    shared = paths.phase1("shared")
    stored = stored_readings()
    rows = development_rows(stored)
    identity = loading.identity()
    result_file = args.output / "parity.json"
    if finished(result_file, identity):
        print(f"parity passed before: {result_file}")
        return 0
    args.output.mkdir(parents=True, exist_ok=True)
    reader = loading.load_reader(args.device)
    print(json.dumps(reader.inventory, indent=2), flush=True)
    check = loading.check_loaded(reader)
    if check["understanding_tensors"] != UNDERSTANDING_TENSORS:
        raise SystemExit(f"{check['understanding_tensors']} understanding tensors, not {UNDERSTANDING_TENSORS}")
    print(json.dumps(check, indent=2), flush=True)
    after_loading = loading.memory(args.device)
    drawn = read_image(reader, paths.phase1("loader").drawn_image())  # also warms up; no development image
    comparisons, logits = [], {}
    with open(args.output / "readings.jsonl", "w", encoding="utf-8") as lines:  # only an unfinished one is replaced
        for row, old in zip(rows, stored, strict=True):
            image = low_quality_image(row)
            with observed(reader) as seen:
                record = read_image(reader, image, reader_scale=SCALE)
            first = seen.pop("first_logits")
            logits[row["id"]] = first
            entry = compare(old, record)
            top = first.float().topk(5)
            entry["first_position"] = {
                "top_tokens": top.indices.tolist(), "top_logits": top.values.tolist(),
                "stored_token_is_the_top": top.indices[0].item() == old["token_ids"][0],
            }  # fmt: skip
            comparisons.append({**entry, "seconds": record["seconds"], **seen})
            lines.write(json.dumps({"id": row["id"], "input": INPUT, "scale": SCALE, **record}, ensure_ascii=False) + "\n")
            lines.flush()
            print(f"{row['id']}: {'equal' if entry['equal'] else 'DIFFERENT'}, {record['new_tokens']} tokens", flush=True)

    from safetensors.torch import save_file

    save_file(logits, args.output / "first_logits.safetensors")

    def peak(phase, key):
        return max((entry[phase][key] for entry in comparisons if phase in entry), default=None)

    result = {
        "verdict": verdict(comparisons, check),
        "stored_readings": {"path": str(paths.STORED_READINGS), "sha256": shared.file_sha256(paths.STORED_READINGS / "raw.jsonl")},
        "identity": identity,
        "inventory": reader.inventory,
        "check_of_the_loaded_model": check,
        "memory": {
            "after_loading": after_loading,
            "at_the_end": loading.memory(args.device),
            **{phase: {key: peak(phase, key) for key in ("peak_allocated_bytes", "peak_reserved_bytes")}
               for phase in ("prefill", "decoding")},
        },
        "drawn_image": drawn,
        "images": comparisons,
    }  # fmt: skip
    shared.write_json(result_file, result)
    print(json.dumps(result["verdict"], indent=2))
    return 0 if result["verdict"]["passed"] else 1


if __name__ == "__main__":
    torch.set_num_threads(4)
    sys.exit(main())
