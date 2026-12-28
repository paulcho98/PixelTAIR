"""Compare a finished run of restore_with_prompts.py with the saved Phase-1 restorations, pixel for pixel (CPU).

    python compare_with_saved.py --setting own_tags_only --test-set realtext [--limit 8]
        exit 0 only if every picture has the pixels of the saved one. No tolerance: the saved smoke and full runs of
        Phase 1 agree in every byte on the 16 pictures that they share.
    python compare_with_saved.py --setting ground_truth_sentence_then_tags --test-set realtext [--limit 8]
        exit 0 only if the run is whole, every prompt is the one of the prompt file, and the sentence changed at least one
        picture. Says how many pictures changed and by how much.

Exit 1: the comparison failed. Exit 2: there is no finished, unchanged run to compare.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import places
from PIL import Image
from places import read_json, read_lines, sha256


def unusable(message):
    print("CANNOT COMPARE: " + message)
    sys.exit(2)


def pixels(path):
    with Image.open(path) as image:
        if image.size != (512, 512) or image.mode != "RGB":
            unusable(f"{path} is {image.size}, {image.mode}")
        return np.asarray(image).astype(np.int16)


def finished(folder, setting, test_set, limit):
    """The lines of images.jsonl of a finished run whose files are those of complete.json."""
    if not (folder / "complete.json").is_file():
        unusable(f"{folder} has no complete.json")
    complete, run = read_json(folder / "complete.json"), read_json(folder / "run.json")
    _, log = places.saved_run(test_set)
    ids = [entry["id"] for entry in log][:limit]
    for record in (complete, run):
        if (record["setting"], record["test_set"], record["limit"], record["images"]) != (setting, test_set, limit, len(ids)):
            unusable(f"{folder} is another run")
        if record["prompt_file_sha256"] != places.prompts(test_set)[0]:
            unusable(f"{folder} was made with another prompt file")
    if set(complete["files"]) != {"run.json", "images.jsonl", *(f"images/{name}.png" for name in ids)}:
        unusable(f"{folder} does not hold the images of the test set")
    for name, digest in complete["files"].items():
        if sha256(folder / name) != digest:
            unusable(f"{folder}/{name} changed after the run")
    lines = read_lines(folder / "images.jsonl")
    if [line["id"] for line in lines] != ids:
        unusable(f"{folder}/images.jsonl has other images")
    return lines, log[:limit]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("--setting", choices=places.SETTINGS, required=True)
    parser.add_argument("--test-set", choices=places.MANIFESTS, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-root", type=Path, default=places.OUTPUT)
    args = parser.parse_args()
    folder = places.output_folder(args.output_root, args.setting, args.test_set, args.limit)
    lines, log = finished(folder, args.setting, args.test_set, args.limit)
    prompts = {line["id"]: line["prompt"] for line in places.prompts(args.test_set)[1]}
    saved, changed, wrong = places.saved_folder(args.test_set) / "images", [], []
    for line, entry in zip(lines, log):
        name = line["id"]
        if sha256(saved / f"{name}.png") != entry["output_sha256"]:
            unusable(f"the saved picture {name} is not the one of its record")
        expected = prompts[name] if args.setting == places.SENTENCE else entry["prompt"]
        if line["prompt"] != expected or line["lq_sha256"] != entry["lq_sha256"]:
            wrong.append(f"{name}: prompt or input is not the expected one")
        difference = np.abs(pixels(folder / "images" / f"{name}.png") - pixels(saved / f"{name}.png"))
        if difference.any():
            changed.append((name, int(difference.max()), float(difference.mean())))
            if line["prompt"] == entry["prompt"]:
                wrong.append(f"{name}: same prompt, other pixels (largest difference {difference.max()}, mean {difference.mean():.4f})")
    print(f"{args.setting}, {args.test_set}: {len(lines)} pictures, {len(changed)} differ from the saved ones")
    if changed:
        print(f"largest difference of a pixel value {max(c[1] for c in changed)} of 255; mean difference of the changed "
              f"pictures {sum(c[2] for c in changed) / len(changed):.3f}")
    if args.setting == places.SENTENCE and not changed:
        wrong.append("the sentence changed no picture: it did not reach the model")
    for message in wrong[:20]:
        print("WRONG: " + message)
    print("COMPARISON " + (f"FAILED ({len(wrong)})" if wrong else "PASSED"))
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
