"""reader_eval: free decoding of development images with the original reader or a trained adapter, raw records and scores.

    python evaluate.py --output NEWDIR --device cuda:0 [--adapter .../adapter.safetensors] [--budget 768]
                       [--ids-file FILE | --limit N]

The rows are those of the development manifest (500), or the ones named in --ids-file (one id per line), or the first N.
Protocol: Phase 1's frozen one, with --budget new tokens (default: B of the data audit).
NEWDIR (refused if it exists): run.json (settings and hashes), raw.jsonl (one Phase-1 record per image), scores.json;
COMPLETE is written last, with the hashes of the three.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import paths  # first: it puts this tree on the path

import torch

import loading
import lora
import scoring
import train


def chosen_rows(manifest_rows, ids=None, limit=None):
    if ids is None:
        return manifest_rows[:limit]
    by_id = {row["id"]: row for row in manifest_rows}
    unknown = [name for name in ids if name not in by_id]
    if unknown or len(set(ids)) != len(ids) or not ids:
        raise SystemExit(f"The ids must be different ones of the development manifest: {unknown[:3]}")
    return [by_id[name] for name in ids]


def evaluate(reader, rows, images, budget, output, log=print):
    """Writes raw.jsonl and scores.json."""
    records, predictions = {}, {}
    with open(output / "raw.jsonl", "x", encoding="utf-8") as handle:
        for number, (row, image) in enumerate(zip(rows, images), 1):
            one, prediction = train.read_rows(reader, [row], [image], budget)
            records.update(one)
            predictions.update(prediction)
            handle.write(json.dumps({"id": row["id"], **one[row["id"]]}, ensure_ascii=False) + "\n")
            handle.flush()
            if number % 20 == 0 or number == len(rows):
                log(f"{number} of {len(rows)} images")
    scores = scoring.score(rows, predictions)
    train.write_json(output / "scores.json", scores)
    return records, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", required=True, help="cuda:N (or cpu)")
    parser.add_argument("--adapter", type=Path, help="adapter.safetensors of a checkpoint (default: original reader)")
    parser.add_argument("--budget", type=int, help="new tokens (default: B of the data audit)")
    rows_from = parser.add_mutually_exclusive_group()
    rows_from.add_argument("--ids-file", type=Path)
    rows_from.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit is at least 1")
    budget = args.budget or train.audited()
    output = train.prepare_output(args.output, False)
    torch.set_num_threads(train.THREADS)
    shared = paths.phase1("shared")
    ids = args.ids_file.read_text().split() if args.ids_file else None
    rows = chosen_rows(shared.read_rows(paths.DEV_MANIFEST), ids, args.limit)
    shared.require_development_rows(rows)
    low_quality = paths.phase1("low_quality_inputs").low_quality
    images = [low_quality(row["lq"]) for row in rows]
    adapter = None
    if args.adapter:
        adapter = {"path": str(args.adapter.resolve()), "sha256": train.file_sha256(args.adapter),
                   **lora.read_description(args.adapter)}  # fmt: skip
    identity = {**loading.identity(), "code": train.code_files()}
    output.mkdir(parents=True)
    reader = loading.load_reader(args.device)
    if args.adapter:
        lora.load(args.adapter, reader.model)
    run = {"adapter": adapter, "budget": budget, "images": len(rows), "ids": [row["id"] for row in rows],
           "started": time.strftime("%F %T"), "arguments": sys.argv[1:], "identity": identity}  # fmt: skip
    train.write_json(output / "run.json", run)
    _, scores = evaluate(reader, rows, images, budget, output)
    names = ("run.json", "raw.jsonl", "scores.json")
    train.write_json(output / "COMPLETE", {name: train.file_sha256(output / name) for name in names})
    table = scores["localized"]
    for size in ("all", scoring.BELOW_32):
        print(size, json.dumps({rule: table[size][rule] for rule in scoring.RULES}))
    print(json.dumps(scores["answers"]))


if __name__ == "__main__":
    sys.exit(main())
