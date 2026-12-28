"""Restore all 847 images for the arms of the grounded word KV probe, into CONDITION folders (spec 2.2 and 3).

    python run_arms.py --device cuda:0                           primary: four arms, span rule `quoted`
    python run_arms.py --device cuda:0 --span-rule word          secondary: the three grounded arms, *__word_span

<conditions>/<arm>/run.json      digests, settings of the arm, donor map
                  hints.jsonl    the candidate rows that the model was given (the bytes of the frozen file)
                  C4/<id>.png    restorations
                  records/<id>.json  per image: tokens and spans given, teacher-forcing agreement, digest of the PNG
                  summary.json   agreement (U2) over all images
                  COMPLETE       last
The model is loaded once. It starts only if the newest file in <track folder>/checks passed with the same digests.
An arm that was interrupted is continued by the same command if nothing changed, and refused otherwise; a finished
arm is left alone. text_only_kv must equal Phase-1's restorations pixel by pixel in every image, and so must every
image without candidates in every arm (U7): the run stops at the first difference.
"""

import argparse
import fcntl
import io
import json
from pathlib import Path

import arms
import frozen
from spans import RULES


class ArmFolder:
    """A CONDITION folder in the making. An image is done when its record exists: the PNG is written first."""

    def __init__(self, path, run, rows):
        self.path, self.rows, self.partial = Path(path), rows, Path(path) / ".partial"
        hints = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        self.finished = (self.path / "COMPLETE").is_file()
        if (self.path / "run.json").is_file():
            found = frozen.read_json(self.path / "run.json")
            different = [key for key in {**run, **found} if key != "checks" and found.get(key) != run.get(key)]
            if different:
                raise ValueError(f"{self.path} belongs to another run (different: {different}): move it away")
        elif self.finished or (self.path.exists() and any(p != self.partial for p in self.path.iterdir())):
            raise ValueError(f"{self.path} has files but no run.json: move it away")
        if self.finished:
            return
        for folder in (self.partial, self.path / frozen.CELL, self.path / "records"):
            folder.mkdir(parents=True, exist_ok=True)
        for leftover in self.partial.iterdir():
            leftover.unlink()
        if not (self.path / "run.json").is_file():
            frozen.write_json(self.path / "run.json", run, self.partial)
        frozen.write_atomic(self.path / "hints.jsonl", hints, self.partial)
        names = {row["id"] for row in rows}
        for folder, suffix in ((frozen.CELL, ".png"), ("records", ".json")):
            strange = [p.name for p in (self.path / folder).iterdir() if p.suffix != suffix or p.stem not in names]
            if strange:
                raise ValueError(f"{self.path / folder} has files that this run does not write: {strange[:5]}")

    def files(self, name):
        return self.path / frozen.CELL / f"{name}.png", self.path / "records" / f"{name}.json"

    def record(self, name):
        """The record of a finished image, whose PNG must be the recorded one; None if it is not done."""
        image, record = self.files(name)
        if not record.is_file():
            return None
        found = frozen.read_json(record)
        if found["id"] != name or frozen.file_sha256(image) != found["image_sha256"]:
            raise ValueError(f"{image} is not the image of its record: move {self.path} away")
        return found

    def store(self, name, image, record):
        path, buffer = self.files(name), io.BytesIO()
        image.save(buffer, format="PNG")
        frozen.write_atomic(path[0], buffer.getvalue(), self.partial)
        frozen.write_json(path[1], {**record, "image_sha256": frozen.file_sha256(path[0])}, self.partial, None)

    def finish(self, states):
        records = [self.record(row["id"]) for row in self.rows]
        images = {path.stem for path in (self.path / frozen.CELL).iterdir()}
        if None in records or images != {row["id"] for row in self.rows}:
            raise RuntimeError(f"{self.path} is not complete")
        if frozen.model_states() != states:
            raise ValueError(f"Model files changed during the run; {self.path} is not usable")
        summary = summarize(records)
        frozen.write_json(self.path / "summary.json", summary, self.partial)
        self.partial.rmdir()
        frozen.write_atomic(self.path / "COMPLETE", f"{len(self.rows)}\n")
        return summary


def summarize(records):
    readings = [record["reading"] for record in records if "reading" in record]
    totals = {key: sum(r[key] for r in readings) for key in ("positions", "agree", "agree_counting_ties")}
    return {
        "images": len(records),
        "images_with_candidates": sum(bool(record["instances"]) for record in records),
        "candidates": sum(len(record["instances"]) for record in records),
        "tokens_given": sum(record["tokens"] for record in records),
        "images_compared_with_phase1": sum(record["identical_to_phase1"] is True for record in records),
        # U2 over all images; null for text_only_kv, which has no answer sequence
        "teacher_forcing": {
            **totals,
            "share": totals["agree"] / totals["positions"],
            "share_counting_ties": totals["agree_counting_ties"] / totals["positions"],
            "images_below_99_percent": sum(r["agree"] < 0.99 * r["positions"] for r in readings),
        }
        if readings
        else None,
    }


def require_checks(folder, identity):
    """The newest checks file; it must have passed with the present files."""
    files = sorted(Path(folder).glob("checks_*.json"))
    if not files:
        raise ValueError(f"No checks in {folder}: run checks.py first")
    found = frozen.read_json(files[-1])
    different = [key for key in identity if found["identity"].get(key) != identity[key]]
    if different:
        raise ValueError(f"{files[-1]} was made with other files (different: {different}): run checks.py again")
    if not found["passed"]:
        raise ValueError(f"{files[-1]} did not pass")
    return {"path": str(files[-1]), "sha256": frozen.file_sha256(files[-1])}


def run_description(arm, args, identity, checks, donors, rows):
    """run.json: the fields of scripts/oracle_text.py's run.json, then what is special here."""
    return {
        "condition": arms.folder_name(arm, args.span_rule, args.position),
        "manifest": identity["candidates"]["path"],
        "manifest_sha256": identity["candidates"]["sha256"],
        "weights": identity["weights"]["path"],
        "weights_sha256": identity["weights"]["sha256"],
        "base_model": identity["base_model"]["path"],
        "base_model_sha256": identity["base_model"]["sha256"],
        "code_sha256": identity["code_sha256"],
        "seed": 0,
        "cells": [frozen.CELL],
        "images": len(rows),
        "arm": arm,
        "settings": {
            "span_rule": None if arm == arms.TEXT_ONLY else args.span_rule,
            "position": None if arm == arms.TEXT_ONLY else args.position,
            "image_of_the_reading": {
                arms.TEXT_ONLY: None,
                arms.BLANK: f"uniform grey {arms.reading.GREY}",
                arms.CORRECT: "the low-quality image itself",
                arms.WRONG: "the low-quality image of the donor",
            }[arm],
        },
        "identity": identity,
        "donors": donors if arm == arms.WRONG else None,
        "checks": checks,
    }


def run_arm(prober, arm, rows, folder, args, states):
    for number, row in enumerate(rows, 1):
        name = row["id"]
        if folder.record(name) is None:
            image, record = prober.run(arm, row, args.span_rule, args.position)
            compared = arm == arms.TEXT_ONLY or not row["instances"]
            if compared and not arms.same_pixels(image, arms.reference(name)):
                raise RuntimeError(f"U7: {arm} {name} differs from {arms.reference(name)}")
            folder.store(name, image, {**record, "identical_to_phase1": True if compared else None})
        if number % 50 == 0 or number == len(rows):
            print(f"{folder.path.name} {number}/{len(rows)}", flush=True)
    summary = folder.finish(states)
    print(folder.path.name, json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", required=True, help="cuda:N")
    parser.add_argument("--span-rule", choices=RULES, default="quoted")
    parser.add_argument("--position", choices=arms.POSITIONS, default="reindexed")
    parser.add_argument("--arms", nargs="+", choices=arms.ARMS, help="default: all that the settings allow")
    parser.add_argument("--limit", type=int, help="smoke: first N images, into conditions_smoke<N>")
    args = parser.parse_args()
    primary = args.span_rule == "quoted" and args.position == "reindexed"
    chosen = args.arms or (arms.ARMS if primary else arms.GROUNDED)
    names = [arms.folder_name(arm, args.span_rule, args.position) for arm in chosen]  # refuses a wrong combination
    if len(set(names)) != len(names) or (args.limit is not None and args.limit < 1):
        raise ValueError("--arms names an arm twice, or --limit is below 1")
    output = frozen.OUTPUT / ("conditions" if args.limit is None else f"conditions_smoke{args.limit}")
    output.mkdir(parents=True, exist_ok=True)
    with open(output / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # one run at a time; released when the process ends
        states = frozen.model_states()
        inputs, identity = frozen.prepare()
        checks = require_checks(frozen.OUTPUT / "checks", identity)
        rows = inputs["rows"][: args.limit]
        folders = {}
        for arm, name in zip(chosen, names):  # refuse before the model is loaded
            run = run_description(arm, args, identity, checks, inputs["donors"], rows)
            folders[arm] = ArmFolder(output / name, run, rows)
        if all(folder.finished for folder in folders.values()):
            print("every arm is finished", flush=True)
            return
        pipe, reader = arms.load_pipeline(identity["weights"]["path"], args.device, identity["base_model"]["path"])
        by_id = {row["id"]: row for row in inputs["rows"]}
        prober = arms.Prober(
            pipe, reader, by_id, inputs["records"], inputs["candidates"], inputs["donors"]["donors"]
        )
        for arm, folder in folders.items():
            if folder.finished:
                print(f"{folder.path.name} is finished", flush=True)
            else:
                run_arm(prober, arm, rows, folder, args, states)
        print(json.dumps(frozen.phase1()["loader"].memory(args.device)), flush=True)


if __name__ == "__main__":
    main()
