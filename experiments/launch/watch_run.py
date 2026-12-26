#!/usr/bin/env python3
"""A readable view of a training run, from its record. Reads only; training is not touched.

    python3 watch_run.py bind_ocr_loss          # refreshes every 15 s, Ctrl-C to leave
    python3 watch_run.py bind_ocr_loss --once   # print once

Reads train/<run>/metrics.jsonl (one line per optimizer step or validation), config.yaml,
wandb_run.json and upload.log. Standard library only.
"""

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "train"
LOSSES = (
    ("generator_total", "generator total"),
    ("perceptual", "perceptual"),
    ("adversarial", "adversarial"),
    ("low_l1", "low-res L1"),
    ("ves", "ves"),
    ("ocr_ce", "OCR cross-entropy"),
    ("ocr_feat", "OCR feature"),
    ("discriminator_total", "discriminator total"),
)
CONDITIONS = (
    ("ema_weights/no_text", "averaged weights, no text"),
    ("ema_weights/with_text", "averaged weights, with text"),
    ("trained_weights/no_text", "trained weights, no text"),
    ("trained_weights/with_text", "trained weights, with text"),
)


def rows_of(path):
    """Training rows and validation rows of the training that is going on now, by step."""
    steps, validations = {}, {}
    for line in path.read_bytes().split(b"\n"):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        if "resumed_from" in row:  # what came after that checkpoint belongs to a stopped attempt
            steps = {s: r for s, r in steps.items() if s <= row["resumed_from"]}
            validations = {s: r for s, r in validations.items() if s <= row["resumed_from"]}
        elif "validation/seconds" in row:
            validations[row["step"]] = row
        elif "step" in row:
            steps[row["step"]] = row
    return steps, validations


def setting(text, name, default):
    found = re.search(rf"^\s+{name}:\s*(\d+)\s*$", text, re.M)
    return int(found.group(1)) if found else default


def duration(seconds):
    minutes = int(seconds // 60)
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


def percent(value):
    return f"{100 * value:5.1f} %"


def view(run):
    folder = ROOT / run
    record = folder / "metrics.jsonl"
    if not record.is_file():
        return f"{run}: no record yet in {folder} (the first line appears after the step-0 validation)"
    steps, validations = rows_of(record)
    config = (folder / "config.yaml").read_text() if (folder / "config.yaml").is_file() else ""
    total = setting(config, "max_steps", 5000)
    save = setting(config, "save_every", 1000)
    every = setting(config, "every", 250)
    out = []
    step = max(steps) if steps else 0
    recent = [steps[s] for s in sorted(steps)[-50:]]
    if recent:
        pace = statistics.median(r["speed/seconds_per_step"] for r in recent)
        last = steps[step]
        check = statistics.median(v["validation/seconds"] for v in validations.values()) if validations else 0
        due = [s for s in range(step + 1, total + 1) if s % every == 0 or s == total] if every else []
        left = (total - step) * pace + len(due) * check
        done = time.strftime("%a %H:%M", time.localtime(time.time() + left))
        out.append(
            f"{run}    step {step:,} of {total:,} ({100 * step / total:.1f} %)    {pace:.1f} s per step"
            f"    {last['speed/images_per_second']:.2f} images per second"
        )
        out.append(f"about {duration(left)} left, done around {done}" if step < total else "finished")
        notes = []
        if due and step < total:
            notes.append(f"next validation at step {due[0]:,} (in about {duration((due[0] - step) * pace)})")
        if step < total:
            following = min(total, (step // save + 1) * save)
            notes.append(f"next checkpoint at step {following:,} (in about {duration((following - step) * pace)})")
        out.append(", ".join(notes))
        out.append("")
        out.append(f"training losses: mean of the last {len(recent)} steps, the last step in brackets")
        parts = []
        for name, label in LOSSES:
            values = [r[f"train/{name}"] for r in recent if f"train/{name}" in r]
            if values:
                parts.append(f"{label} {statistics.mean(values):.3g} ({last.get(f'train/{name}', float('nan')):.3g})")
        for start in range(0, len(parts), 4):
            out.append("  " + "    ".join(parts[start : start + 4]))
        memory = [f"{value:.1f}" for key, value in sorted(last.items()) if key.endswith("allocated_gib")]
        out.append(f"  learning rate {last['train/learning_rate']:.3g}    memory in use {' / '.join(memory)} GB")
    else:
        out.append(f"{run}    no training step yet (of {total:,})")
    if validations:
        first = next(iter(validations.values()))
        present = [(key, label) for key, label in CONDITIONS if f"validation/{key}/word_accuracy" in first]
        out.append("")
        out.append("validation on the 152 held-out crops: words read exactly by the recognizer (character error rate)")
        reference = (
            f"  for reference    low-quality input {percent(first['validation/input/word_accuracy'])}"
            f"    ground truth {percent(first['validation/ground_truth/word_accuracy'])}"
        )
        out.append(reference)
        out.append("  " + f"{'step':>6}" + "".join(f"{label:>32}" for _, label in present) + f"{'PSNR':>9}")
        for number in sorted(validations):
            row = validations[number]
            cells = "".join(
                f"{percent(row[f'validation/{key}/word_accuracy']) + ' (' + percent(row[f'validation/{key}/character_error_rate']).strip() + ')':>32}"
                for key, _ in present
            )
            out.append("  " + f"{number:>6,}" + cells + f"{row[f'validation/{present[-1][0]}/psnr']:>9.2f}")
    out.append("")
    try:
        target = json.loads((folder / "wandb_run.json").read_text())
        out.append(f"W&B: https://wandb.ai/{target['entity']}/{target['project']}/runs/{target['id']}")
        lines = [l for l in (folder / "upload.log").read_text(errors="replace").splitlines() if l and not l.startswith("wandb:")]
        state = lines[-1] if lines else "no line yet"
        trouble = any(word in state for word in ("refused", "failed", "given up"))
        out.append(("UPLOAD PROBLEM: " if trouble else "upload: ") + state)
    except (OSError, ValueError, KeyError):
        out.append("W&B: no run file")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description="A readable view of a training run, from its record.")
    parser.add_argument("run", help="no_text, no_text_ocr_loss, bind, bind_ocr_loss, sentence or sentence_ocr_loss")
    parser.add_argument("--once", action="store_true", help="print once instead of refreshing")
    parser.add_argument("--seconds", type=float, default=15, help="between refreshes")
    args = parser.parse_args()
    if args.once:
        print(view(args.run))
        return
    try:
        while True:
            text = view(args.run)
            sys.stdout.write("\033[2J\033[H" + text + f"\n\n{time.strftime('%H:%M:%S')}  (Ctrl-C leaves this view; training is not affected)\n")
            sys.stdout.flush()
            time.sleep(args.seconds)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
