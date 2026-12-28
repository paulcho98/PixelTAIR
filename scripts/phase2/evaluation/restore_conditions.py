"""Restore one set with one weights file under every built condition (one GPU).

    python restore_conditions.py --set realtext --weights W.safetensors --output FOLDER --card N

One call of the unmodified scripts/oracle_text.py, cell C4, per condition of build_conditions.py. The runner
writes run.json, C4/ and COMPLETE; the result is checked with the harness's own preflight functions (weights,
base model, manifest, code, and every record: it was conditioned on exactly the given words), gets its
hints.jsonl, and only then the name FOLDER/<condition>. An interrupted restoration stays in
FOLDER/unfinished/<condition>/attempt-<n>, which nothing reads; the next run starts that condition again.
A finished condition is checked and kept.
"""
import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

import build_conditions
import condition_folder
import conditioning
import conventions
from conventions import CELL, TREE, common

import driver
import preflight


def check_restoration(folder, manifest, weights_sha256):
    """As predicted_manifest.verify_restorations of Phase 1, with the harness of this tree."""
    data = Path(manifest).read_bytes()
    rows, run = common.parse_manifest(data, str(manifest)), common.read_json(folder / "run.json")
    preflight.check_run(run, hashlib.sha256(data).hexdigest(), weights_sha256, preflight.RELEASED_BASE, [CELL])
    preflight.check_complete(folder, len(rows))
    preflight.check_complete(folder / CELL, len(rows))
    oracle = preflight.load_oracle()
    if run["code_sha256"] != oracle.code_sha256():
        raise SystemExit("%s was restored by other code" % folder)
    if preflight.expected_text(oracle, CELL) != conditioning.CONFIG or oracle.GRID != conditioning.GRID:
        raise SystemExit("cell C4 of the runner is not what conditioning.py selects for")
    for row in rows:
        preflight.check_record(common.read_json(folder / CELL / (row["id"] + ".json")), oracle, CELL, row, run)


def restore(condition, built, weights, weights_sha256, output, card):
    final, manifest, hints = output / condition, built / condition / "manifest.jsonl", built / condition / "hints.jsonl"
    if final.exists():
        check_restoration(final, manifest, weights_sha256)
        if (final / "hints.jsonl").read_bytes() != hints.read_bytes():
            raise SystemExit("%s has other hints than the built condition" % final)
        print("%s: restored before" % condition, flush=True)
        return
    attempt = conventions.next_attempt(output / "unfinished" / condition)
    attempt.parent.mkdir(parents=True, exist_ok=True)
    conventions.require_free_card(card)
    driver.call("main", [TREE / "scripts/oracle_text.py", "--manifest", manifest, "--output", attempt, "--cells", CELL,
                         "--weights", weights, "--device", "cuda:0"], card, PYTHONPATH=str(TREE))
    check_restoration(attempt, manifest, weights_sha256)
    shutil.copyfile(hints, attempt / "hints.jsonl")
    os.rename(attempt, final)
    print("%s: restored" % condition, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=conventions.MANIFESTS, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--card", required=True, help="nvidia-smi index")
    args = parser.parse_args()
    if not args.card.isdigit():
        raise SystemExit("--card must be an nvidia-smi index")
    built, output = build_conditions.OUTPUT / args.set, args.output.resolve()
    files, summary = build_conditions.build(args.set)
    if not (built / "summary.json").is_file() or common.read_json(built / "summary.json") != summary or any(
            (built / name).read_text(encoding="utf-8") != text for name, text in files.items()):
        raise SystemExit("%s is missing or not what build_conditions.py writes" % built)
    weights = args.weights.resolve()
    digest = common.sha256(weights)
    print("weights %s: %s" % (digest, weights), flush=True)
    rows = common.parse_manifest(conventions.MANIFESTS[args.set][0].read_bytes())
    for condition in summary["conditions"]:
        restore(condition, built, weights, digest, output, args.card)
        condition_folder.validate(output / condition, rows)
    print("conditions ready in %s: %s" % (output, ", ".join(summary["conditions"])))


if __name__ == "__main__":
    sys.exit(main())
