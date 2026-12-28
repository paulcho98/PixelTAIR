"""The CONDITION folder: the restorations of one set by one weights file, and the words the model was given.

    <condition>/run.json      a JSON object. `weights_sha256`, if present, must agree between the conditions
                              of one evaluation. (For scripts/oracle_text.py this is its own run.json.)
    <condition>/C4/<id>.png   one 512x512 RGB PNG for every image of the set, no other PNG
    <condition>/hints.jsonl   one line per image of the set: {"id": ..., "instances": [{"text", "polygon"}, ...]}
                              in the order in which the model got them; [] for an image without hints. Other keys
                              of a line are ignored, so a manifest of scripts/oracle_text.py is a valid hints file.
                              Ground-truth-derived hints also have "instance_index", the index of the word in the
                              ground-truth manifest; then EVERY hint of the file has it.
                              These are the words the restoration was really conditioned on: a word that
                              select_instances would drop must not be here, and where C4/<id>.json, the record of
                              scripts/oracle_text.py, exists, its `instances` must be the same words.
    <condition>/COMPLETE      written last. If it holds a number, that is the number of images.

    python condition_folder.py --set realtext FOLDER [FOLDER ...]       checks folders, writes nothing
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import conditioning
import conventions
from conventions import CELL, common


class ConditionError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ConditionError(message)


def check_images(folder, ids):
    """{id: sha256} of the images; every one is decoded, and nothing else lies there."""
    try:
        common.check_prediction_folder(folder, ids)
        found = {}
        for image_id in ids:
            path = Path(folder) / (image_id + ".png")
            data = path.read_bytes()
            common.decode_image(data, str(path))
            found[image_id] = hashlib.sha256(data).hexdigest()
    except (ValueError, OSError) as error:
        raise ConditionError(str(error))
    return found


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parse_hints(path, rows):
    """({id: hints}, kind, sha256); kind is `ground_truth`, `reader` or `none` (no hint at all)."""
    data = Path(path).read_bytes()
    lines = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    require(all(isinstance(line, dict) and "id" in line and isinstance(line.get("instances"), list) for line in lines),
            "%s: every line needs `id` and the list `instances`" % path)
    hints = {line["id"]: line["instances"] for line in lines}
    require(len(hints) == len(lines), "%s has an id twice" % path)
    try:
        common.require_same_ids([row["id"] for row in rows], hints, "manifest", str(path))
    except ValueError as error:
        raise ConditionError(str(error))
    indexed = [("instance_index" in hint) for found in hints.values() for hint in found]
    require(all(indexed) or not any(indexed), "%s: some hints have an instance_index and others do not" % path)
    for row in rows:
        seen = set()
        for hint in hints[row["id"]]:
            where = "%s, %s" % (path, row["id"])
            require(isinstance(hint.get("text"), str) and hint["text"], "%s: a hint without text" % where)
            polygon = hint.get("polygon")
            require(isinstance(polygon, list) and len(polygon) >= 3 and all(
                isinstance(p, list) and len(p) == 2 and all(map(number, p)) for p in polygon),
                "%s: a hint without a polygon" % where)
            if "instance_index" in hint:
                index = hint["instance_index"]
                require(isinstance(index, int) and 0 <= index < len(row["instances"]) and index not in seen,
                        "%s: bad or repeated instance_index %r" % (where, index))
                require(polygon == row["instances"][index]["polygon"],
                        "%s: hint %d does not have the ground-truth polygon" % (where, index))
                seen.add(index)
        require(conditioning.selected(hints[row["id"]]) == list(range(len(hints[row["id"]]))),
                "%s, %s: a hint the model is not conditioned on (select_instances drops it)" % (path, row["id"]))
    kind = "none" if not indexed else "ground_truth" if indexed[0] else "reader"
    return hints, kind, hashlib.sha256(data).hexdigest()


def check_records(folder, hints):
    """The oracle runner writes what it conditioned on next to every image. Number of records compared."""
    compared = 0
    for image_id, given in hints.items():
        path = Path(folder) / (image_id + ".json")
        if path.is_file():
            used = common.read_json(path).get("instances")
            if used is not None:
                require([(i["text"], i["polygon"]) for i in used] == [(h["text"], h["polygon"]) for h in given],
                        "%s: the restoration was conditioned on other words than hints.jsonl says" % path)
                compared += 1
    return compared


def validate(folder, rows):
    """Checks the contract; returns the entry of the condition in plan.json."""
    folder = Path(folder).resolve()
    for name in ("run.json", "hints.jsonl", "COMPLETE"):
        require((folder / name).is_file(), "%s is missing" % (folder / name))
    text = (folder / "COMPLETE").read_text().strip()
    require(not text.isdigit() or int(text) == len(rows),
            "%s says %s images, the set has %d" % (folder / "COMPLETE", text, len(rows)))
    run = common.read_json(folder / "run.json")
    require(isinstance(run, dict), "%s is not a JSON object" % (folder / "run.json"))
    hints, kind, digest = parse_hints(folder / "hints.jsonl", rows)
    check_records(folder / CELL, hints)
    return {"images": str(folder / CELL), "image_sha256": check_images(folder / CELL, [row["id"] for row in rows]),
            "hints": str(folder / "hints.jsonl"), "hints_sha256": digest, "hint_kind": kind,
            "weights_sha256": run.get("weights_sha256"), "evaluation": None, "cell": CELL}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=conventions.MANIFESTS, required=True)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    path = conventions.MANIFESTS[args.set][0]
    rows = common.parse_manifest(path.read_bytes(), str(path))
    for folder in args.folders:
        entry = validate(folder, rows)
        print("%s: valid, %d images, hints: %s, weights %s" % (
            folder, len(rows), entry["hint_kind"], entry["weights_sha256"] or "not stated"))


if __name__ == "__main__":
    main()
