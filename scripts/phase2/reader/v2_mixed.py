"""The training set with two severities of degradation, and the mild version of the validation panel (CPU).

    python v2_mixed.py panel                       v2/development_mild: the diagnostic's 64 mild panel images, as a set
    python v2_mixed.py training [--workers 8]      v2/training_mixed_severity, from the finished set v2/training
                       [--source NAME --name NAME] other sets (trials)

TRAINING_MIXED_SEVERITY has the crops, the order, the words and the boxes of its source set. A coin per crop, the first byte
of sha256("SALT:coin:ID") below 128 (probability 0.5), decides:
    harsh   the stored input of the source set, copied after its digest was checked: the same bytes, the same seed
    mild    the clean crop degraded by the same code (scalesr.data.satext.degraded, one thread, the 128x128 image before the last
            resize) with the settings of the diagnostic's mild panel, diagnostic_panels.mild_settings(configs/degradation.yaml),
            imported and not copied; seed = first four bytes, big-endian, of sha256("SALT:mild:ID"), shifted right by one
The manifest says per crop: severity, seed, lq_sha256. The settings are stored as mild_degradation.yaml in the set.
Both sets are used like the others: v2_readings.py --set NAME, StoredData(folder=...), DevelopmentPanel(folder=...).
"""

import argparse
import hashlib
import json
import multiprocessing
import time
from pathlib import Path

import paths  # first: it puts this tree on the path

import torch
import yaml

import data as stream_data
import diagnostic_panels
import v2_common as common
import v2_subset
from scalesr.data.satext import read_image
from scalesr.fingerprint import file_sha256

SALT = "pixeltair-reader-v2-mixed-severity-20261228"
HARSH, MILD = SEVERITIES = ("harsh", "mild")
TRAINING, PANEL = "training_mixed_severity", "development_mild"
DIAGNOSTIC = paths.OUTPUT / "diagnostic_step3000"  # whose panels/mild is reused

_worker = {}


def digest(kind, name):
    return hashlib.sha256(f"{SALT}:{kind}:{name}".encode()).digest()


def severity(name):
    return MILD if digest("coin", name)[0] < 128 else HARSH


def mild_seed(name):
    return int.from_bytes(digest("mild", name)[:4], "big") >> 1


def mild_yaml():
    """The bytes of the settings file, as diagnostic_panels.build writes it."""
    settings = diagnostic_panels.mild_settings(yaml.safe_load(paths.DEGRADATION.read_text()))
    return yaml.safe_dump(settings, sort_keys=False).encode()


def start_worker(source, folder):
    from scalesr.data.degradation import Degradation

    _worker.update(split=v2_subset.builder(), mild=Degradation(Path(folder) / "mild_degradation.yaml"),
                   source=Path(source), folder=Path(folder))  # fmt: skip


def store(row):
    """Stores low_quality/ID.png of a row of the source set and returns its journal row."""
    name, drawn = row["id"], severity(row["id"])
    if drawn == HARSH:
        seed, encoded = row["seed"], (_worker["source"] / row["lq"]).read_bytes()
        if hashlib.sha256(encoded).hexdigest() != row["lq_sha256"]:
            raise ValueError(f"{name}: the input of the source set changed")
    else:
        seed = mild_seed(name)
        with stream_data.one_thread():
            _, small, _ = _worker["split"].low_quality(_worker["mild"], read_image(row["hq"]), seed)
        encoded = common.png(small)
    common.write_bytes(_worker["folder"] / "low_quality" / f"{name}.png", encoded)
    return {"id": name, "severity": drawn, "seed": seed, "lq_sha256": hashlib.sha256(encoded).hexdigest()}


def build_training(folder, source, workers=8):
    """source: the finished common.ImageSet of kind training."""
    folder = common.inside(folder)
    if source.record["definition"]["kind"] != "training" or folder == source.folder:
        raise ValueError(f"{source.folder} is not a training set to start from")
    if (folder / "set.json").exists():
        print(f"{folder} is finished")
        return common.ImageSet(folder)
    settings = mild_yaml()
    definition = {
        "kind": TRAINING, "source_set": str(source.folder), "source_manifest_sha256": source.manifest_sha256, "salt": SALT,
        "coin": "mild if the first byte of sha256('SALT:coin:ID') is below 128, else harsh",
        "harsh": "the stored input and seed of the source set, byte by byte",
        "mild_seed": "first four bytes, big-endian, of sha256('SALT:mild:ID'), shifted right by one",
        "mild_settings": yaml.safe_load(settings), "mild_settings_sha256": hashlib.sha256(settings).hexdigest(),
        "torch": torch.__version__,
        "code": {**common.code_sha256("v2_mixed.py", "v2_subset.py", "v2_common.py", "data.py", "diagnostic_panels.py"),
                 "build_dev_split.py": v2_subset.BUILDER_SHA256,
                 **{f"scalesr/data/{n}": file_sha256(paths.TREE / "scalesr/data" / n) for n in ("degradation.py", "degradations.py", "satext.py")}},
    }  # fmt: skip
    journal = common.Journal(folder, "low_quality_images", definition, source.ids)
    common.write_bytes(folder / "mild_degradation.yaml", settings)
    todo, start = [source.rows[n] for n in journal.todo], time.perf_counter()
    with multiprocessing.get_context("spawn").Pool(workers, start_worker, (str(source.folder), str(folder))) as pool:
        for number, row in enumerate(pool.imap_unordered(store, todo, chunksize=8), 1):
            journal.add(row)
            if number % 1000 == 0 or number == len(todo):
                print(f"{number} of {len(todo)} inputs, {number / (time.perf_counter() - start):.1f} per second", flush=True)
    rows = combined(source, journal.done())

    def check(_):
        for row in rows:
            if file_sha256(folder / row["lq"]) != row["lq_sha256"]:
                raise ValueError(f"{row['id']}: the stored input changed")

    journal.finish(check)
    parts = {name: [row for row in rows if row["severity"] == name] for name in SEVERITIES}
    counts = {name: {"images": len(part), "words": sum(len(row["instances"]) for row in part)} for name, part in parts.items()}
    return v2_subset.finish_set(folder, rows, definition, counts)


def combined(source, made):
    """The manifest rows: those of the source with the severity, and for the mild ones another seed and digest."""
    rows = []
    for row in source.rows:
        new = made[row["id"]]
        if new["severity"] != severity(row["id"]):
            raise ValueError(f"{row['id']}: not the severity of the coin")
        if new["severity"] == HARSH and (new["seed"], new["lq_sha256"]) != (row["seed"], row["lq_sha256"]):
            raise ValueError(f"{row['id']}: the harsh input is not that of the source set")
        mode = row["first_run_enlargement"] if new["severity"] == HARSH else None
        rows.append({**row, "severity": new["severity"], "seed": new["seed"], "lq_sha256": new["lq_sha256"], "first_run_enlargement": mode})
    return rows


def build_panel(folder, diagnostic=DIAGNOSTIC):
    """The 64 panel images in panel order with the diagnostic's mild inputs, used where they lie."""
    import panel

    folder = common.inside(folder)
    if (folder / "set.json").exists():
        print(f"{folder} is finished")
        return common.ImageSet(folder)
    record = json.loads((diagnostic / "panels/mild/panel.json").read_text())
    if record["settings"] != yaml.safe_load(mild_yaml()):
        raise ValueError("The diagnostic's mild panel was made with other settings")
    mild = diagnostic_panels.load(diagnostic, "mild", panel.panel_rows())  # checks ids, words, boxes and every file
    images = {item["id"]: item for item in record["images"]}
    rows = [{
        "id": row["id"], "position": n, "panel_position": n, "severity": MILD, "lq": row["lq"], "hq": row["hq"],
        "lq_sha256": images[row["id"]]["lq_128_sha256"], "seed": images[row["id"]]["seed"], "generator_saw_a_sibling": False,
        "instances": v2_subset.instance_rows(row["instances"]),
    } for n, row in enumerate(mild)]  # fmt: skip
    definition = {"kind": PANEL, "diagnostic_panel": str(diagnostic / "panels/mild"), "diagnostic_manifest_sha256": record["manifest_sha256"],
                  "mild_settings": record["settings"], "inputs": "the stored images of the diagnostic, not made again"}  # fmt: skip
    return v2_subset.finish_set(folder, rows, definition, {"panel_images": len(rows)})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("panel", "training"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--source", default=common.TRAINING)
    parser.add_argument("--name", default=TRAINING)
    args = parser.parse_args()
    if args.what == "panel":
        build_panel(common.FOLDER / PANEL)
        return
    if not 1 <= args.workers <= 8:
        parser.error("1 to 8 workers")
    if args.name in (common.DEVELOPMENT, common.TRAINING, PANEL) or not args.name.replace("_", "").isalnum():
        parser.error(f"not a name for a mixed set: {args.name}")
    build_training(common.FOLDER / args.name, common.ImageSet(common.FOLDER / args.source), args.workers)


if __name__ == "__main__":
    main()
