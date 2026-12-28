"""The two sets of images of reader version 2 (CPU).

    python v2_subset.py counts                     the id sets and their sizes; writes nothing
    python v2_subset.py development                the 500 development crops with their stored 128x128 inputs (seconds)
    python v2_subset.py training [--workers 8]     the fixed training subset with one stored degradation per crop
                       [--limit N --name NAME]     a trial: the first N crops in a set of another name

TRAINING. Candidates: crops of the reader's pool (phase2_exclude_ids.txt left out: the test images, the development images
and every crop of their sources), without the crops quarantined by labels.py, without the crops that the generator
partial_cond_gate was trained on (every id in its ocr_audit). Order: ascending sha256("SALT:order:ID"); the first
LIMIT are taken. --only-unseen-sources also leaves out crops whose source photo has another crop that the generator saw;
without it they are marked in the manifest (generator_saw_a_sibling).
Input: scalesr.data.satext.degraded with configs/degradation.yaml, one CPU thread, seed = data.lq_seed(123, 0, ID), the
seed of the first reader run (native_reader_lq_lora) for this crop in its epoch 0. Stored is the 128x128 image BEFORE the
degradation's last step, which enlarges it to 512x512 with a randomly drawn method: exactly what build_dev_split.py stored
as lq_128 for the development split, by that script's own function. It is enlarged with Lanczos when it is used
(v2_common.enlarged), as in every evaluation; the first reader run saw the random enlargement.
"""

import argparse
import hashlib
import importlib.util
import json
import multiprocessing
import os
import time
from pathlib import Path

import paths  # first: it puts this tree on the path

import numpy as np
import torch

import data as stream_data
import scoring
import v2_common as common
from scalesr.data.satext import ids_sha256, read_ids, read_image, source_image
from scalesr.fingerprint import file_sha256

SALT = "pixeltair-reader-v2-subset-20261228"
SEED = 123  # of the first reader run: train.SEED
LIMIT = 36000
GENERATOR = Path("/storage/pixeltair_phase2_train/partial_cond_gate")
SEEN = 80000
BUILDER = paths.PHASE1_TREE / "scripts/phase1/dev_split/build_dev_split.py"
BUILDER_SHA256 = "1a828ab9bd2f30f24a04f6fc3670db03815b2c4672806ce4e0c7ee36808232e4"  # script_sha256 of split.json


def seen_by_generator(run=GENERATOR, expected=SEEN):
    """The ids of all presentations in the training record of the generator (one line per micro-batch and rank)."""
    files = sorted((run / "ocr_audit").glob("rank-*.jsonl"))
    shown = [name for path in files for row in common.json_lines(path) for name in row["ids"]]
    if len(shown) != expected:
        raise ValueError(f"{run}: {len(shown)} presentations recorded, expected {expected}")
    return set(shown), {path.name: file_sha256(path) for path in files}


def fixed_order(ids):
    return sorted(ids, key=lambda name: hashlib.sha256(f"{SALT}:order:{name}".encode()).hexdigest())


def choose(reader_data, seen, development_sources, limit=LIMIT, only_unseen_sources=False):
    """(ids in the fixed order, counts). reader_data: data.ReaderData."""
    pool, quarantined = set(reader_data.dataset.ids), set(reader_data.quarantined)
    if not seen <= pool:
        raise ValueError(f"{len(seen - pool)} crops of the generator are not in the reader's pool")
    candidates = pool - quarantined - seen
    if any(source_image(name) in development_sources for name in pool):
        raise ValueError("The pool has crops of development sources")
    seen_sources = {source_image(name) for name in seen}
    siblings = {name for name in candidates if source_image(name) in seen_sources}
    ids = fixed_order(candidates - siblings if only_unseen_sources else candidates)[:limit]
    return ids, {
        "pool": len(pool), "quarantined": len(quarantined), "seen_by_the_generator": len(seen),
        "seen_and_quarantined": len(seen & quarantined), "candidates": len(candidates),
        "candidates_with_a_sibling_crop_seen_by_the_generator": len(siblings),
        "development_sources": len(development_sources), "pool_crops_of_development_sources": 0,
        "limit": limit, "only_unseen_sources": only_unseen_sources, "subset": len(ids),
        "subset_with_a_sibling_crop_seen_by_the_generator": len(siblings.intersection(ids)),
    }  # fmt: skip


def real_data():
    return stream_data.ReaderData(paths.TRAIN_DATA, paths.DEGRADATION, paths.EXCLUDE_IDS, paths.EXCLUDE_SHA256, SEED)


def development_sources():
    return set(read_ids(paths.DEV_SPLIT / "dev_sources.txt"))


def instance_rows(instances):
    """Polygons as the float32 numbers of the data set; JSON keeps them exactly."""
    rows = [(item["text"], np.asarray(item["polygon"], dtype=np.float32).reshape(-1, 2).tolist()) for item in instances]
    return [{"text": text, "polygon": polygon, "short_side": round(scoring.size_of(polygon)[0], 3)} for text, polygon in rows]


# ---------------------------------------------------------------- the stored degradation

_worker = {}


def builder():
    """The script that made the development split, for its low_quality(); scalesr stays that of this tree."""
    if file_sha256(BUILDER) != BUILDER_SHA256:
        raise ValueError(f"{BUILDER} is not the script that made the development split")
    import sys

    import scalesr.losses.ocr  # noqa: F401  before the script puts its own tree first

    before, variables = list(sys.path), dict(os.environ)
    spec = importlib.util.spec_from_file_location("build_dev_split", BUILDER)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = before
        os.environ.clear()
        os.environ.update(variables)
    paths.check_tree()
    return module


def start_worker(degradation, images, folder):
    from scalesr.data.degradation import Degradation

    _worker.update(split=builder(), degradation=Degradation(degradation), images=Path(images), folder=Path(folder))


def degrade(name):
    """Stores low_quality/ID.png and returns its journal row."""
    seed = stream_data.lq_seed(SEED, 0, name)
    with stream_data.one_thread():
        _, small, mode = _worker["split"].low_quality(
            _worker["degradation"], read_image(_worker["images"] / f"{name}.jpg"), seed)
    encoded = common.png(small)
    common.write_bytes(_worker["folder"] / "low_quality" / f"{name}.png", encoded)
    return {"id": name, "seed": seed, "first_run_enlargement": mode, "lq_sha256": hashlib.sha256(encoded).hexdigest()}


def build_training(folder, reader_data, seen, audit, sources, workers=8, limit=LIMIT, only_unseen_sources=False):
    folder = common.inside(folder)
    if (folder / "set.json").exists():
        print(f"{folder} is finished")
        return common.ImageSet(folder)
    ids, counts = choose(reader_data, seen, sources, limit, only_unseen_sources)
    print(json.dumps(counts, indent=1), flush=True)
    dataset = reader_data.dataset
    definition = {
        "kind": "training", "salt": SALT, "seed": SEED, "seed_rule": "data.lq_seed(123, 0, ID)", "ids_sha256": ids_sha256(ids),
        "only_unseen_sources": only_unseen_sources, "annotations_sha256": dataset.split["annotations_sha256"],
        "degradation_sha256": file_sha256(paths.DEGRADATION), "generator_audit_sha256": audit,
        "exclude_ids_sha256": reader_data.split["exclude_ids_sha256"], "torch": torch.__version__,
        "code": {**common.code_sha256("v2_subset.py", "v2_common.py", "data.py", "labels.py"), "build_dev_split.py": BUILDER_SHA256,
                 **{f"scalesr/data/{n}": file_sha256(paths.TREE / "scalesr/data" / n) for n in ("degradation.py", "degradations.py", "satext.py")}},
    }  # fmt: skip
    journal = common.Journal(folder, "low_quality_images", definition, ids)
    todo, start = [ids[n] for n in journal.todo], time.perf_counter()
    arguments = (str(paths.DEGRADATION), str(dataset.directory), str(folder))
    with multiprocessing.get_context("spawn").Pool(workers, start_worker, arguments) as pool:
        for number, row in enumerate(pool.imap_unordered(degrade, todo, chunksize=8), 1):
            journal.add(row)
            if number % 1000 == 0 or number == len(todo):
                rate = number / (time.perf_counter() - start)
                print(f"{number} of {len(todo)} inputs, {rate:.1f} per second", flush=True)

    def check(rows):
        for row in rows:
            if file_sha256(folder / "low_quality" / f"{row['id']}.png") != row["lq_sha256"]:
                raise ValueError(f"{row['id']}: the stored input changed")

    made, seen_sources = journal.done(), {source_image(name) for name in seen}
    journal.finish(check)
    place = {name: index for index, name in enumerate(dataset.ids)}
    rows = [{
        "id": name, "position": n, "lq": f"low_quality/{name}.png", "lq_sha256": made[name]["lq_sha256"],
        "seed": made[name]["seed"], "first_run_enlargement": made[name]["first_run_enlargement"],
        "hq": str(dataset.directory / f"{name}.jpg"), "generator_saw_a_sibling": source_image(name) in seen_sources,
        "instances": instance_rows(dataset.instances(place[name])),
    } for n, name in enumerate(ids)]  # fmt: skip
    return finish_set(folder, rows, definition, counts)


def finish_set(folder, rows, definition, counts):
    common.write_lines(folder / "manifest.jsonl", rows)
    words = [word for row in rows for word in row["instances"]]
    by_size = {size: sum(common.size_of(word) == size for word in words) for size in common.sizes()}
    common.write_json(folder / "set.json", {
        "manifest_sha256": file_sha256(folder / "manifest.jsonl"), "images": len(rows), "words": len(words),
        "words_by_size": by_size, "words_the_text_rule_cannot_judge": sum(not common.judgeable(w["text"]) for w in words),
        "counts": counts, "definition": definition})  # fmt: skip
    print(f"{folder}: {len(rows)} images, {len(words)} words {by_size}", flush=True)
    return common.ImageSet(folder)


# ---------------------------------------------------------------- development


def build_development(folder):
    """The rows of the development manifest, whose stored lq_128 images are used where they lie."""
    import panel

    folder = common.inside(folder)
    if (folder / "set.json").exists():
        print(f"{folder} is finished")
        return common.ImageSet(folder)
    shared = paths.phase1("shared")
    originals = shared.read_rows(paths.DEV_MANIFEST)
    shared.require_development_rows(originals)  # ids and the hashes of both images
    images = {item["id"]: item for item in common.json_lines(paths.DEV_SPLIT / "images.jsonl")}
    chosen = panel.panel_record()["ids"]
    rows = [{
        "id": row["id"], "position": n, "lq": row["lq"], "lq_sha256": images[row["id"]]["lq_128_sha256"],
        "seed": images[row["id"]]["seed"], "hq": row["hq"], "generator_saw_a_sibling": False,
        "panel_position": chosen.index(row["id"]) if row["id"] in chosen else None,
        "instances": instance_rows(row["instances"]),
    } for n, row in enumerate(originals)]  # fmt: skip
    folder.mkdir(parents=True, exist_ok=True)
    definition = {"kind": "development", "manifest": str(paths.DEV_MANIFEST), "development_manifest_sha256": paths.DEV_MANIFEST_SHA256,
                  "inputs": "the stored lq_128 images of phase1/dev_split, not made again"}  # fmt: skip
    return finish_set(folder, rows, definition, {"panel_images": len(chosen)})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("counts", common.DEVELOPMENT, common.TRAINING))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=LIMIT)
    parser.add_argument("--name", default=common.TRAINING)
    parser.add_argument("--only-unseen-sources", action="store_true")
    args = parser.parse_args()
    if args.what == common.DEVELOPMENT:
        build_development(common.FOLDER / common.DEVELOPMENT)
        return
    if not 1 <= args.workers <= 8 or args.limit < 1:
        parser.error("1 to 8 workers, a limit of at least 1")
    if args.name == common.DEVELOPMENT or not args.name.replace("_", "").isalnum():
        parser.error(f"not a name for a training set: {args.name}")
    if args.name == common.TRAINING and (args.limit != LIMIT):
        parser.error("a trial with --limit needs a --name of its own")
    seen, audit = seen_by_generator()
    reader_data, sources = real_data(), development_sources()
    if args.what == "counts":
        ids, counts = choose(reader_data, seen, sources, args.limit, args.only_unseen_sources)
        print(json.dumps({**counts, "ids_sha256": ids_sha256(ids)}, indent=1))
        return
    build_training(common.FOLDER / args.name, reader_data, seen, audit, sources, args.workers, args.limit, args.only_unseen_sources)


if __name__ == "__main__":
    main()
