"""First import of every program of this folder: where it may write, the Phase-1 evaluation code, the registry.

Images that another system restored are scored by the Phase-1 evaluation itself
(ScaleSR-p1/scripts/phase1/osediff_eval, "p1" below), imported read-only. This module changes four things of it, all
in this process only:
  * its writable folders and its result folder: RESULTS and SCRATCH below, both on /mnt/sde;
  * the starter of its child programs: outside_child.py, which is p1's child.py with the same folders;
  * its table of row names, to which the rows of registry.json are added;
  * finished Phase-1 stages may be read although nothing can be written there.
p1's code has to be the code that made the saved Phase-1 scores (PHASE1_CODE), or nothing starts.
Standard library and Python 3.8: it also runs in the environments of the two spotters.

RESULTS/<row>/<all_images | smoke_first_N_images>/<test set>/
    image_check.json                 what the check of the image folder found
    restorations/<row>/C0/<id>.png   links to the images (a JPEG is stored as a PNG with the same pixels)
    evaluations, words, crop_reads, image_quality       the Phase-1 stages
    tables/*.csv, complete.json      written last
"""
import sys

sys.dont_write_bytecode = True
if __name__ == "__main__":
    raise SystemExit("not a program: imported by the programs of this folder")

import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
PHASE1 = Path("/work/ScaleSR-p1/scripts/phase1/osediff_eval")
FULL_DISK = Path("/mnt/nvme1n1")
RESULTS_ROOT = Path("/storage/pixeltair_phase2_eval/outside_systems")
SCRATCH_ROOT = Path("/storage/pixeltair_phase2_tmp/outside_systems")
# The files of p1 that this path runs. They are older (27 Dec, 12:22 at the latest) than the first saved score of all images
# (27 Dec, 12:34). Not among them: restore.py, whose free-space limit was changed twice since, and check_stages.py.
PHASE1_FILES = ("child.py", "crop_reads.py", "image_quality.py", "official_words.py", "pinned_inputs.json", "readout.py",
                "score.py", "startup.py", "study.py", "summarize.py", "temporary.py")
PHASE1_CODE = {
    "osediff_eval_files": "e130c89ec34ab6f6730b478486410b232a3105943d0e81663fe8c6937efea836",
    # the harness, scorers, crops and recognizers, and unit_iqa.py: as recorded in every saved Phase-1 stage
    "reused": "1d117a2c8461bc7724844f6b2309089730a37c655cc7095f1bcccd919261475e",
    "unit_iqa": "16218b990add319758d41654bd8d7500a01f2ac81be66d594a966f7f1ba73bb3"}


def writable_folder(path):
    """`path`, if it is one of the two permitted places or below one, without any symbolic link on the way."""
    path = Path(os.path.abspath(str(path)))
    if path.resolve() != path:
        raise SystemExit("%s leads to %s: a symbolic link on the way" % (path, path.resolve()))
    if not any(root == path or root in path.parents for root in (RESULTS_ROOT, SCRATCH_ROOT)):
        raise SystemExit("%s is not below %s or %s" % (path, RESULTS_ROOT, SCRATCH_ROOT))
    there = path
    while not there.exists():
        there = there.parent
    if there.stat().st_dev == FULL_DISK.stat().st_dev:
        raise SystemExit("%s is on the disk of %s, which is full" % (path, FULL_DISK))
    return path


RESULTS = writable_folder(os.environ.get("OUTSIDE_RESULTS", RESULTS_ROOT))
SCRATCH = writable_folder(os.environ.get("OUTSIDE_SCRATCH", SCRATCH_ROOT))

sys.path.insert(0, str(PHASE1))
import temporary  # noqa: E402  p1; before startup, which copies these names

temporary.EVALUATION, temporary.SCRATCH, temporary.WRITABLE = RESULTS, SCRATCH, (RESULTS, SCRATCH)
import startup  # noqa: E402  p1: caches and temporary files go below SCRATCH from here on
import study  # noqa: E402  p1
from study import common  # noqa: E402

PHASE1_RESULTS = study.RUNS / "phase1/osediff_eval/results"
if Path(study.__file__).resolve().parent != PHASE1 or common.REPO != study.ROOT:
    raise SystemExit("the Phase-1 evaluation was imported from another place: %s, %s" % (study.__file__, common.REPO))
study.CHILD = HERE / "outside_child.py"
study.OUTPUT = RESULTS / "no_row_chosen"


def readable(path):
    """For study.finished, which only reads: a stage made here, or a finished one of Phase 1."""
    path = Path(os.path.abspath(str(path)))
    if path.resolve() == path and PHASE1_RESULTS in path.parents:
        return path
    return temporary.confined(path)


study.confined = readable

# ---------------------------------------------------------------- the registry

TEXT_GIVEN = ("none", "own reading", "ground-truth text", "automatic caption", "not established")
KINDS = ("outside", "parity")
FIELDS = {"title", "kind", "text_given", "text_form", "version", "origin", "images", "format", "side_files",
          "other_files_allowed"}
RESERVED = {"summaries", "our_rows_with_text", "no_row_chosen"}


def check_registry(rows):
    """The rows, if every entry says what a reader of the tables has to know."""
    titles = set()
    for name, entry in rows.items():
        def require(condition, message, name=name):
            if not condition:
                raise SystemExit("registry, row %r: %s" % (name, message))

        require(re.match(r"[a-z][a-z0-9_]*$", name) and name not in RESERVED, "not a row name")
        require(name not in PHASE1_ROWS, "is a row of Phase 1")
        require(set(entry) == FIELDS, "has other fields than %s: %s" % (sorted(FIELDS), sorted(set(entry) ^ FIELDS)))
        require(entry["kind"] in KINDS, "kind has to be one of %s" % (KINDS,))
        require(entry["text_given"] in TEXT_GIVEN, "text_given has to be one of %s" % (TEXT_GIVEN,))
        for key in ("title", "text_form", "version", "origin"):
            require(isinstance(entry[key], str) and entry[key].strip(), "%s is empty" % key)
        require(entry["title"] not in titles, "its title is used twice")
        titles.add(entry["title"])
        require(entry["format"] in ("PNG", "JPEG"), "format has to be PNG or JPEG")
        require(isinstance(entry["side_files"], list), "side_files is not a list")
        require(isinstance(entry["other_files_allowed"], bool), "other_files_allowed is not true or false")
        images = entry["images"]
        require(isinstance(images, dict) and images and set(images) <= set(study.TEST_SETS), "unknown or no test sets")
        for folder in images.values():
            require(os.path.isabs(folder) and os.path.normpath(folder) == folder, "%s is not a plain absolute path" % folder)
        require(len(set(images.values())) == len(images), "one folder for two test sets")
    return rows


PHASE1_ROWS = dict(study.ROWS)
REGISTRY = check_registry(common.read_json(HERE / "registry.json")["rows"])
study.ROWS.update({name: entry["title"] for name, entry in REGISTRY.items()})


def choose(row, test_set, limit=None):
    """(registry entry, scope) of one row on one test set; from here on the Phase-1 code writes into its folder."""
    entry = REGISTRY.get(row)
    if entry is None:
        raise SystemExit("%r is not a row of the registry: %s" % (row, ", ".join(REGISTRY)))
    if test_set not in study.TEST_SETS:
        raise SystemExit("%r is not a test set: %s" % (test_set, ", ".join(study.TEST_SETS)))
    if test_set not in entry["images"]:
        raise SystemExit("%s has no images of %s; it has %s" % (row, test_set, ", ".join(entry["images"])))
    study.OUTPUT = RESULTS / row
    return entry, study.Scope(test_set, limit)


def phase1_scope(test_set, limit=None):
    """The scope whose stages are the finished ones of Phase 1."""
    before, study.OUTPUT = study.OUTPUT, PHASE1_RESULTS
    try:
        return study.Scope(test_set, limit)
    finally:
        study.OUTPUT = before


def code():
    """What every record says about the code; refuses changed Phase-1 code."""
    found = study.code_sha256()
    del found["osediff_eval"]
    found["osediff_eval_files"] = common.digest({name: common.sha256(PHASE1 / name) for name in PHASE1_FILES})
    if found != PHASE1_CODE:
        raise SystemExit("the Phase-1 evaluation code is not the one that made the saved scores: %s" % sorted(
            key for key in PHASE1_CODE if found[key] != PHASE1_CODE[key]))
    info = TREE / "FROZEN_INFO.txt"
    return {"tree": str(TREE), "frozen": info.read_text().splitlines() if info.is_file() else None,
            "outside_systems": common.digest({p.name: common.sha256(p) for p in sorted(HERE.iterdir()) if p.is_file()}),
            "phase1": found}
