"""Paths of Track R and the Phase-1 reader modules, imported read-only and checked against what Phase 1 ran.

`scalesr` and scripts/eval always come from the tree that this file lies in (as in ../grounded_kv/frozen.py): they are
imported first, and it is checked afterwards that nothing replaced them. Importing this module costs nothing.
"""

import functools
import importlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # before any Phase-1 import

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
for _folder in (TREE / "scripts/eval", TREE, HERE):
    if str(_folder) in sys.path:
        sys.path.remove(str(_folder))
    sys.path.insert(0, str(_folder))

RUNS = Path("/work/pixeltair_runs")
PHASE1_TREE = Path("/work/ScaleSR-p1")
PHASE1_READER = PHASE1_TREE / "scripts/phase1/native_reader"
BASE_MODEL = TREE / "weights/SenseNova-U1.5-8B-MoT"
OUTPUT = Path("/storage/pixeltair_phase2_reader")
RECORDS = RUNS / "phase2/track_r"
TEMPORARY = Path("/storage/pixeltair_phase2_tmp/reader")

DEV_SPLIT = RUNS / "phase1/dev_split"
DEV_MANIFEST = DEV_SPLIT / "dev_manifest.jsonl"
DEV_MANIFEST_SHA256 = "b597266dae369478aafbc46494d6625bd26bb09319ec91c8126d2a47190abf5b"  # Phase 1 read this one
STORED_READINGS = RUNS / "phase1/native_reader/dev_scale_1227_011607"
TRAIN_DATA = Path("/mnt/sdb/text_restoration/tair_published/sa_text")
DEGRADATION = TREE / "configs/degradation.yaml"
EXCLUDE_IDS = DEV_SPLIT / "phase2_exclude_ids.txt"
EXCLUDE_SHA256 = "aa93c3020056944c77a8dfecb4a2e0d7d2ee72341b5ba18293462726817eedde"  # of the ids, not the file

# The run whose run.json holds the digest of every Phase-1 file as it ran last (reading, parsing and scoring).
PHASE1_RUN = RUNS / "phase1/native_reader/hard_strings/native_low_quality/run.json"


@functools.lru_cache(maxsize=None)
def phase1_record():
    prefix = "scripts/phase1/native_reader/"
    files = json.loads(PHASE1_RUN.read_text())["stage_files"]
    return {name[len(prefix) :]: digest for name, digest in files.items() if name.startswith(prefix)}


def phase1_hashes():
    """{file name: sha256} of the Phase-1 reader files, which must be the ones that Phase 1 ran."""
    from scalesr.fingerprint import file_sha256

    found = {name: file_sha256(PHASE1_READER / name) for name in phase1_record()}
    different = [name for name in found if found[name] != phase1_record()[name]]
    if different:
        raise ValueError(f"{PHASE1_READER} is not the code that Phase 1 ran: {different}")
    return found


@functools.lru_cache(maxsize=None)
def phase1(name):
    """A module of the Phase-1 reader: loader, protocol, words, shared, score_words, low_quality_inputs, ..."""
    phase1_hashes()
    # Of this tree: Phase-1's shared.py, which puts its own worktree first, then finds them loaded.
    import evalcommon  # noqa: F401
    import preflight  # noqa: F401
    import run_eval  # noqa: F401

    import scalesr.pipeline  # noqa: F401

    path = list(sys.path)
    sys.path.insert(0, str(PHASE1_READER))
    try:
        module = importlib.import_module(name)
    finally:
        sys.path[:] = path
    if f"{name}.py" not in phase1_record() or Path(module.__file__).resolve() != PHASE1_READER / f"{name}.py":
        raise ImportError(f"{name} is no recorded module of {PHASE1_READER}: {module.__file__}")
    check_tree()
    return module


def check_tree():
    """scalesr and the evaluation modules are those of this tree."""
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] in ("scalesr", "evalcommon", "preflight", "run_eval") and getattr(module, "__file__", None):
            if TREE not in Path(module.__file__).resolve().parents:
                raise ImportError(f"{name} comes from {module.__file__}, not from {TREE}")
