"""What the grounded word KV probe takes from outside its folder: frozen files, Phase-1 modules, digests.

Phase-1 modules are imported read-only by path. `scalesr`, scripts/eval and scripts/oracle_text.py always come from
the tree that this file lies in: they are imported first, and it is checked afterwards that nothing replaced them.
"""

import functools
import hashlib
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # before any Phase-1 import

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for folder in (ROOT / "scripts/eval", ROOT, HERE):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from scalesr.fingerprint import base_files, base_sha256, file_sha256  # noqa: E402

RUNS = Path("/work/pixeltair_runs")
READER_CODE = Path("/work/ScaleSR-p1/scripts/phase1/native_reader")
READER = RUNS / "phase1/native_reader"
HARD_STRINGS = READER / "hard_strings/native_low_quality"
CANDIDATES = HARD_STRINGS / "predicted.jsonl"
RAW = READER / "reading/low_quality/raw"
TRUTH = RUNS / "manifests/realtext.jsonl"
OUTPUT = RUNS / "phase2/track_a2/grounded_kv"
CELL = "C4"  # the folder name of bind visibility, as in scripts/oracle_text.py
IMAGES, CANDIDATES_USED = 847, 1216
PHASE1_MODULES = ("closure", "shared", "words", "protocol", "loader", "predicted_manifest", "low_quality_inputs")


# ---------------------------------------------------------------- files


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_atomic(path, data, partial=None):
    """A file that exists is complete. partial: the folder of the unfinished file (default: that of path)."""
    path = Path(path)
    temporary = Path(partial or path.parent) / f".{path.name}.partial"
    with open(temporary, "wb") as handle:
        handle.write(data if isinstance(data, bytes) else data.encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_json(path, value, partial=None, indent=2):
    write_atomic(path, json.dumps(value, ensure_ascii=False, indent=indent, allow_nan=False) + "\n", partial)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


# ---------------------------------------------------------------- code


@functools.lru_cache(maxsize=None)
def phase1_run():
    """run.json of Phase-1's hard-string cell: inputs, weights and the digest of every file it ran."""
    return read_json(HARD_STRINGS / "run.json")


@functools.lru_cache(maxsize=None)
def load_oracle():
    """scripts/oracle_text.py of this tree as a module."""
    spec = importlib.util.spec_from_file_location("oracle_text", ROOT / "scripts/oracle_text.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.lru_cache(maxsize=None)
def phase1():
    """{name: module} of the Phase-1 reader, whose files must be the ones that Phase-1's run recorded."""
    import evalcommon  # noqa: F401  of this tree: Phase-1's shared.py then finds these two loaded
    import preflight  # noqa: F401

    import scalesr.pipeline  # noqa: F401

    path = list(sys.path)
    sys.path.insert(0, str(READER_CODE))
    try:
        modules = {name: importlib.import_module(name) for name in PHASE1_MODULES}
    finally:
        sys.path[:] = path  # shared.py puts its own worktree first
    recorded = phase1_run()["stage_files"]
    for name, module in modules.items():
        file = Path(module.__file__).resolve()
        if file.parent != READER_CODE:
            raise ImportError(f"{name} was imported from {file}, not from {READER_CODE}")
        if file_sha256(file) != recorded[f"scripts/phase1/native_reader/{name}.py"]:
            raise ValueError(f"{file} is not the file that Phase-1 ran")
    check_tree()
    return modules


def check_tree():
    """scalesr, evalcommon and preflight are those of this tree."""
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] in ("scalesr", "evalcommon", "preflight") and getattr(module, "__file__", None):
            if ROOT not in Path(module.__file__).resolve().parents:
                raise ImportError(f"{name} comes from {module.__file__}, not from {ROOT}")


def phase1_files():
    """{path: sha256} of every imported Phase-1 file."""
    return {str(READER_CODE / f"{name}.py"): file_sha256(READER_CODE / f"{name}.py") for name in PHASE1_MODULES}


def check_restoration_code():
    """The files of this tree that restore are byte for byte the ones of Phase-1's hard-string cell.

    scalesr/losses is left out: no loss is computed here.
    """
    recorded = {
        name: value
        for name, value in phase1_run()["stage_files"].items()
        if (name.startswith("scalesr/") and not name.startswith("scalesr/losses/"))
        or name in ("scripts/oracle_text.py", "scripts/eval/evalcommon.py", "scripts/eval/preflight.py")
    }
    different = [name for name, value in recorded.items() if file_sha256(ROOT / name) != value]
    if different:
        raise ValueError(f"{ROOT} differs from the code of Phase-1's restorations: {different}")
    return recorded


def own_files():
    return {path.name: file_sha256(path) for path in sorted(HERE.glob("*.py"))}


# ---------------------------------------------------------------- inputs


def frozen_inputs():
    """{name: {"path", "sha256"}} of the frozen inputs, which must be the ones that Phase-1 recorded."""
    inputs = {name: dict(value) for name, value in phase1_run()["inputs"].items()}
    expected = {"truth": TRUTH, "predicted_manifest": CANDIDATES}
    for name, path in expected.items():
        if Path(inputs[name]["path"]) != path:
            raise ValueError(f"Phase-1 used {inputs[name]['path']} as {name}, not {path}")
    for name, value in inputs.items():
        if file_sha256(value["path"]) != value["sha256"]:
            raise ValueError(f"{value['path']} changed since Phase-1 used it")
    restored = read_json(HARD_STRINGS / "restored/run.json")
    for key, name in (("manifest_sha256", "predicted_manifest"), ("weights_sha256", "weights")):
        if restored[key] != inputs[name]["sha256"]:
            raise ValueError(f"The Phase-1 restorations were made with another {name}")
    if not (HARD_STRINGS / "restored/COMPLETE").is_file():
        raise ValueError("The Phase-1 restorations are unfinished")
    return inputs


def base_model():
    """(folder, digest expected) of the base model of Phase-1's restorations."""
    restored = read_json(HARD_STRINGS / "restored/run.json")
    return Path(restored["base_model"]), restored["base_model_sha256"]


def check_base_model():
    """Reads all 35 GB."""
    folder, expected = base_model()
    if base_sha256(folder) != expected:
        raise ValueError(f"{folder} is not the base model of Phase-1's restorations")
    return {"path": str(folder), "sha256": expected}


def file_states(paths):
    """To notice that a model file was exchanged between its digest and the end of a run."""
    states = {}
    for path in paths:
        state = Path(path).stat()
        states[str(path)] = [state.st_ino, state.st_size, state.st_mtime_ns]
    return states


def model_states():
    return file_states([phase1_run()["inputs"]["weights"]["path"], *base_files(base_model()[0])])


def load_records(ids):
    """{id: raw reading} of exactly these ids."""
    names = {path.stem for path in RAW.glob("*.json")}
    if names != set(ids):
        raise ValueError(f"{RAW} does not hold exactly the images of the manifest")
    records = {name: read_json(RAW / f"{name}.json") for name in ids}
    source = phase1_run()["source"]
    if hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest() != source["raw_answers_sha256"]:
        raise ValueError("The raw readings are not the ones that the candidates came from")
    return records


def load_tokenizer():
    from transformers import Qwen2TokenizerFast

    return Qwen2TokenizerFast.from_pretrained(base_model()[0], local_files_only=True)


# ---------------------------------------------------------------- identity of a run


def prepare():
    """Everything that a GPU program needs before the model: (inputs, identity). Reads 35 GB for the base model.

    inputs: rows (candidate file), records, candidates (with spans), report (of the spans), donors. The identity is
    what must be equal between the checks and the run, and between two starts of a run.
    """
    import donors
    import spans

    phase1()
    restoration = check_restoration_code()
    files, rows = frozen_inputs(), read_lines(CANDIDATES)
    records = load_records([row["id"] for row in rows])
    candidates, report = spans.extract(rows, records, load_tokenizer())
    spans.require_all(report)
    chosen = donors.recorded_donors(rows)
    identity = {
        "weights": files["weights"],
        "base_model": check_base_model(),
        "candidates": files["predicted_manifest"],
        "ground_truth": files["truth"],
        "raw_answers_sha256": phase1_run()["source"]["raw_answers_sha256"],
        "code_sha256": load_oracle().code_sha256(),
        "restoration_files": restoration,
        "phase1_files": phase1_files(),
        "grounded_kv_files": own_files(),
        "spans_sha256": digest(candidates),
        "donors_sha256": chosen["donors_sha256"],
        "protocol": phase1()["protocol"].description(),
    }
    inputs = {"rows": rows, "records": records, "candidates": candidates, "report": report, "donors": chosen}
    return inputs, identity
