"""Paths, conditions and small file rules shared by the evaluation module of Phase 2.

Standard library only and Python 3.8: it is imported in the ScaleSR, TESTR, ABCNet v2 and LPIPS environments.
The harness (scripts/eval) is the one of the tree this file lies in. Phase-1 modules are imported read-only
from ScaleSR-p1 and only if they are still the files that were reviewed (sha256 below).
"""
import sys

sys.dont_write_bytecode = True

import hashlib
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = Path(__file__).resolve().parents[3]
for _path in (TREE / "scripts/eval", TREE):  # the tree itself first: `scalesr` must be the one of this tree
    if str(_path) in sys.path:
        sys.path.remove(str(_path))
    sys.path.insert(0, str(_path))
import evalcommon as common  # noqa: E402

if common.REPO != TREE:
    raise RuntimeError("evalcommon was imported from %s, expected %s" % (common.REPO, TREE))

RUNS = Path("/work/pixeltair_runs")
PHASE1 = Path("/work/ScaleSR-p1")
PHASE1_FILES = {
    "scripts/phase1/ves_audit/official_matching.py": "e8c1a8a9e31f3289ee5982a2c754973b10a085aa79aad3c45f43c985229808ef",
    "scripts/phase1/ves_audit/read_crops.py": "f52967f5ec5d9b6134e3b99398fc2a047b8b06d62b9e5fe236ec4039d4a0964a",
    "scripts/phase1/ves_audit/layout.py": "418a7b842aae12d46608264fb189507d18a6c5e8247092160a750aca3512796d",
    "scripts/phase1/ves_audit/acceptance.py": "9c963e0b49d264500abd44d98267900f42283931c815aaa0e0d7a8169dbc64af",
    "scripts/phase1/common/recognizers.py": "c8490a8de82e2bcadc9085561ebbcb59c328551773fb72cef104da86d0304965",
    "scripts/phase1/native_reader/score_localized.py": "a96d25d73eca417e68b9a85133576239b8e916e448f99db815418887c962105a",
}
MANIFESTS = {
    "realtext": (RUNS / "manifests/realtext.jsonl", "realtext", None),
    "satext_lv1": (RUNS / "manifests/satext_test_lv1.jsonl", "satext", 1),
    "satext_lv2": (RUNS / "manifests/satext_test_lv2.jsonl", "satext", 2),
    "satext_lv3": (RUNS / "manifests/satext_test_lv3.jsonl", "satext", 3),
}
# The one cell of a condition folder. run_eval.py has a closed list of cell names; every condition is scored
# under this alias in an evaluation folder of its own.
CELL = "C4"
PARSEQ = TREE / "weights/parseq-bb5792a6.pt"
PARSEQ_SHA256 = "bb5792a68e367476abca029cbf8699abc805f3d3dc7e57aae45c8ec4f7b7cd00"

SIZE_EDGES = (16, 24, 32, 48)  # as in Phase 1 (osediff_eval/readout.py); intervals are closed on the left
STRATA = ("below 16 px", "16 to below 24 px", "24 to below 32 px", "32 to below 48 px", "48 px and above")
SPOTTERS = common.SPOTTERS
SPOTTER_NAMES = {"testr": "TESTR", "abcnetv2": "ABCNet v2"}


def stratum(side):
    return STRATA[sum(side >= edge for edge in SIZE_EDGES)]


def verify_phase1(names):
    for name in names:
        if common.sha256(PHASE1 / name) != PHASE1_FILES[name]:
            raise SystemExit("%s is not the reviewed Phase-1 file" % (PHASE1 / name))


def phase1_file(name):
    """A Phase-1 module by its file. The harness modules it imports are already loaded from this tree."""
    verify_phase1([name])
    spec = importlib.util.spec_from_file_location("phase1_" + Path(name).stem, str(PHASE1 / name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def phase1_package(name):
    """A module of the Phase-1 name space package `scripts.phase1`; `scalesr` stays that of this tree."""
    verify_phase1([n for n in PHASE1_FILES if "score_localized" not in n and "official_matching" not in n])
    if str(PHASE1) not in sys.path:
        sys.path.append(str(PHASE1))
    return importlib.import_module("scripts.phase1." + name)


def code_digest(*names):
    """The code a stage runs: the named files of this folder, this file, the harness, the crops and the selection
    of words in scalesr, and the Phase-1 modules."""
    files = {name: common.sha256(HERE / name) for name in set(names) | {"conventions.py"}}
    files.update({name: common.sha256(TREE / name) for name in ("scalesr/instances.py", "scalesr/losses/ocr.py")})
    return common.digest([files, common.code_digest(TREE / "scripts/eval"), PHASE1_FILES])


# ---------------------------------------------------------------- results: one file, written at once

def finished(path, inputs):
    """The result saved at `path`, or None if there is none. A result that was made from other inputs, or by
    other code, is refused: it is neither reused nor overwritten."""
    path = Path(path)
    if not path.exists():
        return None
    result = common.read_json(path)
    saved = result.get("inputs", {})
    different = sorted(key for key in set(saved) | set(inputs) if saved.get(key) != inputs.get(key))
    if different:
        raise SystemExit("%s was made from other inputs (%s): use a new output folder" % (path, ", ".join(different)))
    return result


def save(path, inputs, **content):
    path = Path(path)
    if path.exists():
        raise SystemExit("%s exists already" % path)
    common.write_json(path, dict(content, inputs=inputs))


# ---------------------------------------------------------------- images

def image_bytes(path, sha256):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise SystemExit("%s changed after it was verified" % path)
    return data


def rgb(data, name):
    """RGB uint8 array of a 512x512 image of any format, as read_crops.load_rgb decodes it (ScaleSR-p1
    scripts/phase1/ves_audit/read_crops.py, sha256 above); from bytes, so that they can be verified."""
    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        array = np.array(image.convert("RGB"))
    if array.shape != (common.IMAGE_SIZE, common.IMAGE_SIZE, 3):
        raise SystemExit("%s is %s, expected 512x512" % (name, array.shape))
    return array


# ---------------------------------------------------------------- the plan of one evaluation

class Plan:
    """OUTPUT/plan.json, written by the stage `prepare`: the set, the conditions, the hash of every image."""

    def __init__(self, output):
        self.output = Path(output).resolve()
        path = self.output / "plan.json"
        if not path.is_file():
            raise SystemExit("%s is missing: run the stage `prepare` first" % path)
        self.data = common.read_json(path)
        self.sha256 = common.sha256(path)
        manifest = Path(self.data["manifest"]).read_bytes()
        if hashlib.sha256(manifest).hexdigest() != self.data["manifest_sha256"]:
            raise SystemExit("%s changed after `prepare`" % self.data["manifest"])
        self.rows = common.parse_manifest(manifest, self.data["manifest"])
        self.ids = [row["id"] for row in self.rows]
        self.dataset, self.level = self.data["dataset"], self.data["level"]
        self.conditions, self.no_text = self.data["conditions"], self.data["no_text"]
        self.pairs = [tuple(pair) for pair in self.data["pairs"]]

    def hashes(self, name):
        return self.conditions[name]["image_sha256"]

    def digest(self, name):
        return common.digest(self.hashes(name))

    def image(self, name, image_id):
        path = Path(self.conditions[name]["images"]) / (image_id + ".png")
        return common.decode_image(image_bytes(path, self.hashes(name)[image_id]), str(path))

    def clean(self, row):
        return rgb(image_bytes(row["hq"], self.data["clean_sha256"][row["id"]]), row["hq"])

    def hints(self, name):
        """{id: [hint, ...]}; empty lists for a condition without hints."""
        entry = self.conditions[name]
        if entry["hints"] is None:
            return {image_id: [] for image_id in self.ids}
        data = Path(entry["hints"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["hints_sha256"]:
            raise SystemExit("%s changed after `prepare`" % entry["hints"])
        rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
        return {row["id"]: row["instances"] for row in rows}


def attempts(folder):
    """Folders attempt-1, attempt-2, ... An interrupted attempt is left behind and never reused."""
    folder = Path(folder)
    found = [p for p in folder.glob("attempt-*") if p.name[8:].isdigit()] if folder.is_dir() else []
    return sorted(found, key=lambda p: int(p.name[8:]))


def next_attempt(folder):
    found = attempts(folder)
    return Path(folder) / ("attempt-%d" % (int(found[-1].name[8:]) + 1 if found else 1))


def card_in_use(card):
    import subprocess

    used = subprocess.run(["nvidia-smi", "-i", str(card), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                          check=True, stdout=subprocess.PIPE, universal_newlines=True).stdout.strip()
    return int(used)


def require_free_card(card):
    used = card_in_use(card)
    if used > 1000:
        raise SystemExit("card %s is in use (%d MiB)" % (card, used))


def thread_limit():
    """The limit set by the launcher, else 8."""
    value = os.environ.get("OMP_NUM_THREADS", "")
    return int(value) if value.isdigit() and int(value) > 0 else 8
