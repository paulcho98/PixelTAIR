"""Shared definitions of the pixeltair evaluation harness.

Runs in every environment the harness touches (Python 3.8 in the TESTR env, 3.9 in the
ABCNet env, 3.10 in the ScaleSR env), so it only needs the standard library at import time.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import platform
import re
import zipfile
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TAIR_EVAL = Path("/work/TAIR_eval")
GT_DATA = TAIR_EVAL / "gt_data"
IMAGE_SIZE = 512

# `evaluator_name` is only used for the substring dispatch inside the official evaluators.
DATASETS = {
    "realtext": {
        "images": 847,
        "lq": "/mnt/nvme1n1/unit_dataset/real_text/LQ",
        "hq": "/mnt/nvme1n1/unit_dataset/real_text/HQ",
        "gt_zip": GT_DATA / "real_benchmark_oct/dataset_test.zip",
        "lexicon": GT_DATA / "real_benchmark_oct/real_benchmark_lexicon.txt",
        "pairs": GT_DATA / "real_benchmark_oct/real_benchmark_pair_list.txt",
        "evaluator_name": "pixeltair_eval_real_benchmark",
    },
    "satext": {
        "images": 1000,
        "lq": "/mnt/sdb/s20_ds1_text_restoration/tair_published/sa_text/test/LQ_lv{level}",
        "hq": "/mnt/sdb/s20_ds1_text_restoration/tair_published/sa_text/test/HQ",
        "gt_zip": GT_DATA / "samtext/dataset_test.zip",
        "lexicon": GT_DATA / "samtext/sam_text_test_lexicon.txt",
        "pairs": GT_DATA / "samtext/sam_text_test_pair_list.txt",
        "evaluator_name": "pixeltair_eval_samtext",
    },
}

LEVELS = {"realtext": (None,), "satext": (1, 2, 3)}  # degradation levels; spec section 5 uses 2
SPOTTERS = ("testr", "abcnetv2")
CELLS = ("C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C4u")
SHUFFLED_CELL = "C5"

# (effect, treated cell, reference cell): the effect is treated - reference (spec section 5).
EFFECTS = (
    ("text", "C1", "C0"),
    ("text", "C2", "C0"),
    ("focus", "C3", "C2"),
    ("binding", "C4", "C3"),
    ("position", "C6", "C2"),
    ("position", "C7", "C4"),
    ("slot", "C4u", "C4"),
)

SIZE_EDGES = (8, 12, 16, 24, 32, 48)
SIZE_BINS = ("<8", "8-12", "12-16", "16-24", "24-32", "32-48", "48+")


# ---------------------------------------------------------------- text rules

def passes_text_filter(text):
    """Conditioning filter of spec section 3: ASCII 32..126 and at most 25 characters."""
    return 0 < len(text) <= 25 and all(32 <= ord(c) <= 126 for c in text)


def normalize_text(text):
    """The one normalization rule of crop recognition, applied to readings and references:
    lower-case, then keep only ASCII letters and digits (case-insensitive, punctuation and
    spaces ignored). References that become empty (e.g. "&") cannot be scored under it."""
    return "".join(c for c in text.lower() if c.isascii() and c.isalnum())


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


# ---------------------------------------------------------------- geometry

def short_side(polygon):
    """Short side (px) of the minimum-area rotated rectangle around the polygon."""
    import cv2
    import numpy as np

    return float(min(cv2.minAreaRect(np.asarray(polygon, dtype=np.float32))[1]))


def size_bin(side):
    """Bins are closed on the left: 8 px falls in "8-12"."""
    return SIZE_BINS[sum(side >= edge for edge in SIZE_EDGES)]


# ---------------------------------------------------------------- files

def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_text(path, text):
    """Atomic: a file that exists is complete."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("%s.tmp%d" % (path.name, os.getpid()))
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def write_json(path, value, indent=None):
    # allow_nan=False: an undefined number must be stored as null, on purpose.
    write_text(path, json.dumps(value, ensure_ascii=False, indent=indent, allow_nan=False))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- manifest and ids

def parse_manifest(data, path="manifest"):
    """Rows of a manifest given as bytes."""
    rows = []
    for number, line in enumerate(data.decode("utf-8").split("\n"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        where = "%s line %d" % (path, number)
        if row["evaluator_filename"] != row["id"] + ".png":
            raise ValueError("%s: evaluator_filename %r is not <id>.png" % (where, row["evaluator_filename"]))
        for instance in row["instances"]:
            polygon = instance["polygon"]
            if not isinstance(instance["text"], str):
                raise ValueError("%s: instance text is not a string" % where)
            if len(polygon) < 3 or any(
                len(point) != 2 or not all(math.isfinite(v) for v in point) for point in polygon
            ):
                raise ValueError("%s: polygon is not a list of finite [x, y] points" % where)
        rows.append(row)
    if not rows:
        raise ValueError("%s is empty" % path)
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("%s contains duplicate ids" % path)
    return rows


def require_same_ids(expected, actual, expected_name, actual_name):
    expected, actual = set(expected), set(actual)
    if expected != actual:
        missing, extra = sorted(expected - actual), sorted(actual - expected)
        raise ValueError(
            "%s and %s have different ids: %d missing from %s (%s), %d only in %s (%s)" % (
                expected_name, actual_name,
                len(missing), actual_name, ", ".join(missing[:5]),
                len(extra), actual_name, ", ".join(extra[:5]),
            )
        )


def check_prediction_folder(folder, ids):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError("prediction folder %s does not exist" % folder)
    require_same_ids(ids, {path.stem for path in folder.glob("*.png")}, "manifest", str(folder))


def decode_image(data, name="image"):
    """RGB uint8 array of a 512x512 PNG given as bytes."""
    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG" or image.size != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError("%s is %s %s, expected a 512x512 PNG" % (name, image.format, image.size))
        return np.array(image.convert("RGB"))


def check_image_paths(rows, dataset, level):
    """The LQ path is the only thing that tells the SA-Text levels apart, so every row must
    point to the folder of the requested one."""
    if level not in LEVELS[dataset]:
        raise ValueError("%s: level %s, expected one of %s" % (dataset, level, LEVELS[dataset]))
    for row in rows:
        for key in ("lq", "hq"):
            expected = "%s/%s.jpg" % (DATASETS[dataset][key].format(level=level), row["id"])
            if row[key] != expected:
                raise ValueError("%s: %s is %s, expected %s" % (row["id"], key, row[key], expected))


# ---------------------------------------------------------------- evaluator ground truth

def read_gt_zip(path):
    """{id: [(points, text), ...]} from an evaluator ground-truth archive."""
    truth = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            match = re.match(r"(.+)\.txt$", name)
            if not match or "/" in name:
                raise ValueError("%s: unexpected entry %r" % (path, name))
            if match.group(1) in truth:
                raise ValueError("%s: duplicate entry %r" % (path, name))
            items = []
            for line in archive.read(name).decode("utf-8").split("\n"):
                if line.strip():
                    coordinates, text = line.strip().split(",####", 1)
                    values = [float(v) for v in coordinates.split(",")]
                    items.append((list(zip(values[::2], values[1::2])), text))
            truth[match.group(1)] = items
    return truth


def check_manifest_against_gt(rows, truth, tolerance=0.51):
    """The manifest instances must be the archive instances: same order, same strings, and the
    same vertices in the archive's (reversed) vertex order. The SA-Text archive is rounded to
    whole pixels, hence the tolerance per coordinate. Order matters: a crop is rectified from
    "top edge in reading order, then bottom edge in reverse"."""
    for row in rows:
        items = truth[row["id"]]
        if len(items) != len(row["instances"]):
            raise ValueError("%s: %d manifest instances, %d in the ground truth" % (
                row["id"], len(row["instances"]), len(items)))
        for index, (instance, (points, text)) in enumerate(zip(row["instances"], items)):
            where = "%s instance %d" % (row["id"], index)
            if instance["text"] != text:
                raise ValueError("%s: manifest text %r, ground-truth text %r" % (where, instance["text"], text))
            if len(instance["polygon"]) != len(points) or any(
                abs(a - b) > tolerance
                for p, q in zip(instance["polygon"], reversed(points)) for a, b in zip(p, q)
            ):
                raise ValueError("%s (%r): polygon is not the ground-truth polygon in reading order" % (where, text))


# ---------------------------------------------------------------- artifacts of one invocation

def write_artifact(path, run_id, stage, cell=None, spotter=None, **content):
    """Every file one stage hands to another says which invocation, stage, cell and spotter
    wrote it. Nothing is ever overwritten."""
    if Path(path).exists():
        raise FileExistsError("%s exists already" % path)
    label = {"run_id": run_id, "stage": stage, "cell": cell, "spotter": spotter}
    write_json(path, dict(content, artifact=label))


def read_artifact(path, run_id, stage, cell=None, spotter=None):
    value = read_json(path)
    label = value.get("artifact") if isinstance(value, dict) else None
    expected = {"run_id": run_id, "stage": stage, "cell": cell, "spotter": spotter}
    if not isinstance(label, dict) or set(label) != set(expected):
        raise ValueError("%s is not an artifact of this harness" % path)
    for key, wanted in expected.items():
        if label[key] != wanted:
            raise ValueError("%s: wrong %s %r, expected %r" % (path, key, label[key], wanted))
    return value


def code_digest(folder):
    """One digest over the Python sources and compiled extensions below a folder."""
    code = sorted(p for pattern in ("*.py", "*.so") for p in Path(folder).rglob(pattern))
    return digest([[str(p.relative_to(folder)), sha256(p)] for p in code])


def information(distributions, files=(), folders=()):
    """Versions and hashes for the report. No decision depends on them."""
    found = {"python": platform.python_version()}
    for name in distributions:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = "unknown"
    for path in files:
        found[str(path)] = sha256(path)
    for folder in folders:
        found["%s (code)" % folder] = code_digest(folder)
    return found


def provenance_warnings(data):
    """What makes this evaluation of oracle predictions unusual; empty for the normal case."""
    if data["run"] is None:
        return []
    warnings = []
    for key, name, option in (("weights", "ScaleSR-LoRA weights", "--weights-sha256"),
                              ("base_model", "SenseNova-U1.5-8B-MoT base model", "--base-model-sha256")):
        if not data[key]["released"]:
            warnings.append("NOT THE RELEASED %s: %s, accepted because of %s" % (name, data[key]["sha256"], option))
    if data["run"]["code_sha256"] != data["current_runner_code"]:
        warnings.append("PREDICTIONS WERE MADE BY OTHER RUNNER CODE: %s, the current code is %s" % (
            data["run"]["code_sha256"], data["current_runner_code"]))
    return warnings


class Experiment:
    """experiment.json: what preflight.py read and verified in this invocation.

    It holds the manifest rows themselves, the hash of every image and the strings C5 was
    given, so no stage reads the manifest or the oracle records again.
    """

    def __init__(self, path, run_id):
        self.run_id = run_id
        self.data = read_artifact(path, run_id, "preflight")
        self.dataset, self.level = self.data["dataset"], self.data["level"]
        self.smoke, self.run = self.data["smoke"], self.data["run"]
        self.rows, self.given = self.data["rows"], self.data["given"]
        self.external = self.run is None
        self.ids = [row["id"] for row in self.rows]

    def hashes(self, cell):
        if cell not in self.data["cells"]:
            raise ValueError("cell %s is not part of this evaluation" % cell)
        return self.data["cells"][cell]

    def image(self, cell, image_id):
        """Decoded from bytes that are verified to be those of the preflight."""
        expected = self.hashes(cell)[image_id]
        path = Path(self.data["predictions"]) / cell / (image_id + ".png")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("%s changed after the preflight" % path)
        return decode_image(data, path)


def add_stage_arguments(parser):
    parser.add_argument("--run-id", required=True, help="set by run_eval.py")
    parser.add_argument("--experiment", required=True, help="experiment.json of this invocation")
    parser.add_argument("--cell", choices=CELLS, required=True)
    parser.add_argument("--output", required=True)
