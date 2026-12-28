"""Reader version 2, data side: places, the sets of images, resumable journals and the readability rule. No model.

A SET is a folder of paths.OUTPUT/v2 ("development" or "training", v2_subset.py) with
    manifest.jsonl  one row per image: id, position, lq (128x128 PNG), lq_sha256, hq, seed, instances [{text, polygon,
                    short_side}], ...; in the fixed order of the set
    set.json        how the set was made, counts, the hash of manifest.jsonl; written last
and, from later steps (each complete as soon as its .json exists, which names the hash of its .jsonl):
    previews.jsonl / .json, preview/ID.png                    v2_previews.py
    readings_<input>.jsonl / .json for the two INPUTS         v2_readings.py
Unfinished work is in work/ and is continued by the same command.
"""

import contextlib
import fcntl
import functools
import hashlib
import io
import json
import os
from pathlib import Path

import paths  # first: it puts this tree on the path

import cv2
import numpy as np
from PIL import Image

import scoring
from scalesr.fingerprint import file_sha256
from scalesr.infer import resize_input

INPUTS = ("low_quality", "preview")
FOLDER = paths.OUTPUT / "v2"
SCRATCH = Path("/storage/pixeltair_phase2_tmp/reader_v2")
DEVELOPMENT, TRAINING = "development", "training"


def inside(path):
    """The path, which must lie below one of the two folders that version 2 may write to."""
    path = Path(path).resolve()
    if not any(folder.resolve() in path.parents for folder in (FOLDER, SCRATCH)):
        raise ValueError(f"{path} is not below {FOLDER} or {SCRATCH}")
    return path


def json_lines(path):
    # Not splitlines(): a reading may hold a character like U+2028, which JSON does not escape.
    return [json.loads(line) for line in Path(path).read_bytes().split(b"\n") if line.strip()]


def write_bytes(path, data):
    """Under its name only when complete."""
    path = inside(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}")
    with open(partial, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, path)


def write_json(path, value):
    write_bytes(path, (json.dumps(value, indent=1, ensure_ascii=False) + "\n").encode())


def write_lines(path, rows):
    write_bytes(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode())


def png(array):
    """The bytes of a lossless PNG, checked."""
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    data = buffer.getvalue()
    if not np.array_equal(decoded(data), array):
        raise ValueError("The PNG does not hold the pixels")
    return data


def decoded(data):
    with Image.open(io.BytesIO(data)) as image:
        return np.array(image.convert("RGB"))


def verified(path, sha256):
    """uint8 [H, W, 3] of a file with this hash."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{path} is not the recorded file")
    return decoded(data)


def code_sha256(*names):
    """{file: hash} of files of this folder and of the scalesr sources that make, crop, read and select."""
    files = [paths.HERE / name for name in names]
    files += [paths.TREE / "scalesr" / name for name in ("infer.py", "instances.py", "losses/ocr.py")]
    return {str(path.relative_to(paths.TREE)): file_sha256(path) for path in files}


# ---------------------------------------------------------------- the sets


class ImageSet:
    """A finished set; .rows in its fixed order."""

    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        if not (self.folder / "set.json").is_file():
            raise SystemExit(f"{self.folder} is no finished set: run v2_subset.py")
        self.record = json.loads((self.folder / "set.json").read_text())
        self.manifest_sha256 = file_sha256(self.folder / "manifest.jsonl")
        if self.manifest_sha256 != self.record["manifest_sha256"]:
            raise ValueError(f"{self.folder}/manifest.jsonl is not the recorded one")
        self.rows = json_lines(self.folder / "manifest.jsonl")
        self.ids = [row["id"] for row in self.rows]

    def product(self, name):
        """(record, {id: row}) of previews or readings_<input>, which must be complete and of this manifest."""
        if not (self.folder / f"{name}.json").is_file():
            raise SystemExit(f"{self.folder}: {name} is missing or not complete")
        record = json.loads((self.folder / f"{name}.json").read_text())
        if record["identity"]["manifest_sha256"] != self.manifest_sha256:
            raise ValueError(f"{name} belongs to another manifest")
        if file_sha256(self.folder / f"{name}.jsonl") != record["sha256"]:
            raise ValueError(f"{name}.jsonl is not the recorded one")
        rows = json_lines(self.folder / f"{name}.jsonl")
        if [row["id"] for row in rows] != self.ids:
            raise ValueError(f"{name} does not hold the images of the set")
        return record, {row["id"]: row for row in rows}

    def low_quality_path(self, row):
        return self.folder / row["lq"]  # an absolute path in the development set stays what it is

    def preview_path(self, name):
        return self.folder / "preview" / f"{name}.png"


def enlarged(small):
    """The 512x512 image of a 128x128 one: Lanczos (scalesr.infer.resize_input), as the evaluation and the generator do."""
    if small.shape != (128, 128, 3):
        raise ValueError(f"Expected 128x128, not {small.shape}")
    return resize_input(Image.fromarray(small))


def input_image(images, row, image_input, previews):
    """uint8 [512, 512, 3] that the reader is given; previews: {id: row} of previews.jsonl for the input preview."""
    if image_input == "low_quality":
        return enlarged(verified(images.low_quality_path(row), row["lq_sha256"]))
    if image_input != "preview":
        raise ValueError(f"Not an input: {image_input}")
    array = verified(images.preview_path(row["id"]), previews[row["id"]]["sha256"])
    if array.shape != (512, 512, 3):
        raise ValueError(f"{row['id']}: the preview is {array.shape}")
    return array


# ---------------------------------------------------------------- resumable work


class Journal:
    """The rows of a product as they are made, by one or several processes (part of parts), each with its own file.

    The same command goes on where it was stopped, also with another number of parts. The identity (inputs, weights,
    code) is fixed by the first process; another one is refused.
    """

    def __init__(self, folder, product, identity, ids, part=0, parts=1):
        if not 0 <= part < parts:
            raise ValueError(f"Not a part: {part} of {parts}")
        self.folder, self.product, self.identity, self.ids = inside(folder), product, plain(identity), list(ids)
        self.work = self.folder / "work"
        self.work.mkdir(parents=True, exist_ok=True)
        with self.locked():
            path = self.work / f"{product}.identity.json"
            if not path.exists():
                write_json(path, self.identity)
            old = json.loads(path.read_text())
            different = sorted(k for k in old.keys() | self.identity.keys() if old.get(k) != self.identity.get(k))
            if different:
                raise SystemExit(f"{self.folder}: {product} was begun with other {different}; move it away")
        self.path = self.work / f"{product}.part-{part}-of-{parts}.jsonl"
        self.handle = open(self.path, "ab+")
        try:
            fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{self.path} is being written by another process") from None
        self.handle.seek(0)
        data = self.handle.read()
        self.handle.truncate(data.rfind(b"\n") + 1)  # a line that was cut
        done = self.done()
        self.todo = [n for n, name in enumerate(self.ids) if n % parts == part and name not in done]

    @contextlib.contextmanager
    def locked(self):
        with open(self.work / f"{self.product}.lock", "a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def done(self):
        rows = {}
        for path in sorted(self.work.glob(f"{self.product}.part-*.jsonl")):
            for line in path.read_bytes().split(b"\n")[:-1]:  # what follows the last line break is incomplete
                row = json.loads(line)
                rows[row["id"]] = row
        return rows

    def add(self, row):
        self.handle.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
        self.handle.flush()

    def finish(self, check=None, describe=None):
        """Writes product.jsonl and product.json if every image is done. check(rows) raises if a product is damaged."""
        with self.locked():
            rows = self.done()
            missing = [name for name in self.ids if name not in rows]
            if missing:
                print(f"{self.product}: {len(missing)} of {len(self.ids)} images are left for other parts", flush=True)
                return None
            rows = [rows[name] for name in self.ids]
            if check:
                check(rows)
            path = self.folder / f"{self.product}.jsonl"
            write_lines(path, rows)
            record = {"identity": self.identity, "images": len(rows), "sha256": file_sha256(path)}
            write_json(self.folder / f"{self.product}.json", {**record, **(describe(rows) if describe else {})})
        print(f"{self.product}: complete, {len(rows)} images", flush=True)
        return record


def plain(value):
    return json.loads(json.dumps(value))


# ---------------------------------------------------------------- the readability rule


@functools.lru_cache(maxsize=1)
def official():
    """Phase-1's module with the text rule of the reader's scoring (scoring.py, rule "official")."""
    return paths.phase1("score_localized")


def reads(truth, found):
    """Whether a reading is the word, by the text rule "official" of the reader's scoring, applied as match_image does.

    Case does not matter. One punctuation mark of !?.:,*"()·[]/' at the start and/or the end of the TRUE word may be missing
    in the reading; an additional or another mark in the reading is wrong; inner punctuation counts. Non-ASCII characters
    are dropped from the reading but not from the true word: a true word with one is hardly ever read (see judgeable).
    Unlike the scorer, an empty reading reads nothing (the scorer would accept it for a word that is one such mark).
    """
    rule = official()
    found = rule.as_scored(rule.submitted(found))
    return bool(found) and rule.same_text(rule.unquoted(truth), found)


def judgeable(truth):
    """Whether reads() accepts any reading of this word. The reading must be ASCII; the rule compares upper case ("Straße" is
    read as "STRASSE") and lets an edge mark go ("SNC·" is read as "SNC"). Tried are the only strings it can accept."""
    whole = official().unquoted(truth).upper()
    return any(found.isascii() and reads(truth, found) for found in (whole, whole[1:], whole[:-1], whole[1:-1]))


def readable(truth, reading):
    """THE RULE of version 2: PARSeq or TrOCR reads the word's crop at the true polygon as the word."""
    return reads(truth, reading["parseq"]) or bool(reading["trocr_finished"] and reads(truth, reading["trocr"]))


def size_of(word):
    """The size bin as the scorer finds it, from the polygon: short_side in the manifest is rounded and only to be read."""
    return scoring.size_of(word["polygon"])[1]


def sizes():
    return scoring.conventions().STRATA


def one_opencv_thread():
    cv2.setNumThreads(1)
