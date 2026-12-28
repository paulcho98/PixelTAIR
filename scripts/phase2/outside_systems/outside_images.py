"""The check of a folder of restored images, and the folder that is scored (CPU).

Accepted is only: one file <id>.png (or <id>.jpg, if the registry says JPEG) for every image of the test set, 8-bit
RGB, 512x512, fully decodable; next to them only the side files that the registry names; no subfolder. A row that the
registry marks `other_files_allowed` may lie in a folder with other files: only the names of the test set are read, and
the number and the names' digest of the others are recorded. Nothing is ever
resized, converted to RGB or left out: another folder is refused, with the reasons in image_check.json.
PNG files are scored as they are, through links. The evaluation reads PNG only, so a JPEG is decoded once and stored as
a PNG with the same pixels. The input folder is only read.
The record of the stage holds the inventory of the input folder (SOURCE); require_same_source makes it again, so that a
folder that was regenerated meanwhile is never scored, completed or reported under a record of its former content.
"""
import outside_setup as setup  # isort: skip  first: folders and paths

import hashlib
import io
import os
from pathlib import Path

from outside_setup import common, study

import numpy as np  # isort: skip
from PIL import Image

SUFFIX = {"PNG": ".png", "JPEG": ".jpg"}
PNG_SIGNATURE, RGB_8_BIT = b"\x89PNG\r\n\x1a\n", b"\x08\x02"  # bit depth and colour type, bytes 24 and 25 of a PNG


def test_set_ids(scope):
    """All images of the test set, also for a smoke."""
    return [row["id"] for row in common.parse_manifest(scope.source.read_bytes(), str(scope.source))]


def decode(data, expected_format):
    """(pixels, problem) of one file; one of the two is None."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            found, size, mode, pixels = image.format, image.size, image.mode, np.array(image)
    except Exception as error:  # Pillow raises many kinds for a damaged file
        return None, "not readable (%s: %s)" % (type(error).__name__, error)
    if found != expected_format:
        return None, "is a %s, the registry says %s" % (found, expected_format)
    if size != (common.IMAGE_SIZE, common.IMAGE_SIZE):
        return None, "is %dx%d, expected 512x512; it is not resized" % size
    if mode != "RGB" or (found == "PNG" and (data[:8] != PNG_SIGNATURE or data[24:26] != RGB_8_BIT)):
        return None, "is not 8-bit RGB (%s)" % mode
    return pixels, None


def check(entry, scope, decoding=True):
    """The report of one image folder: `problems` is empty if it can be scored, `files` holds {name: sha256}. Without
    `decoding` only names and bytes are looked at, for a comparison with an earlier report."""
    folder, ids = Path(entry["images"][scope.test_set]), test_set_ids(scope)
    report = {"image_folder": str(folder), "test_set": scope.test_set, "expected_images": len(ids),
              "limit": scope.limit, "format": entry["format"], "side_files": [], "files": {}, "problems": []}
    problems = report["problems"]
    if not folder.is_dir():
        problems.append("the folder does not exist")
        return report
    suffix, known = SUFFIX[entry["format"]], set(ids)
    side = {name.replace("{id}", one) for name in entry["side_files"] for one in (ids if "{id}" in name else [""])}
    names = {found.name: found for found in os.scandir(str(folder))}
    images = {name for name in names if name.endswith(suffix) and name[:-len(suffix)] in known and names[name].is_file()}
    missing = sorted(known - {name[:-len(suffix)] for name in images})
    present_side = sorted(name for name in set(names) - images if name in side and names[name].is_file())
    extra = sorted(set(names) - images - set(present_side))
    report["found_images"] = len(images)
    report["side_files"] = present_side if len(present_side) < 10 else ["%d files" % len(present_side)]
    if entry["other_files_allowed"]:
        others = [name for name in extra if names[name].is_file()]
        extra = sorted(set(extra) - set(others))
        report["other_files"] = {"count": len(others), "names_sha256": common.digest(others)}
    if missing:
        problems.append("%d images are missing: %s" % (len(missing), ", ".join(missing[:5])))
    if extra:
        problems.append("%d entries are neither images of the test set nor known side files: %s" % (
            len(extra), ", ".join(extra[:5])))
    bad = []
    for one in scope.ids:
        if one + suffix in images:
            data = (folder / (one + suffix)).read_bytes()
            report["files"][one + suffix] = hashlib.sha256(data).hexdigest()
            problem = decode(data, entry["format"])[1] if decoding else None
            if problem:
                bad.append("%s %s" % (one + suffix, problem))
    if bad:
        problems.append("%d images cannot be scored: %s" % (len(bad), "; ".join(bad[:5])))
    report["checked_images"] = len(report["files"])
    report["names_sha256"] = common.digest(sorted(images))
    report["files_sha256"] = common.digest(report["files"])
    return report


SOURCE = ("image_folder", "format", "names_sha256", "files_sha256", "side_files", "other_files")


def source_of(report):
    return {key: report.get(key) for key in SOURCE}


def require_same_source(row, entry, scope):
    """The registered folder still holds what the finished stage `restorations` of this row was made from."""
    folder = study.restoration_folder(scope, row)
    recorded, report = common.read_json(folder / "complete.json")["source"], check(entry, scope, decoding=False)
    now = source_of(report)
    different = sorted(key for key in set(recorded) | set(now) if recorded.get(key, "missing") != now.get(key, "missing"))
    if different or report["problems"]:
        raise SystemExit("the images of %s on %s are not those that were taken for scoring (%s): %s\n"
                         "To score the present ones, move %s away and start again" % (
                             row, scope.title, ", ".join(different + report["problems"]), report["image_folder"], scope.folder))


def take(entry, scope, report, target):
    """The images of the scope as target/<id>.png; {id: sha256 of the file that is scored}."""
    folder, suffix = Path(entry["images"][scope.test_set]).resolve(), SUFFIX[entry["format"]]
    target.mkdir()
    hashes = {}
    for one in scope.ids:
        source, sha256 = folder / (one + suffix), report["files"][one + suffix]
        if entry["format"] == "PNG":
            (target / (one + ".png")).symlink_to(source.resolve())
            hashes[one] = sha256
            continue
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise SystemExit("%s changed after the check" % source)
        pixels, stored = decode(data, "JPEG")[0], io.BytesIO()
        Image.fromarray(pixels).save(stored, "PNG")
        if not np.array_equal(decode(stored.getvalue(), "PNG")[0], pixels):
            raise SystemExit("%s: the PNG does not hold the same pixels" % source)
        (target / (one + ".png")).write_bytes(stored.getvalue())
        hashes[one] = hashlib.sha256(stored.getvalue()).hexdigest()
    return hashes


def prepare(row, entry, scope):
    """image_check.json and, if nothing is wrong, the finished stage `restorations` of this row."""
    report = dict(check(entry, scope), row=row, code=setup.code())
    setup.writable_folder(scope.folder).mkdir(parents=True, exist_ok=True)
    common.write_json(scope.folder / "image_check.json", report, indent=2)
    if report["problems"]:
        raise SystemExit("REFUSED, %s on %s (%s):\n- %s" % (
            row, scope.title, report["image_folder"], "\n- ".join(report["problems"])))
    source = source_of(report)
    folder = study.start(study.restoration_folder(scope, row), scope, row, source=source, registry_entry=entry)
    hashes = take(entry, scope, report, folder / study.CELL)
    study.finish(folder, scope, row, [], source=source,
                 verified={study.image_name(name): sha256 for name, sha256 in hashes.items()})
    print("%s on %s: %d images accepted, %d scored" % (row, scope.title, report["found_images"], len(hashes)))
