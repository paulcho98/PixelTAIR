"""Pre-test: do previews make more words readable? Development data only (CPU; after v2_previews.py and v2_readings.py).

    python v2_pretest.py                  -> v2/development/pretest/{summary.md,summary.json,words.jsonl}

Exit code 3 if the degraded crops do not reproduce the Phase-1 record: PARSeq 195 and TrOCR 160 of the 1,014 words (rule
of the crop score), and every single reading, and whether TrOCR finished it. The files are written all the same and say so.

Two text rules. "crop score": equal after evalcommon.normalize_text, the 1,014 words of the record; comparable with it.
"official": the rule of the reader's scoring and of the readability labels, all 1,050 words. Intervals: 95 %, 10,000
resamples of images. CHANGED TO A CONFIDENT WRONG READING: a word that a recognizer reads wrongly on the preview, where its
reading is not empty, is not its reading on the degraded crop, and has at least the given confidence (probability of the
whole reading). "Both the same wrong word": PARSeq and TrOCR agree on one wrong string, the strongest sign of plausible
wrong text. PARSeq was the OCR loss of this generator, TrOCR was not: a gain that only PARSeq sees is not evidence.
"""

import argparse
import json
import sys

import paths  # first: it puts this tree on the path

import numpy as np

import scoring
import v2_common as common
from scalesr.fingerprint import file_sha256

RECORD = paths.RUNS / "phase1/osediff_2x2/prompt_sensitivity/scores_all_20261227_020943/read.json"
RECORD_SHA256 = "e940c764570de70461c22d35c0a5af45df15aad2ad1722d5a6daea6507e68dc9"  # its run.json
EXPECTED = {"words": 1014, "parseq": 195, "trocr": 160}
READERS = {"parseq": "PARSeq", "trocr": "TrOCR"}
RULES = ("crop score", "official")
CONFIDENCES = (0.5, 0.8, 0.9)
SMALL = "below 32 px"


def normalized(text):
    return scoring.common().normalize_text(text)


def correct(rule, truth, reading, reader):
    if reader == "trocr" and not reading["trocr_finished"]:
        return False
    if rule == "official":
        return common.reads(truth, reading[reader])
    return normalized(truth) == normalized(reading[reader])


def joined(images, degraded, preview):
    """One flat row per word with both readings and what is right in them."""
    words = []
    for row in images.rows:
        for n, word in enumerate(row["instances"]):
            views = {"degraded": degraded[row["id"]]["words"][n], "preview": preview[row["id"]]["words"][n]}
            entry = {"id": row["id"], "index": n, "text": word["text"], "short_side": word["short_side"],
                     "size": common.size_of(word), "panel": row.get("panel_position") is not None,
                     "in_the_record": views["degraded"]["in_the_record"], **views}  # fmt: skip
            for rule in RULES:
                right = {view: {r: correct(rule, word["text"], found, r) for r in READERS} for view, found in views.items()}
                entry[rule] = {view: {**value, "either": any(value.values())} for view, value in right.items()}
            words.append(entry)
    return words


def part(words, size):
    if size == "all":
        return words
    wanted = common.sizes()[:3] if size == SMALL else (size,)
    return [word for word in words if word["size"] in wanted]


def table(words, rule):
    """Counts of one group of words."""
    result = {"words": len(words)}
    for reader in (*READERS, "either"):
        pairs = [(word[rule]["degraded"][reader], word[rule]["preview"][reader]) for word in words]
        result[reader] = {
            "degraded": sum(a for a, _ in pairs), "preview": sum(b for _, b in pairs),
            "unreadable_to_readable": sum(b and not a for a, b in pairs),
            "readable_to_unreadable": sum(a and not b for a, b in pairs),
        }  # fmt: skip
    for reader in READERS:
        wrong = [word for word in words if not word[rule]["preview"][reader]]
        changed = [word for word in wrong if normalized(word["preview"][reader])
                   and normalized(word["preview"][reader]) != normalized(word["degraded"][reader])
                   and (reader == "parseq" or word["preview"]["trocr_finished"])]  # fmt: skip
        result[f"{reader}_wrong_on_the_preview"] = {
            "words": len(wrong), "changed": len(changed),
            **{f"changed_with_confidence_{c}": sum(w["preview"][f"{reader}_confidence"] >= c for w in changed) for c in CONFIDENCES},
        }  # fmt: skip
    for view in ("degraded", "preview"):
        result[f"both_the_same_wrong_word_{view}"] = sum(
            not word[rule][view]["either"] and word[view]["trocr_finished"] and bool(normalized(word[view]["parseq"]))
            and normalized(word[view]["parseq"]) == normalized(word[view]["trocr"]) for word in words)  # fmt: skip
    return result


def gain(words, ids, rule, reader, resamples=10000, seed=0):
    """Preview minus degraded, in points of the words, with its interval over images; None without words."""
    if not words:
        return None
    place = {name: n for n, name in enumerate(ids)}
    above, below = np.zeros(len(ids)), np.zeros(len(ids))
    for word in words:
        below[place[word["id"]]] += 1
        above[place[word["id"]]] += int(word[rule]["preview"][reader]) - int(word[rule]["degraded"][reader])
    draws = np.random.default_rng(seed).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=resamples)
    total = draws @ below
    values = 100 * (draws @ above)[total > 0] / total[total > 0]
    return [round(float(v), 2) for v in (100 * above.sum() / below.sum(), *np.percentile(values, [2.5, 97.5]))]


def acceptance(words, record):
    """Against the record's readings of the enlarged low-quality input, word by word in the order of the manifest."""
    old = {"parseq": record["input"]["parseq"], "trocr": record["input"]["independent"]}
    chosen = [word for word in words if word["in_the_record"]]
    found, different = {"words": len(chosen)}, []
    for reader in READERS:
        found[reader] = sum(word["crop score"]["degraded"][reader] for word in chosen)
        saved = [(name, entry) for name, entries in old[reader].items() for entry in entries]
        if [(name, entry["text"]) for name, entry in saved] != [(word["id"], word["text"]) for word in chosen]:
            raise ValueError("The record holds other words")
        for word, (_, entry) in zip(chosen, saved, strict=True):
            finished = word["degraded"]["trocr_finished"] if reader == "trocr" else True  # PARSeq has a fixed length
            before, now = (entry["reading"], not entry["unfinished"]), (word["degraded"][reader], finished)
            if before != now:
                different.append({"reader": reader, "id": word["id"], "index": word["index"], "text": word["text"],
                                  "record": before[0], "record_finished": before[1], "now": now[0], "now_finished": now[1]})  # fmt: skip
    return {"passed": found == EXPECTED and not different, "expected": EXPECTED, "found": found, "readings_that_differ": different}


def clean_ceiling(words, record):
    """{size: words read on the CLEAN image by either recognizer}, from the record (crop score rule)."""
    chosen = [word for word in words if word["in_the_record"]]
    read = [[e["correct"] for entries in record["clean"][r].values() for e in entries] for r in ("parseq", "independent")]
    return {size: sum(bool(a or b) for w, a, b in zip(chosen, *read, strict=True) if w in part([w], size))
            for size in ("all", SMALL, *common.sizes())}  # fmt: skip


def analyze(images, degraded, preview, record):
    words = joined(images, degraded, preview)
    result = {"acceptance": acceptance(words, record), "clean_images_read_by_either": clean_ceiling(words, record), "groups": {}}
    panel_ids = [row["id"] for row in images.rows if row.get("panel_position") is not None]
    for group, chosen, ids in (("500 development images", words, images.ids),
                               ("64 panel images", [w for w in words if w["panel"]], panel_ids)):  # fmt: skip
        for rule in RULES:
            used = chosen if rule == "official" else [w for w in chosen if w["in_the_record"]]
            result["groups"][f"{group}, {rule} rule"] = {
                size: {**table(part(used, size), rule),
                       "gain_in_points": {r: gain(part(used, size), ids, rule, r) for r in (*READERS, "either")}}
                for size in ("all", SMALL, *common.sizes())}  # fmt: skip
    return result, words


def markdown(result):
    check = result["acceptance"]
    text = ["# Do previews make more words readable? (development data)", "",
            f"Reproduction of the Phase-1 record on the degraded crops: **{'PASSED' if check['passed'] else 'FAILED'}** "
            f"(expected {check['expected']}, found {check['found']}; {len(check['readings_that_differ'])} readings or completion flags differ).", "",
            __doc__.split("\n\n", 3)[3].strip(), ""]  # fmt: skip
    clean = result["clean_images_read_by_either"]
    for group, sizes in result["groups"].items():
        text += [f"## {group}", "", "Words read exactly, degraded crop -> preview crop:", "",
                 "| word height | words | PARSeq | TrOCR | either | became readable | became unreadable | either, change in points |"
                 + (" clean image, either |" if group == "500 development images, crop score rule" else ""),
                 "|---|---|---|---|---|---|---|---|" + ("---|" if group == "500 development images, crop score rule" else "")]  # fmt: skip
        for size, row in sizes.items():
            cells = [f"{row[r]['degraded']} -> {row[r]['preview']}" for r in (*READERS, "either")]
            change = row["gain_in_points"]["either"]
            change = "" if change is None else f"{change[0]:+.1f} [{change[1]:+.1f}, {change[2]:+.1f}]"
            line = [size, row["words"], *cells, row["either"]["unreadable_to_readable"], row["either"]["readable_to_unreadable"], change]
            if group == "500 development images, crop score rule":
                line.append(clean[size])
            text.append("| " + " | ".join(map(str, line)) + " |")
        text += ["", "Read wrongly on the preview, and changed to another reading of at least this confidence:", "",
                 "| word height | " + " | ".join(f"{name}: wrong | any | " + " | ".join(map(str, CONFIDENCES)) for name in READERS.values())
                 + " | both the same wrong word, degraded -> preview |", "|---|" + "---|" * (2 * (2 + len(CONFIDENCES)) + 1)]  # fmt: skip
        for size, row in sizes.items():
            cells = []
            for reader in READERS:
                wrong = row[f"{reader}_wrong_on_the_preview"]
                counts = [wrong["changed"], *(wrong[f"changed_with_confidence_{c}"] for c in CONFIDENCES)]
                cells += [str(wrong["words"]), *(f"{n} ({100 * n / wrong['words']:.0f} %)" if wrong["words"] else "0" for n in counts)]
            cells.append(f"{row['both_the_same_wrong_word_degraded']} -> {row['both_the_same_wrong_word_preview']}")
            text.append(f"| {size} | " + " | ".join(cells) + " |")
        text.append("")
    return "\n".join(text)


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    images = common.ImageSet(common.FOLDER / common.DEVELOPMENT)
    if file_sha256(RECORD) != RECORD_SHA256:
        raise SystemExit(f"{RECORD} is not the recorded file")
    products = {name: images.product(f"readings_{name}") for name in common.INPUTS}
    result, words = analyze(images, products["low_quality"][1], products["preview"][1], json.loads(RECORD.read_text()))
    result["readings"] = {name: record for name, (record, _) in products.items()}
    folder = images.folder / "pretest"
    common.write_lines(folder / "words.jsonl", words)
    common.write_json(folder / "summary.json", result)
    common.write_bytes(folder / "summary.md", markdown(result).encode())
    print((folder / "summary.md").read_text())
    if not result["acceptance"]["passed"]:
        print("ACCEPTANCE FAILED: do not use these numbers")
        return 3


if __name__ == "__main__":
    sys.exit(main())
