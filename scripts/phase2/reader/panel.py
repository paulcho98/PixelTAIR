"""The 64 development images of the panel, and what the original reader does on them in four ways.

    python panel.py select [--output FILE]                the panel from the manifest alone (CPU)
    python panel.py run --device cuda:0 --output DIR      the four readings of every image, then the summary (one card)
    python panel.py summarize --output DIR                the summary again from the raw records (CPU)
    python panel.py five-views --device cuda:0 --output DIR    optional and never part of run: see five_views()

1 spotting        the frozen protocol on the low-quality image
2 transcription   the same image and size, one question for the strings only
3 degraded words  every ground-truth word, cut out of the low-quality 512x512 image
4 clean words     the same cut out of the high-quality image
Crops for 3 and 4: rectified_crops on the ground-truth polygon at INDEPENDENT_CROP (64x256), what the TrOCR
fixed-crop score of the project reads, given to the native preprocessing as they are. They use the ground-truth place
and are diagnostics, not results of a reader.
`run` continues an interrupted DIR: images whose raw/<id>.json exists are not read again; other code is refused.
`summarize` may be of a newer scoring.py or panel.py than the readings, see check_records(); --summary NEWDIR then keeps
the first summary. The summary names the code that read and the code that summarized.
"""

import argparse
import ast
import csv
import functools
import json
import statistics
import sys
from pathlib import Path

import loading
import numpy as np
import paths
import scoring
import torch
from PIL import Image
from reading import observed, prediction, read_image

PANEL_FILE = paths.RECORDS / "reader_panel.json"
FIRST, DENSE, SMALL, SMALL_SIDE = 40, 12, 12, 24
IMAGES, INSTANCES = 64, 270  # what the rule gives on this manifest, counted independently by the plan's reviewer
RULE = (
    f"the first {FIRST} rows of the development manifest; among the other rows the {DENSE} with the most instances; "
    f"among the rest the {SMALL} with the most words whose region is below {SMALL_SIDE} px on its short side "
    "(evalcommon.short_side, 512 frame); ties: manifest order"
)
TRANSCRIPTION = {
    "question": "Read all the text in the image, including small, blurry and partly visible text. Output a JSON list "
    "with one string per word. Keep the spelling and the letter case exactly. If there is no text, output []."
}
CROP = {"question": "Read the text in the image. Output only the text.", "reader_scale": 1, "max_new_tokens": 64}
MODES = {"spotting": "1 global spotting", "transcription": "2 global transcription",
         "degraded": "3 degraded words", "clean": "4 clean words"}  # fmt: skip
TRIGGER = 20  # points, plan section 3: is the five-view diagnostic worth running?


# ---------------------------------------------------------------- selection


def select(rows):
    """{"first": [ids], "dense": [ids], "small": [ids]}"""

    def most(rest, count, amount):
        return sorted(rest, key=lambda row: -count(row))[:amount]  # stable: ties stay in manifest order

    def small(row):
        return sum(scoring.size_of(item["polygon"])[0] < SMALL_SIDE for item in row["instances"])

    first, rest = rows[:FIRST], rows[FIRST:]
    dense = most(rest, lambda row: len(row["instances"]), DENSE)
    taken = {row["id"] for row in dense}
    few = most([row for row in rest if row["id"] not in taken], small, SMALL)
    return {name: [row["id"] for row in part] for name, part in (("first", first), ("dense", dense), ("small", few))}


def panel_record():
    shared = paths.phase1("shared")
    if shared.file_sha256(paths.DEV_MANIFEST) != paths.DEV_MANIFEST_SHA256:
        raise ValueError(f"{paths.DEV_MANIFEST} is not the manifest that Phase 1 used")
    rows = shared.read_rows(paths.DEV_MANIFEST)
    parts = select(rows)
    ids = [name for part in parts.values() for name in part]
    words = {row["id"]: len(row["instances"]) for row in rows}
    instances = sum(words[name] for name in ids)
    if (len(set(ids)), len(ids), instances) != (IMAGES, IMAGES, INSTANCES):
        raise ValueError(f"The panel has {len(set(ids))} images and {instances} instances, not {IMAGES} and {INSTANCES}")
    return {"rule": RULE, "manifest": str(paths.DEV_MANIFEST), "manifest_sha256": paths.DEV_MANIFEST_SHA256,
            "images": len(ids), "instances": instances, "parts": parts, "ids": ids}  # fmt: skip


def panel_rows():
    """The manifest rows of the panel, in panel order; every image is the recorded development image."""
    shared = paths.phase1("shared")
    by_id = {row["id"]: row for row in shared.read_rows(paths.DEV_MANIFEST)}
    rows = [by_id[name] for name in panel_record()["ids"]]
    shared.require_development_rows(rows)
    return rows


def write_once(path, value):
    """Write a JSON file, or check that the one that is there says the same."""
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(value)):
            raise SystemExit(f"{path} is of other code, weights or data: move it (or its folder) away")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    paths.phase1("shared").write_json(path, value)


# ---------------------------------------------------------------- readings


@functools.lru_cache(maxsize=None)
def crop_height_width():
    """INDEPENDENT_CROP of the independent recognizer, from the reviewed Phase-1 file."""
    paths.phase1("shared")  # evalcommon of this tree is then loaded before the file asks for it
    path = list(sys.path)
    try:
        module = scoring.conventions().phase1_file("scripts/phase1/common/recognizers.py")
    finally:
        sys.path[:] = path
    paths.check_tree()
    return module.INDEPENDENT_CROP


def word_images(image, polygons):
    """The rectified crop of every polygon as a PIL image (computed on the CPU)."""
    from scalesr.losses.ocr import rectified_crops

    pixels = torch.from_numpy(np.array(image.convert("RGB"))).float().permute(2, 0, 1)[None] / 127.5 - 1
    crops = rectified_crops(pixels, [(0, polygon) for polygon in polygons], crop_height_width())
    values = crops.add(1).mul(127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).contiguous().numpy()
    return [Image.fromarray(value) for value in values]


def clean_image(row):
    with Image.open(row["hq"]) as image:
        image = image.convert("RGB")
    if image.size != (512, 512):
        raise ValueError(f"{row['hq']} is {image.size}, expected 512x512")
    return image


def low_quality_image(row):
    return paths.phase1("low_quality_inputs").low_quality(row["lq"])


def ask(reader, image, **overrides):
    with observed(reader) as seen:
        record = read_image(reader, image, **overrides)
    seen.pop("first_logits")
    return {**record, **seen}


def read_row(reader, row):
    polygons = [item["polygon"] for item in row["instances"]]
    degraded, clean = low_quality_image(row), clean_image(row)
    return {
        "id": row["id"],
        "spotting": [ask(reader, degraded)],
        "transcription": [ask(reader, degraded, **TRANSCRIPTION)],
        "degraded": [ask(reader, crop, **CROP) for crop in word_images(degraded, polygons)],
        "clean": [ask(reader, crop, **CROP) for crop in word_images(clean, polygons)],
    }


def settings():
    return {"transcription": TRANSCRIPTION, "crop": {**CROP, "height_width": list(crop_height_width())}}


def run(args):
    shared = paths.phase1("shared")
    record, rows = panel_record(), panel_rows()
    write_once(PANEL_FILE, record)
    write_once(args.output / "panel.json", record)
    write_once(args.output / "run.json", {"identity": loading.identity(), "settings": settings()})
    raw = args.output / "raw"
    todo = [row for row in rows if not (raw / f"{row['id']}.json").exists()]
    if todo:
        reader = loading.load_reader(args.device)
        check = loading.check_loaded(reader)
        if not check["passed"]:
            raise SystemExit(f"The loaded model is not the checkpoint: {json.dumps(check)}")
        loaded = loading.memory(args.device)
        read_image(reader, paths.phase1("loader").drawn_image())  # the first reading is slower than the others
        for number, row in enumerate(todo, 1):
            shared.write_json(raw / f"{row['id']}.json", read_row(reader, row))
            print(f"{number} of {len(todo)}: {row['id']}, {len(row['instances'])} words", flush=True)
        memory = {"after_loading": loaded, "at_the_end": loading.memory(args.device)}
        shared.write_json(args.output / "memory.json", memory)
    summarize(args)


# ---------------------------------------------------------------- summary

SCORING_FILES = ("scoring.py", "panel.py")  # may be newer than the readings
# What of this file decides what is read, and how. The rest of it only scores and prints.
READING_PARTS = ("TRANSCRIPTION", "CROP", "MODES", "panel_rows", "crop_height_width", "word_images", "clean_image",
                 "low_quality_image", "ask", "read_row", "settings", "run")  # fmt: skip


def reading_parts(path):
    """{name: syntax tree} of the READING_PARTS of a panel.py; comments and layout do not count."""
    found = {}
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        names = [node.name] if isinstance(node, ast.FunctionDef) else [t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)]
        found.update({name: ast.dump(node) for name in names if name in READING_PARTS})
    if set(found) != set(READING_PARTS):
        raise SystemExit(f"{path} lacks {sorted(set(READING_PARTS) - set(found))}")
    return found


def check_records(folder):
    """(identity that read, identity now) of the raw records in a folder of `run`, or a refusal.

    The records hold raw answers, so newer code may score them if it would have read the same: the identity must be equal
    (base model, manifest, Phase-1 files, protocol, scalesr, library versions, and the reader files except SCORING_FILES),
    as must the panel and the prompts and crops. The tree may be another. If panel.py differs, the file that read is taken
    from its tree, must have the recorded digest, and must agree with this one in every one of the READING_PARTS.
    """
    shared = paths.phase1("shared")
    saved, now = shared.evalcommon.read_json(folder / "run.json"), loading.identity()
    then = saved["identity"]

    def compared(identity):
        files = {name: value for name, value in identity["reader_files"].items() if name not in SCORING_FILES}
        return {**identity, "tree": None, "reader_files": files}

    first, second = compared(then), compared(now)
    different = sorted(key for key in first.keys() | second.keys() if first.get(key) != second.get(key))
    if saved["settings"] != json.loads(json.dumps(settings())):
        different.append("settings")
    if shared.evalcommon.read_json(folder / "panel.json") != json.loads(json.dumps(panel_record())):
        different.append("panel")
    if then["reader_files"]["panel.py"] != now["reader_files"]["panel.py"]:
        file = Path(then["tree"]) / "scripts/phase2/reader/panel.py"
        if not file.is_file() or shared.file_sha256(file) != then["reader_files"]["panel.py"]:
            raise SystemExit(f"{file} is not the file that read: its reading code cannot be compared")
        old, new = reading_parts(file), reading_parts(paths.HERE / "panel.py")
        different += [f"panel.py: {name}" for name in READING_PARTS if old[name] != new[name]]
    if different:
        raise SystemExit(f"{folder} was read by other code, weights or data: {', '.join(different)}")
    return then, now


def transcribed(image_id, record):
    """The neutral prediction of a transcription: words without regions, split at white space as the parser does."""
    protocol = paths.phase1("protocol")
    status, found = "unfinished", []
    if record["finished"]:
        try:
            found, status = protocol.entries_of(record["answer"]), "parsed"
        except (ValueError, RecursionError, OverflowError):
            status = "unparseable"
        if not all(isinstance(text, str) for text in found):
            found, status = [], "unparseable"
    words = [{"text": part, "polygon": None} for text in found for part in text.split()]
    return paths.phase1("words").check_prediction({"id": image_id, "status": status, "words": words}, image_id)


def crop_text(record):
    """The answer about one word, or None if it was cut at the token limit."""
    prefix = paths.phase1("protocol").PROMPT["answer_prefix"]
    return record["answer"].removeprefix(prefix).strip() if record["finished"] else None


def share(hits, total):
    return hits / total if total else None


def analyze(rows, raw):
    """The tables from {id: raw record}."""
    import crops as crop_score  # scripts/eval/crops.py

    predictions = {row["id"]: prediction(row["id"], raw[row["id"]]["spotting"][0]) for row in rows}
    spotted = scoring.score(rows, predictions)
    texts = {row["id"]: transcribed(row["id"], raw[row["id"]]["transcription"][0]) for row in rows}
    selected, counts = crop_score.select_instances(rows)
    normalize = scoring.common().normalize_text
    words = []
    for word in spotted["words"]:
        entry = {**word, "scored": word["index"] in selected[word["id"]]}
        for mode in ("degraded", "clean"):
            found = crop_text(raw[word["id"]][mode][word["index"]])
            entry[f"{mode}_read_as"] = found
            entry[f"{mode}_normalized"] = word["scorable"] and found is not None and normalize(found) == normalize(word["text"])
            entry[f"{mode}_raw"] = found == word["text"]
        words.append(entry)

    def recalls(part, _):
        """All on the same words: those that the fixed-crop scores read."""
        part = [word for word in part if word["scored"]]
        columns = ("official", "normalized", "raw", "degraded_normalized", "degraded_raw", "clean_normalized", "clean_raw")
        return {
            "words": len(part),
            **{name: share(sum(word[name] for word in part), len(part)) for name in columns},
            "spotting_strings": scoring.string_recall(rows, predictions, part),
            "transcription_strings": scoring.string_recall(rows, texts, part),
        }

    cost = {}
    for mode in MODES:
        records = [record for row in rows for record in raw[row["id"]][mode]]
        seconds = [record["seconds"] for record in records]
        cost[mode] = {
            "readings": len(records),
            "unfinished": sum(not record["finished"] for record in records),
            "image_tokens": sorted({record["image_tokens"] for record in records}),
            "new_tokens": {"total": sum(r["new_tokens"] for r in records), "median": statistics.median(r["new_tokens"] for r in records),
                           "longest": max(r["new_tokens"] for r in records)},
            "seconds": {"median": statistics.median(seconds), "mean": statistics.fmean(seconds), "longest": max(seconds)},
            **{f"{phase}_{key}": max((r[phase][key] for r in records if phase in r), default=None)
               for phase in ("prefill", "decoding") for key in ("peak_allocated_bytes", "peak_reserved_bytes")},
        }  # fmt: skip
    same_words = scoring.by_size(recalls, words)
    compared = [word for word in words if word["scored"]]
    more = sum(word["degraded_normalized"] for word in compared) - sum(word["normalized"] for word in compared)
    return {
        "spotting": {key: value for key, value in spotted.items() if key != "words"},
        "transcription": {"answers": paths.phase1("words").answer_statistics(texts),
                          "string": paths.phase1("words").string_scores(rows, texts)},
        "same_words": same_words,
        "words_of_the_crop_scores": counts,
        "five_views": {"degraded_crops_minus_localized_recall_in_points": 100 * more / len(compared) if compared else 0.0,
                       "more_words_read": more, "words": len(compared), "threshold": TRIGGER,
                       "worth_running": bool(compared) and 100 * more >= TRIGGER * len(compared),  # integers: no rounding
                       "compared": "normalized text rule, words of the crop scores, all sizes"},
        "cost": cost,
    }, words  # fmt: skip


def percent(value):
    return "-" if value is None else f"{100 * value:.1f}"


def markdown(result, title):
    def lines(header, body):
        return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *("| " + " | ".join(map(str, r)) + " |" for r in body), ""]

    answers, texts = result["spotting"]["answers"], result["transcription"]
    out = [f"# {title}", "", "## 1 Global spotting, localized (region overlap above 0.5)", ""]
    header = ["short side", "true words", "predictions", "matched", "false"]
    header += [f"{rule}: exact; of true words; of predictions; P / R / F1 (%)" for rule in scoring.RULES]
    body = []
    for name, line in result["spotting"]["localized"].items():
        cells = [name, line["ground_truth"], line["predictions"], line["matched"], line["false_predictions"]]
        for rule in scoring.RULES:
            cells.append(f"{line[rule]['exact']}; {line[rule]['ground_truth']}; {line[rule]['predictions']}; " + " / ".join(percent(line[rule][k]) for k in ("precision", "recall", "f1")))
        body.append(cells)
    out += lines(header, body)
    out += [f"Answers: {answers['parsed_answers']} parsed, {answers['unparseable_answers']} unparseable, "
            f"{answers['unfinished_answers']} unfinished. A false prediction counts at its own size. "
            f"The normalized rule leaves out {result['spotting']['localized']['all']['normalized']['ground_truth_excluded']} true words "
            f"of which it leaves nothing, and the predictions matched to them. Localized precision and F1 are computed "
            f"{scoring.EMPTY['localized']}; the string scores of the next table are computed {scoring.EMPTY['string']}.", ""]  # fmt: skip
    out += ["## Whole-image strings, without places", ""]
    body = []
    for name, scores in (("1 spotting", result["spotting"]["string"]), ("2 transcription", texts["string"])):
        for rule, line in scores.items():
            body.append([name, f"{rule}, {scoring.EMPTY['string']}", line["truth"], line["predicted"], line["hits"], *(percent(line[k]) for k in ("precision", "recall", "f1"))])
    out += lines(["reading", "text rule", "true words", "predicted", "hits", "P", "R", "F1"], body)
    out += [f"Transcription answers: {texts['answers']['parsed_answers']} parsed, {texts['answers']['unparseable_answers']} "
            f"unparseable, {texts['answers']['unfinished_answers']} unfinished. Predicted strings are split at white space, true words "
            "are not, for both readings: an annotation of several words is never matched by its parts predicted separately. Under the "
            "normalized rule one joined string can match it (LALA for LA LA), under the raw rule nothing can.", ""]  # fmt: skip
    out += ["## The four readings on the same words (recall, %)", "",
            "Words that the fixed-crop scores read. By string: lower to upper bound, normalized rule. 3 and 4 are given the "
            "true place of the word; white space around their answers is removed before both comparisons, the raw one too.", ""]  # fmt: skip
    body = []
    for name, line in result["same_words"].items():
        bounds = [f"{percent(line[f'{kind}_strings']['normalized']['lower'])} to {percent(line[f'{kind}_strings']['normalized']['upper'])}"
                  for kind in ("spotting", "transcription")]  # fmt: skip
        pairs = [f"{percent(line[f'{first}normalized'])} / {percent(line[f'{first}raw'])}" for first in ("", "degraded_", "clean_")]
        body.append([name, line["words"], pairs[0], *bounds, *pairs[1:]])
    out += lines(["short side", "words", "1 localized, normalized / raw", "1 by string", "2 by string",
                  "3 degraded words, normalized / raw", "4 clean words, normalized / raw"], body)  # fmt: skip
    five = result["five_views"]
    out += [f"Degraded words minus localized spotting: {five['degraded_crops_minus_localized_recall_in_points']:+.1f} points; the "
            f"five-view diagnostic runs from {five['threshold']} points on: {'yes' if five['worth_running'] else 'no'}.", "", "## Cost", ""]  # fmt: skip
    body = []
    for mode, line in result["cost"].items():
        peak = max((line[f"{phase}_peak_allocated_bytes"] or 0 for phase in ("prefill", "decoding")))
        body.append([MODES[mode], line["readings"], line["unfinished"], ", ".join(map(str, line["image_tokens"])),
                     f"{line['new_tokens']['median']} / {line['new_tokens']['longest']}",
                     f"{line['seconds']['median']:.2f} / {line['seconds']['mean']:.2f}", f"{peak / 2**30:.2f}" if peak else "-"])  # fmt: skip
    out += lines(["reading", "readings", "unfinished", "image tokens", "new tokens, median / longest",
                  "seconds, median / mean", "peak allocated, GiB"], body)  # fmt: skip
    return "\n".join(out)


def origin(then, now):
    return {"read_by": then, "summarized_by": {key: now[key] for key in ("tree", "reader_files")}}


def summarize(args):
    shared = paths.phase1("shared")
    code = origin(*check_records(args.output))
    target = getattr(args, "summary", None) or args.output
    rows = panel_rows()
    raw = {row["id"]: shared.evalcommon.read_json(args.output / "raw" / f"{row['id']}.json") for row in rows}
    result, words = analyze(rows, raw)
    result = {"code": code, "records": str(args.output.resolve()), **result}
    target.mkdir(parents=True, exist_ok=True)
    with open(target / "words.csv", "w", newline="", encoding="utf-8") as file:
        table = csv.DictWriter(file, list(words[0]))
        table.writeheader()
        table.writerows(words)
    text = markdown(result, f"Original reader on the {len(rows)} panel images")
    text += "\n## Code\n\n" + "".join(
        f"- {label}: {value['tree']}, " + ", ".join(f"{name} {value['reader_files'][name][:12]}" for name in SCORING_FILES) + "\n"
        for label, value in (("read by", code["read_by"]), ("summarized by", code["summarized_by"])))  # fmt: skip
    shared.evalcommon.write_text(target / "summary.md", text)
    shared.write_json(target / "summary.json", result)  # last: the summary is complete
    print(text)


# ---------------------------------------------------------------- optional: one view plus four windows

WINDOWS = [(x, y, x + 288, y + 288) for y in (0, 224) for x in (0, 224)]


def merged(views):
    """The words of (word, box) lists, whole view first. A word is dropped if more than half of the smaller of the two
    boxes is shared with a word kept from an EARLIER view; strings and ground truth play no part."""
    kept = []
    for view in views:
        new = []
        for word, box in view:
            def shared_part(other):
                width = min(box[2], other[2]) - max(box[0], other[0])
                height = min(box[3], other[3]) - max(box[1], other[1])
                smaller = min((b[2] - b[0]) * (b[3] - b[1]) for b in (box, other))
                return max(width, 0) * max(height, 0) / smaller if smaller else 0

            if all(shared_part(other) <= 0.5 for _, other in kept):
                new.append((word, box))
        kept += new
    return [word for word, _ in kept]


def in_frame(words, window=(0, 0, 512, 512)):
    """[(word, box)] of a view's words (in its own 512 frame) in the frame of the whole image; no region: left out."""
    x0, y0, x1, _ = window
    scale, found = (x1 - x0) / 512, []
    for word in words:
        if word["polygon"] is not None:
            polygon = [[x0 + x * scale, y0 + y * scale] for x, y in word["polygon"]]
            (left, right), (top, bottom) = ((min(axis), max(axis)) for axis in zip(*polygon))
            found.append(({"text": word["text"], "polygon": polygon}, (left, top, right, bottom)))
    return found


def five_views(args):
    """The stored spotting of `run` plus the four overlapping windows of 288 px, each enlarged to 512 (Lanczos) and
    read with the frozen protocol. An answer that is not parsed gives no words."""
    from scalesr.infer import resize_input

    shared, rows = paths.phase1("shared"), panel_rows()
    check_records(args.output)
    whole = {row["id"]: shared.evalcommon.read_json(args.output / "raw" / f"{row['id']}.json")["spotting"][0] for row in rows}
    write_once(args.output / "five_views/run.json", {"identity": loading.identity(), "windows": WINDOWS})
    folder, reader, predictions, records = args.output / "five_views/raw", None, {}, []
    for row in rows:
        path = folder / f"{row['id']}.json"
        if not path.exists():
            reader = reader or loading.load_reader(args.device)
            image = low_quality_image(row)
            views = [Image.fromarray(resize_input(image.crop(window), 512 / 288)) for window in WINDOWS]
            shared.write_json(path, [ask(reader, view) for view in views])
        found = shared.evalcommon.read_json(path)
        records += found
        parts = [in_frame(prediction(row["id"], whole[row["id"]])["words"])]
        parts += [in_frame(prediction(row["id"], r)["words"], w) for r, w in zip(found, WINDOWS, strict=True)]
        predictions[row["id"]] = {"id": row["id"], "status": "parsed", "words": merged(parts)}
    result = scoring.score(rows, predictions)
    result["windows"] = {"readings": len(records), "unfinished": sum(not r["finished"] for r in records),
                         "new_tokens": sum(r["new_tokens"] for r in records),
                         "seconds_per_image_mean": sum(r["seconds"] for r in records) / len(rows)}  # fmt: skip
    shared.write_json(args.output / "five_views/summary.json", result)
    print(json.dumps({key: result[key] for key in ("localized", "string", "windows")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("select", "run", "summarize", "five-views"))
    parser.add_argument("--device", help="cuda:N, for run and five-views")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary", type=Path, metavar="NEWDIR", help="summarize: write there, not into --output")
    args = parser.parse_args()
    if args.command == "select":
        write_once(args.output or PANEL_FILE, panel_record())
        return
    if args.summary is not None and (args.command != "summarize" or args.summary.exists()):
        parser.error("--summary is a new folder, for summarize only")
    if args.output is None or (args.device is None and args.command != "summarize"):
        parser.error("--output and, for a reading, --device are needed")
    {"run": run, "summarize": summarize, "five-views": five_views}[args.command](args)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
