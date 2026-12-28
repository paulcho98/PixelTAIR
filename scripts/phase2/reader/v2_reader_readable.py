"""Which words of a set the first run's reader takes from the degraded image itself (one card; v2_reader_readable_rule.py).

    python v2_reader_readable.py --set development|training|... --device cuda:0 [--part 0 --parts 1]

The reader is loaded once by diagnostic_run.load_model (adapter by the digest of the checkpoint, base by the hashes of the
run). Before a word is labelled it must repeat the diagnostic on the 64 panel images, through the same functions that label:
for all 229 words the flag harsh_exact of tables/step_3000_input_ladder/words.csv, and the 59 losses of the run's validation
within 1e-4. If not: exit code 3 and nothing is written.
Per crop one forward per input: image, hidden and, for the development sets alone, blank (the grey image of the diagnostic;
only for the report, no part of the rule). No crops are batched, so a result does not depend on parts or on a resume.
Written per word, in the order of the manifest: tokens, <input>_exact, <input>_nll (mean over the word's transcript tokens),
readable (the rule). A crop without a target (a phrase as annotation) has "without_target" and no readable word.
training and training_mixed_severity share half of their inputs: what the other set has finished is copied, by file hash.
-> SET/trained_reader_low_quality.jsonl / .json. The same command continues an interrupted run.
"""

import argparse
import csv
import json
import sys
import time

import paths  # first: it puts this tree on the path

import torch
from PIL import Image

import diagnostic_ladder as ladder
import diagnostic_run
import v2_common as common
import v2_data
import v2_reader_readable_rule as rule
import v2_targets

PANEL = {"images": 64, "with_a_target": 59, "words": 229}
WORDS = diagnostic_run.DEFAULT_OUTPUT / "tables/step_3000_input_ladder/words.csv"
SHARING = {"training": "training_mixed_severity", "training_mixed_severity": "training"}
CODE = ("paths.py", "loading.py", "lora.py", "reading.py", "forward.py", "labels.py", "scoring.py", "diagnostic_ladder.py", "diagnostic_run.py",
        "v2_common.py", "v2_targets.py", "v2_reader_readable.py", "v2_reader_readable_rule.py")  # fmt: skip


def inputs_of(images):
    return ("image", "hidden", "blank") if images.record["definition"]["kind"].startswith("development") else ("image", "hidden")


def pictures(images, row, names):
    array = common.input_image(images, row, "low_quality", None)
    made = {
        "image": lambda: array,
        "hidden": lambda: rule.text_hidden(array, [word["polygon"] for word in row["instances"]]),
        "blank": lambda: 0 * array + rule.FILL,
    }
    return {name: Image.fromarray(made[name]()) for name in names}


def label(reader, images, row, names):
    """The row of the product, and the mean loss of the whole answer per input (None without a target)."""
    target = v2_targets.target(v2_data.instances_of(row), v2_targets.ALL)
    if target.answer is None:
        return {"id": row["id"], "without_target": target.quarantine, "words": [{"readable": False} for _ in row["instances"]]}, None
    places, words, means = ladder.word_tokens(reader.tokenizer, target.answer), [None] * len(row["instances"]), {}
    for name, picture in pictures(images, row, names).items():
        found = ladder.losses(reader, picture, target.answer)
        if sorted(n for place in places for n in place) != [n for n, kind in enumerate(found["kinds"]) if kind == "transcript"]:
            raise RuntimeError(f"{row['id']}: the words do not cover the transcript tokens")
        scores = rule.word_scores(places, found["token_ids"], found["predicted"], found["loss"])
        for record, place, (exact, loss) in zip(target.records, places, scores, strict=True):
            word = words[record["index"]] = words[record["index"]] or {"tokens": len(place)}
            word.update({f"{name}_exact": exact, f"{name}_nll": round(loss, 6)})
        means[name] = found["mean"]
    if "hidden" in names:
        for word in words:
            word["readable"] = rule.readable(word)
    return {"id": row["id"], "words": words}, means


# ---------------------------------------------------------------- the check before labelling


def stored_panel():
    """What the diagnostic found on the harsh panel, and the losses of the run's own validation."""
    with open(WORDS, newline="", encoding="utf-8") as handle:
        exact = {(line["id"], int(line["index"])): {"True": True, "False": False}[line["harsh_exact"]] for line in csv.DictReader(handle)}
    losses = diagnostic_run.read_json(diagnostic_run.STEP_3000_READINGS / "validation.json")["teacher_forced_loss"]
    if (len(exact), len(losses["per_image"])) != (PANEL["words"], PANEL["with_a_target"]):
        raise SystemExit("The stored results are not those of the panel")
    return {"exact": exact, "losses": losses["per_image"], "without_target": losses["without_target"]}


def panel_check(reader, images, stored, log=print):
    """images: the development set. Whether the 64 panel images give the stored flags, losses and missing targets."""
    exact, losses, without = {}, {}, {}
    rows = sorted((row for row in images.rows if row["panel_position"] is not None), key=lambda row: row["panel_position"])
    for row in rows:
        found, means = label(reader, images, row, ("image",))
        if means is None:
            without[row["id"]] = found["without_target"]
            continue
        losses[row["id"]] = means["image"]
        exact.update({(row["id"], n): word["image_exact"] for n, word in enumerate(found["words"])})
    same = exact.keys() == stored["exact"].keys() and losses.keys() == stored["losses"].keys() and without == stored["without_target"]
    different = [key for key in exact if exact[key] != stored["exact"][key]] if same else None
    largest = max(abs(losses[name] - stored["losses"][name]) for name in losses) if same else None
    passed = bool(same and not different and largest <= diagnostic_run.LOSS_TOLERANCE)
    log(f"PANEL CHECK {'PASSED' if passed else 'FAILED'}: {len(rows)} images, {len(losses)} with a target, {len(exact)} words; same images and words: {same}; "
        f"words with another flag than the diagnostic: {different}; largest difference of a loss: {largest}")  # fmt: skip
    return passed


# ---------------------------------------------------------------- the pass


def identity(images, stored):
    checkpoint = diagnostic_run.read_json(rule.CHECKPOINT / "checkpoint.json")
    return {"manifest_sha256": images.manifest_sha256, "input": "low_quality", "inputs": inputs_of(images),
            "hidden": {"frame": 512, "fill": rule.FILL, "dilation": rule.DILATION}, "adapter": str(rule.CHECKPOINT),
            "adapter_sha256": checkpoint["sha256"]["adapter.safetensors"], "panel_flags": sorted([*key, value] for key, value in stored["exact"].items()),
            "phase1_files": paths.phase1_hashes(), "torch": torch.__version__, "code": common.code_sha256(*CODE)}  # fmt: skip


def copy_shared(images, journal, log=print):
    """Takes over the rows of the other training set for inputs that are the same file with the same words."""
    other = images.folder.parent / SHARING.get(images.folder.name, "-")
    if not journal.todo or not (other / f"{rule.PRODUCT}.json").is_file():
        return
    other = common.ImageSet(other)
    record, rows = other.product(rule.PRODUCT)
    if any(record["identity"].get(key) != value for key, value in journal.identity.items() if key != "manifest_sha256"):
        log(f"{other.folder.name} was labelled with other code or weights: nothing is copied")
        return
    theirs = {row["id"]: row for row in other.rows}
    chosen = [n for n in journal.todo if (row := images.rows[n])["id"] in theirs and theirs[row["id"]]["lq_sha256"] == row["lq_sha256"]
              and theirs[row["id"]]["instances"] == row["instances"]]  # fmt: skip
    for n in chosen:
        journal.add({**rows[images.ids[n]], "copied_from": other.folder.name})
    taken = set(chosen)
    journal.todo = [n for n in journal.todo if n not in taken]
    log(f"{len(chosen)} crops with the same input copied from {other.folder.name}, {len(journal.todo)} left")


def run(images, journal, reader, names, log=print):
    start = time.perf_counter()
    for number, n in enumerate(journal.todo, 1):
        journal.add(label(reader, images, images.rows[n], names)[0])
        if number in (20, 100) or number % 500 == 0 or number == len(journal.todo):
            each = (time.perf_counter() - start) / number
            log(f"{number} of {len(journal.todo)} crops, {each:.3f} s per crop ({len(names)} forwards), {each * (len(journal.todo) - number) / 3600:.2f} h left")


def check(images, rows):
    for row, found in zip(images.rows, rows, strict=True):
        if len(found["words"]) != len(row["instances"]):
            raise ValueError(f"{row['id']}: other words than in the manifest")
        if "without_target" not in found and any(word["readable"] != rule.readable(word) for word in found["words"]):
            raise ValueError(f"{row['id']}: a label is not that of the rule")


def statistics(images, rows):
    keys = ("words", "image_exact", "hidden_exact", "readable")
    table = {size: dict.fromkeys(keys, 0) for size in ("all", *common.sizes())}
    for row, found in zip(images.rows, rows, strict=True):
        if "without_target" not in found:
            for item, word in zip(row["instances"], found["words"], strict=True):
                for size in ("all", common.size_of(item)):
                    for key in keys:
                        table[size][key] += 1 if key == "words" else int(word[key])
    return {"by_size": table, "images_without_target": sum("without_target" in row for row in rows)}


def work(images, part, parts, device, load=diagnostic_run.load_model, stored=None, development=None, log=print):
    """load, stored, development: stand-ins of the tests."""
    stored = stored or stored_panel()
    names = inputs_of(images)
    journal = common.Journal(images.folder, rule.PRODUCT, identity(images, stored), images.ids, part, parts)
    copy_shared(images, journal, log)
    if journal.todo:
        reader = load(device, diagnostic_run.read_json(rule.CHECKPOINT / "checkpoint.json"), log)
        if not panel_check(reader, development or common.ImageSet(common.FOLDER / common.DEVELOPMENT), stored, log):
            log("STOPPED: this is not the reader of the diagnostic; nothing was labelled")
            return 3
        run(images, journal, reader, names, log)
        if torch.cuda.is_available():
            log(f"peak memory on the card: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB allocated, "
                f"{torch.cuda.max_memory_reserved() / 2**30:.1f} GiB reserved")  # fmt: skip
    journal.finish(lambda rows: check(images, rows), lambda rows: statistics(images, rows))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(4)
    return work(common.ImageSet(common.FOLDER / args.set), args.part, args.parts, args.device, log=lambda text: print(text, flush=True))


if __name__ == "__main__":
    sys.exit(main())
