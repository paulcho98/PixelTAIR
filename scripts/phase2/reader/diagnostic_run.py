"""Why does the first reader run read badly? The original reader and step 3,000 on the 64 development panel images.

    python diagnostic_run.py read --device cuda:0 [--only PART ...]    the readings (one card); goes on where it stopped
    python diagnostic_run.py summarize                                 all tables from the finished readings (CPU)

PARTS, in this order. The model is loaded once; "original" is the same model with the adapter switched off.
  <model>_harsh, _mild, _clean, _bicubic_only   free decoding with the confidence of every word (diagnostic_confidence.py)
  <model>_input_ladder                          the true answer teacher-forced under five inputs (diagnostic_ladder.py)
  <model>_preview, <model>_input_ladder_preview the same two for the generator's restorations without text (previews) of the
                                                harsh images; the second only adds a sixth input to the finished ladder
A finished part is never read again nor its folder written to, also by newer code; an unfinished one is only continued by the
code that began it.
The two harsh parts are the parity check: every answer must be the stored one token for token (step 3,000:
validation/step-03000; original: panel/original_reader/four_ways). If one is not, `read` ends with code 3, and
`summarize` writes no numbers of that model. The ladder's harsh losses of step 3,000 must be those of the validation too.
OUTPUT (default .../diagnostic_step3000): panels/ (from diagnostic_panels.py), readings/<part>/{run.json, raw/<id>.json},
tables/<part>/..., parity.json, cells.json, summary.md.
"""

import argparse
import csv
import fcntl
import json
import os
import sys
import time
from pathlib import Path

import paths  # first: it puts this tree on the path

import torch
import yaml

import diagnostic_confidence
import diagnostic_ladder as ladder
import diagnostic_panels
import diagnostic_tables as tables
import panel
import reading
import scoring

DEFAULT_OUTPUT = paths.OUTPUT / "diagnostic_step3000"
RUN = paths.OUTPUT / "runs/native_reader_lq_lora"
CHECKPOINT = RUN / "checkpoints/step-03000"
STEP_3000_READINGS = RUN / "validation/step-03000"
ORIGINAL_READINGS = paths.OUTPUT / "panel/original_reader/four_ways"
BUDGET = 768
LADDER, PREVIEW_LADDER = "input_ladder", "input_ladder_preview"
LADDERS = (LADDER, PREVIEW_LADDER)
STATES = {"step_3000": "step 3,000", "original": "original reader"}
PANELS = {"harsh": "harsh (the existing panel)", "mild": "mild", "clean": "clean", "bicubic_only": "bicubic only", "preview": "preview (restored without text)"}
PARTS = {f"{state}_{name}": (state, name) for name in ("harsh", *LADDERS, "preview", "mild", "clean", "bicubic_only") for state in STATES}
DECODED = {part: value for part, value in PARTS.items() if value[1] not in LADDERS}
STORED = {"step_3000": (135, 63, 15), "original": (14, 12, 12)}  # predictions, matched regions, read exactly
LOSS_TOLERANCE = 1e-4  # of a stored answer loss (about 0.6); the same code on the same kind of card gives the same number
READING_FILES = ("paths.py", "loading.py", "lora.py", "reading.py", "panel.py", "forward.py", "labels.py",
                 "diagnostic_confidence.py", "diagnostic_ladder.py", "diagnostic_run.py")  # fmt: skip
# What the validation of the run read and scored with: compared with the run's own record, and reported if it differs.
SHARED_WITH_THE_RUN = ("paths.py", "loading.py", "lora.py", "reading.py", "scoring.py", "panel.py", "forward.py", "labels.py")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    paths.phase1("shared").write_json(path, value)


def code_against_the_run():
    """The files of this tree that decide a reading or a score and are not the ones of the reader run."""
    from scalesr.fingerprint import file_sha256

    config = yaml.safe_load((RUN / "reader_config.yaml").read_text())
    protocol = json.loads(json.dumps(paths.phase1("protocol").description()))
    if config["protocol"] != protocol or config["budget"] != BUDGET:
        raise SystemExit("The reading protocol or the budget is not that of the run")
    if config["hashes"]["phase1_files"] != paths.phase1_hashes():
        raise SystemExit("The Phase-1 files are not those of the run")
    names = [f"scripts/phase2/reader/{name}" for name in SHARED_WITH_THE_RUN]
    names += [name for name in config["hashes"]["code"] if name.startswith("scalesr/")]
    return [name for name in names if not (paths.TREE / name).is_file()
            or file_sha256(paths.TREE / name) != config["hashes"]["code"][name]]  # fmt: skip


def inputs_of(name):
    return {LADDER: ladder.INPUTS, PREVIEW_LADDER: (ladder.PREVIEW,)}.get(name, (name,))


def identity(name, rows_of, checkpoint):
    """What decides the readings of a part; the same for a start and its continuation."""
    from scalesr.fingerprint import file_sha256

    return {
        "code": {file: file_sha256(paths.HERE / file) for file in READING_FILES},
        "phase1_files": paths.phase1_hashes(), "torch": torch.__version__, "budget": BUDGET,
        "protocol": paths.phase1("protocol").description(), "adapter_sha256": checkpoint["sha256"]["adapter.safetensors"],
        "images": {one: {row["id"]: file_sha256(row[{"clean": "hq", "preview": "preview"}.get(one, "lq")]) for row in rows_of[one]}
                   for one in inputs_of(name) if one != "blank"},
    }  # fmt: skip


def load_model(device, checkpoint, log):
    """The reader with the adapter of step 3,000 and proof that both halves are those of the run."""
    import loading
    import lora
    from scalesr.fingerprint import file_sha256

    file = CHECKPOINT / "adapter.safetensors"
    if checkpoint["step"] != 3000 or file_sha256(file) != checkpoint["sha256"]["adapter.safetensors"]:
        raise SystemExit(f"{file} is not the adapter that checkpoint.json records")
    reader = loading.load_reader(device)
    metadata = lora.load(file, reader.model)
    record, state = read_json(RUN / "reader_trainable_parameters.json"), lora.adapter_state(reader.model)
    if metadata["step"] != 3000 or metadata["config_sha256"] != checkpoint["config_sha256"]:
        raise SystemExit(f"{file} is of another step or run")
    if {name: list(value.shape) for name, value in state.items()} != record["adapter_shapes"]:
        raise SystemExit("The adapter's tensors are not the trainable parameters that the run recorded")
    if any(not value.abs().max() > 0 for value in state.values()):
        raise SystemExit("An adapter tensor is zero")
    baseline = read_json(RUN / "baseline.json")
    if lora.frozen_hashes(reader.model) != baseline["frozen_sha256"]:
        raise SystemExit("The base parameters are not those that the run was trained on")
    with lora.disabled(reader.model):
        drawn = reading.read_image(reader, paths.phase1("loader").drawn_image(), max_new_tokens=BUDGET)["token_ids"]
    if drawn != baseline["drawn_image_token_ids"]:
        raise SystemExit("With the adapter off, the drawn image is not read as at the start of the run")
    log(f"model loaded: {len(state)} adapter tensors with the recorded digest, base parameters and the reading of the "
        "drawn image (adapter off) equal to the run's baseline")  # fmt: skip
    log(json.dumps(loading.memory(device)))
    return reader


# ---------------------------------------------------------------- parity


def stored_tokens(state):
    if state == "step_3000":
        lines = (STEP_3000_READINGS / "raw.jsonl").read_text(encoding="utf-8").splitlines()
        return {record["id"]: record["token_ids"] for record in map(json.loads, lines)}
    return {path.stem: read_json(path)["spotting"][0]["token_ids"] for path in (ORIGINAL_READINGS / "raw").glob("*.json")}


def stored_table(state):
    if state == "step_3000":
        return read_json(STEP_3000_READINGS / "validation.json")["free_decoding"]["scores"]["localized"]
    return read_json(ORIGINAL_READINGS / "summary.json")["spotting"]["localized"]


def parity(state, rows, records):
    """The harsh readings of a model against the stored ones: tokens of every image, and the counts of the official rule."""
    stored = stored_tokens(state)
    if set(stored) != {row["id"] for row in rows} or set(records) != set(stored):
        raise SystemExit(f"{state}: the stored readings are not those of the panel")
    different = [name for name in stored if records[name]["token_ids"] != stored[name]]
    scores = scoring.score(rows, {name: reading.prediction(name, record) for name, record in records.items()})

    def counts(table):
        return {size: [line["ground_truth"], line["predictions"], line["matched"], line["official"]["exact"]] for size, line in table.items()}

    line, same = scores["localized"]["all"], counts(scores["localized"]) == counts(stored_table(state))
    numbers = (line["predictions"], line["matched"], line["official"]["exact"])
    return {
        "images": len(rows), "images_with_other_tokens": different, "tokens": sum(map(len, stored.values())),
        "predictions_matched_exact": list(numbers), "stored_predictions_matched_exact": list(STORED[state]),
        "counts_equal_at_every_word_size": same, "passed": not different and same and numbers == STORED[state],
    }  # fmt: skip


def parity_line(state, result):
    word = "PASSED" if result["passed"] else "FAILED"
    return (f"PARITY {word}, {STATES[state]} on the harsh panel: {result['images'] - len(result['images_with_other_tokens'])} of "
            f"{result['images']} answers identical token for token ({result['tokens']} stored tokens); predictions / matched regions / read "
            f"exactly {result['predictions_matched_exact']}, stored {result['stored_predictions_matched_exact']}")  # fmt: skip


def loss_parity(records):
    """The ladder's harsh losses of step 3,000 against the teacher-forced losses of the validation, image by image."""
    stored = read_json(STEP_3000_READINGS / "validation.json")["teacher_forced_loss"]
    mine = {name: record["harsh"]["mean"] for name, record in records.items() if "without_target" not in record}
    without = {name: record["without_target"] for name, record in records.items() if "without_target" in record}
    same = mine.keys() == stored["per_image"].keys() and without == stored["without_target"]
    largest = max(abs(mine[name] - stored["per_image"][name]) for name in mine) if same else None
    return {"images": len(mine), "images_without_target": len(without), "same_images": same, "largest_difference": largest,
            "mean": sum(mine.values()) / len(mine), "stored_mean": stored["mean"], "passed": same and largest <= LOSS_TOLERANCE}  # fmt: skip


def loss_parity_line(result):
    return (f"LOSS PARITY {'PASSED' if result['passed'] else 'FAILED'}, step 3,000, true answers on the harsh panel: mean {result['mean']:.6f}, stored "
            f"{result['stored_mean']:.6f}; largest difference of one of {result['images']} images {result['largest_difference']}")  # fmt: skip


# ---------------------------------------------------------------- readings


def records_of(output, part, rows):
    """{id: record}, or None if the part is unfinished."""
    files = {row["id"]: output / "readings" / part / "raw" / f"{row['id']}.json" for row in rows}
    return {name: read_json(path) for name, path in files.items()} if all(p.exists() for p in files.values()) else None


def read(output, device, parts, load=load_model, log=print):
    """load: how the model is loaded (the tests give a stand-in)."""
    import lora

    harsh = panel.panel_rows()
    rows_of = {one: diagnostic_panels.load(output, one, harsh) for part in parts for one in inputs_of(PARTS[part][1])}
    checkpoint = read_json(CHECKPOINT / "checkpoint.json")
    changed = code_against_the_run()
    log("code of the readings and scores: " + (f"NOT that of the run in {changed}" if changed else "that of the run"))
    locks = []
    for part in parts:
        folder = output / "readings" / part
        folder.mkdir(parents=True, exist_ok=True)
        locks.append(open(folder / ".lock", "w"))
        try:
            fcntl.flock(locks[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(f"{part} is being read by another process") from None
        if records_of(output, part, harsh) is not None:
            log(f"{part}: finished before, kept as it is")
            continue
        panel.write_once(folder / "run.json", identity(PARTS[part][1], rows_of, checkpoint))
    reader = None
    if any(records_of(output, part, harsh) is None for part in parts):
        reader = load(device, checkpoint, log)
    for part in parts:
        state, name = PARTS[part]
        raw, start = output / "readings" / part / "raw", time.perf_counter()
        stored = stored_tokens(state) if name == "harsh" else None
        for number, row in enumerate(harsh, 1):
            path = raw / f"{row['id']}.json"
            if path.exists():
                continue
            images = {one: diagnostic_panels.image_of(one, rows_of[one][number - 1]) for one in inputs_of(name)}
            lora.switch(reader.model, state == "step_3000")
            if name in LADDERS:
                record = ladder.read_row(reader, row, images, inputs_of(name))
            else:
                record = diagnostic_confidence.read_with_scores(reader, images[name], max_new_tokens=BUDGET)
            write_json(path, record)
            note = "" if stored is None or record["token_ids"] == stored[row["id"]] else "  NOT THE STORED ANSWER"
            if note or number % 8 == 0:
                log(f"{part}: {number} of {len(harsh)} images, {time.perf_counter() - start:.0f} s{note}")
        passed = True
        if name == "harsh":
            result = parity(state, harsh, records_of(output, part, harsh))
            passed = result["passed"]
            log(parity_line(state, result))
        elif part == f"step_3000_{LADDER}":
            result = loss_parity(records_of(output, part, harsh))
            passed = result["passed"]
            log(loss_parity_line(result))
        if not passed:
            log("STOPPED: this is not the stored behaviour of the model; the raw records are kept, its tables are not written")
            return 3
    return 0


# ---------------------------------------------------------------- summary


def write_csv(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}")
    with open(partial, "w", newline="", encoding="utf-8") as handle:
        table = csv.DictWriter(handle, list(lines[0]))
        table.writeheader()
        table.writerows(lines)
    os.replace(partial, path)


def summarize(output, tokenizer=None, log=print):
    if tokenizer is None:
        from transformers import Qwen2TokenizerFast

        tokenizer = Qwen2TokenizerFast.from_pretrained(paths.BASE_MODEL, local_files_only=True)
    harsh, checks, cells, words, steps, missing = panel.panel_rows(), {}, {}, {}, {}, {}
    for state in STATES:
        records = records_of(output, f"{state}_harsh", harsh)
        checks[state] = parity(state, harsh, records) if records else None
    records = records_of(output, f"step_3000_{LADDER}", harsh)
    checks["loss"] = loss_parity(records) if records else None
    for part, (state, name) in PARTS.items():
        if not checks[state] or not checks[state]["passed"]:
            missing[part] = "held back: the parity check of this model " + ("FAILED" if checks[state] else "is not finished")
            continue
        records = records_of(output, part, harsh)
        if records is None:
            missing[part] = "not read yet"
            continue
        if name == PREVIEW_LADDER:  # it is a column of the ladder
            if state not in steps:
                missing[part] = "held back: the input ladder of this model is " + missing[f"{state}_{LADDER}"]
            continue
        folder = output / "tables" / part
        if name == LADDER:
            if state == "step_3000" and not checks["loss"]["passed"]:
                missing[part] = "held back: the loss parity FAILED"
                continue
            previews = records_of(output, f"{state}_{PREVIEW_LADDER}", harsh)
            if previews is not None:
                records = ladder.joined(records, previews)
            found, classes, without = ladder.collect(harsh, records, tokenizer)
            steps[state] = {"words": found, "table": ladder.table(found, classes), "without_target": without}
            write_csv(folder / "words.csv", found)
            write_csv(folder / "table.csv", steps[state]["table"])
            continue
        found = {row["id"]: diagnostic_confidence.scored_words(tokenizer, row["id"], records[row["id"]]) for row in harsh}
        words[part], cells[part] = tables.scored(harsh, {k: v[0] for k, v in found.items()}, {k: v[1] for k, v in found.items()})
        for key in ("seconds", "new_tokens"):
            cells[part][key] = sum(record[key] for record in records.values())
        write_json(folder / "words.json", words[part])
        lines = [line for score in tables.SCORES for line in tables.sweep(words[part], cells[part], score)]
        write_csv(folder / "sweep.csv", [{**line, "chosen_and_reported_on": "the same 64 development images (optimistic)"} for line in lines])
        groups = [line for score in tables.SCORES for line in tables.calibration(words[part], score)]
        if groups:
            write_csv(folder / "calibration.csv", groups)
    write_json(output / "parity.json", checks)
    write_json(output / "cells.json", {
        part: {**cell, "confidence": {score: {"best": {str(bar): line for bar, line in tables.best_points(words[part], cell, score).items()},
                                              **tables.area(words[part], cell, score)} for score in tables.SCORES}}
        for part, cell in cells.items()})  # fmt: skip
    text = "\n".join(markdown(checks, cells, words, steps, missing)) + "\n"
    paths.phase1("shared").evalcommon.write_text(output / "summary.md", text)
    log(text.split("## 5 ")[0])


def number(value):
    return "-" if value is None else f"{value:.2f}"


def with_interval(low_mid_high):
    middle, low, high = low_mid_high
    return "-" if middle is None else f"{middle:+.2f} [{low:+.2f}, {high:+.2f}]"


def line_of(steps, state, name, size="all"):
    return next(x for x in steps[state]["table"] if x["input"] == name and x["size"] == size)


def answers(cells, words, steps, missing):
    """The four questions, answered with the numbers and by fixed rules; what the rule cannot show is said."""
    out = ["## 1 The four answers", "",
           "NLL: mean negative log-likelihood per transcript token of the true words, true answer teacher-forced; lower is better. Brackets: "
           "95 % interval from drawing the images anew. Blank: a grey image.", ""]  # fmt: skip
    for state, title in STATES.items():
        if state not in steps:
            out += [f"- {title}: {missing[f'{state}_{LADDER}']}"]
    if set(steps) != set(STATES):
        return [*out, "", *preview_answer(cells, words, steps, missing)]
    out += ["**(a) Does the harsh input tell the reader the letters?**", ""]
    for state, title in STATES.items():
        for size in ("all", scoring.BELOW_32):
            harsh, blank, clean = (line_of(steps, state, name, size) for name in ("harsh", "blank", "clean"))
            low, high = harsh["below_blank_low"], harsh["below_blank_high"]
            word = "NOT distinguishable from a blank image" if low <= 0 <= high else "below blank" if low > 0 else "ABOVE blank (worse than no image)"
            out += [f"- {title}, {'all words' if size == 'all' else size}: harsh {number(harsh['transcript_nll'])}, blank {number(blank['transcript_nll'])}, "
                    f"clean {number(clean['transcript_nll'])}; harsh is {with_interval((harsh['below_blank'], low, high))} below blank: {word}; "
                    f"it goes {percent(harsh['share_of_the_way_to_clean'])} % of the way from blank to clean."]  # fmt: skip
    out += ["", "A harsh NLL at the blank level says that THIS reader takes no letters from the input. It does not prove that the input has "
            "none: a reader with trained vision layers could find some.", "", "**(b) Does step 3,000 still read clean text?**", ""]  # fmt: skip
    middle, low, high = ladder.compare_models(steps["step_3000"]["words"], steps["original"]["words"], "clean")
    word = "step 3,000 is WORSE: training damaged reading" if low > 0 else "step 3,000 is better: the skill is intact" if high < 0 else \
        "no difference shown: the skill looks intact"  # fmt: skip
    exact = {state: percent(line_of(steps, state, "clean")["teacher_forced_exact"]) for state in STATES}
    out += [f"- Clean NLL: step 3,000 {number(line_of(steps, 'step_3000', 'clean')['transcript_nll'])}, original "
            f"{number(line_of(steps, 'original', 'clean')['transcript_nll'])}; difference {with_interval((middle, low, high))}: {word}. "
            f"Words with every token most likely: {exact['step_3000']} % against {exact['original']} %."]  # fmt: skip
    free = {state: cells.get(f"{state}_clean") for state in STATES}
    out += ["- Free decoding of the clean images: " + "; ".join(
        f"{STATES[state]} " + (missing[f"{state}_clean"] if cell is None else
                               f"reads {cell['read_exactly']} of {cell['true_words']} exactly, precision {percent(cell['precision'])} %, "
                               f"{cell['matched_regions']} regions matched") for state, cell in free.items()) + "."]  # fmt: skip
    out += ["", "**(c) From which word height does an input carry the letters?**", "",
            "Rule: the smallest height bin from which on, in it and every larger bin, the NLL is below blank (whole interval) and at least halfway "
            "from blank to clean.", ""]  # fmt: skip
    for state, title in STATES.items():
        found = {name: ladder.start_height(steps[state]["table"], name) for name in ladder.inputs_in(steps[state]["words"][0]) if name not in ("clean", "blank")}
        out += [f"- {title}: " + "; ".join(f"{ladder.TITLES[name]}: {'in no bin' if size is None else size}" for name, size in found.items()) + "."]
    return [*out, "", *preview_answer(cells, words, steps, missing)]


def preview_answer(cells, words, steps, missing):
    """(d) What each model reads on the previews against the harsh images, by free decoding and with the true answer given."""
    out = ["**(d) Does the reader read more on previews, or does it only find more regions and write more wrong words?**", "",
           "Preview: the generator partial_cond_gate (averaged weights, step 5,000) restores the harsh image without any text; same images, words "
           "and boxes. The reader enlarges the 512x512 restoration to 1024x1024 (Lanczos) like every other input.", ""]  # fmt: skip
    harsh_ids = [row["id"] for row in panel.panel_rows()]
    header = ["model, input", "predictions", "located regions", "read exactly", "wrong words", "precision %", "recall %", "recall below 32 px %"]
    body, verdicts = [], []
    for state, title in STATES.items():
        first, second = f"{state}_harsh", f"{state}_preview"
        for part, name in ((first, "harsh"), (second, "preview")):
            cell = cells.get(part)
            body.append([f"{title}, {name}", missing[part], *["-"] * (len(header) - 2)] if cell is None else
                        [f"{title}, {name}", cell["predictions"], cell["matched_regions"], cell["read_exactly"], cell["predictions"] - cell["read_exactly"],
                         percent(cell["precision"]), percent(cell["recall"]), percent(cell["recall_below_32"])])  # fmt: skip
        if first in cells and second in cells:
            a, b = cells[first], cells[second]
            for size in ("all", "small"):
                change = tables.changes(words[first], words[second], harsh_ids, size)
                word = "reads MORE" if change["low"] > 0 else "reads FEWER" if change["high"] < 0 else "no change in words read is shown"
                verdicts.append(f"- {title}, {'all words' if size == 'all' else scoring.BELOW_32}, free decoding: {change['change']:+d} read exactly "
                                f"[{change['low']:+.0f}, {change['high']:+.0f}] ({change['gained']} gained, {change['lost']} lost): {word}.")  # fmt: skip
            wrong = [cell["predictions"] - cell["read_exactly"] for cell in (a, b)]
            verdicts.append(f"- {title}, free decoding: located regions {a['matched_regions']} -> {b['matched_regions']}, wrong words {wrong[0]} -> {wrong[1]}.")
        if state in steps and "preview" in ladder.inputs_in(steps[state]["words"][0]):
            middle, low, high = ladder.compare_inputs(steps[state]["words"], "harsh", "preview")
            word = "the preview tells it MORE of the letters" if low > 0 else "the preview tells it LESS" if high < 0 else "no difference shown"
            verdicts.append(f"- {title}, true answer given: transcript NLL is {with_interval((middle, low, high))} lower on previews: {word}.")
    out += [*tables.lines_of(header, body), *verdicts, ""]
    lines = []
    for state, title in STATES.items():
        if state not in steps or "preview" not in ladder.inputs_in(steps[state]["words"][0]):
            part = f"{state}_{PREVIEW_LADDER}"
            out += [f"{title}, transcript NLL on previews: {missing.get(part, 'not read yet')}", ""]
            continue
        for size in ladder.sizes():
            values = [line_of(steps, state, name, size) for name in ("harsh", "preview", "clean", "blank")]
            change = ladder.compare_inputs(steps[state]["words"], "harsh", "preview", size)
            lines.append([title, size, values[0]["words"], *(number(x["transcript_nll"]) for x in values), with_interval(change)])
    if lines:
        out += tables.lines_of(["model", "word height", "words", "harsh NLL", "preview NLL", "clean NLL", "blank NLL", "harsh minus preview (positive: preview better)"], lines)
    return out


def ladder_section(steps, missing):
    out = ["## 4 Input ladder: the true answer teacher-forced under every input", ""]
    for state, title in STATES.items():
        out += [f"### {title}", ""]
        if state not in steps:
            out += [missing[f"{state}_{LADDER}"], ""]
            continue
        names = ladder.inputs_in(steps[state]["words"][0])
        compared = [name for name in names if name not in ("clean", "blank")]
        reasons = sorted(set(steps[state]["without_target"].values()))
        out += [f"{len(steps[state]['without_target'])} of the 64 images have no target ({', '.join(reasons)}) and are left out, as in the validation.", ""]
        body = [[ladder.TITLES[name], *(number(line_of(steps, state, name)[f"{kind}_nll"]) for kind in ("syntax", "coordinate", "transcript"))]
                for name in names]  # fmt: skip
        out += tables.lines_of(["input", "syntax NLL per token", "coordinate NLL", "transcript NLL"], body)
        header = ["word height", "words", "tokens", *(f"{ladder.TITLES[name]}: NLL; every token most likely %" for name in names),
                  *(f"{ladder.TITLES[name]} below blank" for name in compared)]  # fmt: skip
        body = []
        for size in ladder.sizes():
            lines = [line_of(steps, state, name, size) for name in names]
            body.append([size, lines[0]["words"], lines[0]["tokens"], *(f"{number(x['transcript_nll'])}; {percent(x['teacher_forced_exact'])}" for x in lines),
                         *(with_interval((x["below_blank"], x["below_blank_low"], x["below_blank_high"])) for x in lines if x["input"] in compared)])  # fmt: skip
        out += tables.lines_of(header, body)
    return out


def markdown(checks, cells, words, steps, missing):
    title = {part: f"{STATES[state]}, {PANELS[name]}" for part, (state, name) in DECODED.items()}
    out = ["# Why the first reader run reads badly: step 3,000 against the original reader, 64 development images", ""]
    out += answers(cells, words, steps, missing)
    out += ["## 2 Parity with the stored readings", ""]
    out += [f"- {parity_line(state, checks[state])}" if checks[state] else f"- {STATES[state]}: not finished" for state in STATES]
    out += [f"- {loss_parity_line(checks['loss'])}" if checks["loss"] else "- loss parity: not finished"]
    out += ["", "## 3 Free decoding (official text rule, regions matched at overlap above 0.5, nothing filtered)", ""]
    header = ["model, panel", "predictions", "matched regions", "of them below 32 px", "read exactly", "precision %", "recall %",
              "recall below 32 px %", "answers parsed / unparseable / unfinished"]  # fmt: skip
    body = []
    for part in DECODED:
        cell = cells.get(part)
        body.append([title[part], missing[part], *["-"] * (len(header) - 2)] if cell is None else
                    [title[part], cell["predictions"], f"{cell['matched_regions']} of {cell['true_words']}",
                     f"{cell['matched_regions_below_32']} of {cell['true_words_below_32']}",
                     f"{cell['read_exactly']} ({cell['read_exactly_below_32']} below 32 px)", percent(cell["precision"]), percent(cell["recall"]),
                     percent(cell["recall_below_32"]), f"{cell['parsed']} / {cell['unparseable']} / {cell['unfinished']}"])  # fmt: skip
    out += tables.lines_of(header, body)
    out += ["An unparseable or unfinished answer counts as no words. How the mild and bicubic images were made: panels/<name>/panel.json.", ""]
    out += ladder_section(steps, missing)
    out += ["## 5 Leaving out words of low confidence", "",
            "CHOSEN AND REPORTED ON THE SAME 64 IMAGES: optimistic; a threshold taken from here has to be confirmed on other development "
            "images. A word below the threshold counts as no reading; its region stays located, so the matched regions are those of the "
            "unfiltered answer by definition. The best points are searched over every distinct score, not only the percentiles. The "
            "confidence is that of the model given what it has written so far, not a probability that the word is right.", ""]  # fmt: skip
    for part in cells:
        out += tables.confidence_section(title[part], words[part], cells[part], True)
    out += ["## 6 Sample predictions", "", "Height: short side of the true word's region in the 512 frame.", ""]
    for part in cells:
        out += tables.sample_section(title[part], words[part])
    return out


percent = tables.percent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("read", "summarize"))
    parser.add_argument("--device", help="cuda:N, for read")
    parser.add_argument("--only", nargs="+", choices=tuple(PARTS), default=tuple(PARTS), metavar="PART", help=", ".join(PARTS))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if paths.OUTPUT.resolve() not in output.parents:
        parser.error(f"--output lies below {paths.OUTPUT}")
    if any(output == folder or folder in output.parents for folder in (paths.OUTPUT / "runs", paths.OUTPUT / "trees", paths.OUTPUT / "panel")):
        parser.error("--output is a folder of its own")
    torch.set_num_threads(4)
    if args.command == "summarize":
        return summarize(output)
    if not args.device:
        parser.error("read needs --device")
    return read(output, args.device, [part for part in PARTS if part in args.only], log=lambda text: print(text, flush=True))


if __name__ == "__main__":
    sys.exit(main())
