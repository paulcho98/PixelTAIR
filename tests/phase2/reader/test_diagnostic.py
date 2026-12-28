"""diagnostic_*.py and reader_diagnostic.sh: miniature model, stored answers with made-up scores, stand-in programs. No card."""

import contextlib
import json
import math
import os
import random
import subprocess
import tempfile
from pathlib import Path

import diagnostic_confidence as confidence
import diagnostic_ladder as ladder
import diagnostic_panels as panels
import diagnostic_run as run
import diagnostic_tables as tables
import forward
import labels
import lora
import miniature
import numpy as np
import panel
import paths
import reading
import torch
import train
from PIL import Image

LAUNCHER = Path("/work/pixeltair_runs/phase2/launch/reader_diagnostic.sh")
PANEL_FOLDER = run.DEFAULT_OUTPUT  # the two milder panels as they were made


def raises(function, text, kind=BaseException):
    try:
        function()
    except kind as error:
        assert text in str(error), error
    else:
        raise AssertionError(f"Expected an error: {text}")


def folder(name):
    return Path(tempfile.mkdtemp(prefix=f"diagnostic_{name}_"))


def picture(seed):
    small = np.random.default_rng(seed).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((512, 512))


def adapted(precise):
    reader = miniature.reader()
    if precise:
        language = reader.model.language_model
        language.model.layers.float()
        language.model.norm.float()
        language.lm_head.float()
    lora.inject(reader.model, 5, rank=4, alpha=8)
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, value in lora.adapter_state(reader.model).items():
            if name.endswith("lora_B"):
                value.normal_(std=0.05, generator=generator)
    return reader


# ---------------------------------------------------------------- decoding and confidence


def test_the_decoding_is_the_existing_one():
    reader = adapted(False)
    for on in (True, False):
        lora.switch(reader.model, on)
        for seed in range(3):
            plain = reading.read_image(reader, picture(seed), max_new_tokens=12)
            mine = confidence.read_with_scores(reader, picture(seed), max_new_tokens=12)
            for key in ("answer", "token_ids", "finished", "new_tokens", "prompt_tokens"):
                assert mine[key] == plain[key], key
            assert {len(value) for value in mine["scores"].values()} == {len(mine["token_ids"])}
    assert not reader.model.language_model._forward_hooks


def test_scores_against_a_teacher_forced_pass():
    reader = adapted(True)
    record = confidence.read_with_scores(reader, picture(1), max_new_tokens=10)
    ids = [*record["token_ids"], reader.native.eos] if not record["finished"] else record["token_ids"]
    seen = {}
    handle = reader.model.language_model.lm_head.register_forward_hook(lambda m, i, o: seen.update(logits=o))
    with torch.no_grad():
        forward.answer_loss(reader, forward.encode(reader, picture(1), token_ids=ids))
    handle.remove()
    chances = seen["logits"].reshape(len(ids), -1).double().softmax(-1)
    for n, token in enumerate(record["token_ids"]):
        assert abs(record["scores"]["log_probability"][n] - math.log(chances[n, token])) < 1e-3
        assert abs(record["scores"]["entropy"][n] + float((chances[n] * chances[n].log()).sum())) < 1e-3
        assert record["scores"]["second"][n] <= record["scores"]["log_probability"][n]


def made_up(tokenizer, answer):
    """A finished record with that answer; token n has log-probability -(n + 1) / 100 and entropy n."""
    ids = [*tokenizer(answer, add_special_tokens=False)["input_ids"], 151645]
    prefix = paths.phase1("protocol").PROMPT["answer_prefix"]
    scores = {"log_probability": [-(n + 1) / 100 for n in range(len(ids))], "entropy": [float(n) for n in range(len(ids))]}
    return {"answer": prefix + answer, "token_ids": ids, "finished": True, "scores": scores, "seconds": 1.0, "new_tokens": len(ids)}


def test_word_confidence_by_hand():
    tokenizer = miniature.reader().tokenizer
    answer = labels.serialize([{"box": [10, 20, 300, 48], "text": "MUNICIPAL"}, {"box": [7, 500, 1000, 640], "text": 'Café "5" 東京 ☕️.'}])
    record = made_up(tokenizer, answer)
    predicted, words = confidence.scored_words(tokenizer, "x", record)
    assert [w["text"] for w in words] == [w["text"] for w in predicted["words"]] == ["MUNICIPAL", "Café", '"5"', "東京", "☕️."]
    pieces = [tokenizer.decode([i]) for i in record["token_ids"]]
    first = next(n for n, p in enumerate(pieces) if p.startswith("M"))
    last = first
    while '"' not in pieces[last + 1]:
        last += 1
    assert "".join(pieces[first : last + 1]) == "MUNICIPAL" and last > first
    chances = [-(n + 1) / 100 for n in range(first, last + 1)]
    word = words[0]
    assert word["text_tokens"] == len(chances) and abs(word["text_mean_log_probability"] - sum(chances) / len(chances)) < 1e-12
    assert word["text_minimum_log_probability"] == chances[-1] and word["text_first_log_probability"] == chances[0]
    assert abs(word["text_mean_entropy"] - (first + last) / 2) < 1e-12
    assert word["box_tokens"] == 9 and words[1]["box_tokens"] == 11 and words[1]["box_mean_entropy"] == words[4]["box_mean_entropy"]
    assert confidence.scored_words(tokenizer, "x", made_up(tokenizer, "[]"))[1] == []
    for text in ('a\\u00e9\\ud83d\\ude00b \\"c', "x"):  # escapes in the JSON string
        raw = '```json\n[\n\t{"bbox_2d": [1, 2, 3, 4], "text_content": "%s"}\n]\n```' % text
        assert [w["text"] for w in confidence.scored_words(tokenizer, "x", made_up(tokenizer, raw))[1]] == json.loads(f'"{text}"').split()


# ---------------------------------------------------------------- tables


def word(score, correct, size="below 16 px", matched=True):
    return {"region_counts": True, "correct": correct, "matched": matched or correct, "true_size": size if matched or correct else None,
            "text_mean_log_probability": score, "text_minimum_log_probability": score, "text_mean_entropy": -score}  # fmt: skip


def test_threshold_table_by_hand():
    words = [word(-0.1, True, "48 px and above"), word(-0.2, True), word(-0.3, False), word(-0.4, True), word(-0.5, False, matched=False)]
    words.append({**word(-0.05, False), "region_counts": False})  # the scorer drops its region: it never counts
    cell = {"true_words": 10, "true_words_below_32": 8}
    line = tables.at_threshold(words, cell, tables.PRIMARY, -0.3)
    assert (line["predictions"], line["read_exactly"], line["matched_regions"], line["matched_regions_that_keep_a_reading"]) == (3, 2, 4, 3)
    assert abs(line["precision"] - 2 / 3) < 1e-12 and line["recall"] == 0.2 and line["recall_below_32"] == 1 / 8
    assert abs(line["f1"] - 4 / 13) < 1e-12
    best = tables.best_points(words, cell, tables.PRIMARY)
    assert (best[0.75]["threshold"], best[0.75]["recall"], best[0.75]["precision"]) == (-0.4, 0.3, 0.75)
    assert (best[0.85]["threshold"], best[0.85]["recall"], best[0.85]["precision"]) == (-0.2, 0.2, 1)
    assert tables.best_points(words, cell, "negative mean entropy of the text tokens")[0.85]["recall"] == 0.2
    assert abs(tables.area(words, cell, tables.PRIMARY)["area"] - (0.1 + 0.1 + 0.1 * 0.75)) < 1e-12
    lines = tables.sweep(words, cell, tables.PRIMARY)
    assert len(lines) == 51 and lines[0]["predictions"] == 5 and lines[-1]["predictions"] == 1
    assert {x["matched_regions"] for x in lines} == {4}
    groups = tables.calibration(words, tables.PRIMARY)
    assert [(g["words"], g["correct"]) for g in groups] == [(1, 0), (1, 1), (1, 0), (1, 1), (1, 1)]
    assert tables.best_points([word(-1, False)], cell, tables.PRIMARY) == {0.75: None, 0.85: None}
    assert len(tables.sweep([], cell, tables.PRIMARY)) == 1 and tables.calibration([], tables.PRIMARY) == []
    wrong, right = tables.samples(words)
    assert [w["text_mean_log_probability"] for w in wrong] == [-0.3, -0.5] and [w["text_mean_log_probability"] for w in right] == [-0.4, -0.2, -0.1]


# ---------------------------------------------------------------- panels


def test_the_milder_panels():
    harsh = panel.panel_rows()
    development = {line for line in (paths.DEV_SPLIT / "dev_ids.txt").read_text().split()}
    for name in panels.PANELS:
        rows = panels.load(PANEL_FOLDER, name, harsh)
        assert [(r["id"], r["hq"], r["instances"]) for r in rows] == [(r["id"], r["hq"], r["instances"]) for r in harsh]
        assert all(a["lq"] != b["lq"] and Image.open(a["lq"]).size == (128, 128) for a, b in zip(rows, harsh))
        assert {r["id"] for r in rows} <= development and len(rows) == 64
        assert panels.image_of(name, rows[0]).size == (512, 512)
        raises(lambda: panels.load(PANEL_FOLDER, name, [{**harsh[0], "instances": []}, *harsh[1:]]), "other images, words or boxes")
    assert panels.load(PANEL_FOLDER, "clean", harsh) is harsh
    assert np.array_equal(panels.image_of("clean", harsh[0]), Image.open(harsh[0]["hq"]).convert("RGB"))
    assert np.unique(panels.image_of("blank", harsh[0])).tolist() == [128]


def test_the_milder_panels_are_made_again_the_same():
    output, rows = folder("panels"), panel.panel_rows()[:3]
    threads = torch.get_num_threads()
    try:
        panels.build(output, rows, log=lambda text: None)
    finally:
        torch.set_num_threads(threads)
    for name in panels.PANELS:
        for row in rows:
            a, b = (root / "panels" / name / "lq_128" / f"{row['id']}.png" for root in (output, PANEL_FOLDER))
            assert a.read_bytes() == b.read_bytes()
    raises(lambda: panels.build(output, rows), "made once")


def test_previews_of_the_panel():
    harsh = panel.panel_rows()
    rows = panels.load(PANEL_FOLDER, "preview", harsh)
    assert [{k: v for k, v in row.items() if k != "preview"} for row in rows] == harsh
    image = panels.image_of("preview", rows[0])
    assert image.size == (512, 512) and np.array_equal(image, Image.open(rows[0]["preview"]).convert("RGB"))
    raises(lambda: panels.load_previews([{**harsh[0], "lq": harsh[1]["lq"]}]), "another low-quality image")
    raises(lambda: panels.load_previews([{**harsh[0], "instances": []}]), "other words or boxes")
    raises(lambda: panels.load_previews([{**harsh[0], "id": "sa_0"}]), "no preview")
    copy, name = folder("previews"), harsh[0]["id"]
    for file in ("set.json", "previews.json", "manifest.jsonl", "previews.jsonl"):
        (copy / file).write_bytes((panels.PREVIEWS / file).read_bytes())
    (copy / "preview").mkdir()
    (copy / f"preview/{name}.png").write_bytes(Path(rows[1]["preview"]).read_bytes())
    raises(lambda: panels.load_previews(harsh[:1], copy), "has changed")
    made = json.loads((copy / "previews.json").read_text())
    made["identity"]["weights_sha256"] = "0"
    (copy / "previews.json").write_text(json.dumps(made))
    raises(lambda: panels.load_previews(harsh[:1], copy), "partial_cond_gate")


def test_changes_by_hand():
    def one(name, index, size="below 16 px", correct=True):
        return {"id": name, "true_index": index, "correct": correct, "true_size": size}

    before, after = [one("a", 0), one("a", 1, "48 px and above")], [one("a", 0), one("b", 0), one("b", 1), one("b", 2, correct=False)]
    found = tables.changes(before, after, ["a", "b", "c"])
    assert (found["gained"], found["lost"], found["change"]) == (2, 1, 1) and found["low"] <= 0 < found["high"]
    assert (lambda x: (x["gained"], x["lost"], x["change"]))(tables.changes(before, after, ["a", "b", "c"], "small")) == (2, 0, 2)


# ---------------------------------------------------------------- input ladder


def test_ladder_losses_are_those_of_the_validation():
    reader, row = adapted(False), panel.panel_rows()[1]
    images = {name: picture(n) for n, name in enumerate(ladder.INPUTS)}
    record = ladder.read_row(reader, row, images)
    memory = {"answer_head": True, "checkpointing": True}
    target = labels.target(train.as_instances(row))
    assert ladder.target_of(row) == target
    for name, image in images.items():
        stand_in = type("Panel", (), {"rows": [row], "images": [image], "targets": [target]})
        assert record[name]["mean"] == train.panel_loss(reader, stand_in, memory)["mean"]
        assert abs(sum(record[name]["loss"]) / len(record[name]["loss"]) - record[name]["mean"]) < 1e-5
    assert record["harsh"]["loss"] != record["blank"]["loss"]
    no_target = next(r for r in panel.panel_rows() if labels.target(train.as_instances(r)).answer is None)
    assert "white space" in ladder.read_row(reader, no_target, {})["without_target"]


def test_ladder_table_by_hand():
    def entry(name, size, tokens, **loss):
        return {"id": name, "index": 0, "size": size, "tokens": tokens, **{f"{k}_loss": v for k, v in loss.items()}, **{f"{k}_exact": v < 1 for k, v in loss.items()}}

    words = [entry("a", "below 16 px", 2, harsh=8.0, mild=6.0, bicubic_only=2.0, clean=0.0, blank=8.0),
             entry("b", "below 16 px", 2, harsh=9.0, mild=7.0, bicubic_only=1.0, clean=0.4, blank=8.0),
             entry("a", "48 px and above", 1, harsh=1.0, mild=0.0, bicubic_only=0.0, clean=0.0, blank=5.0)]  # fmt: skip
    lines = ladder.table(words, [])
    line = next(x for x in lines if x["input"] == "harsh" and x["size"] == "below 16 px")
    assert (line["words"], line["tokens"], line["transcript_nll"], line["below_blank"]) == (2, 4, 4.25, -0.25)
    line = next(x for x in lines if x["input"] == "clean" and x["size"] == "all")
    assert abs(line["transcript_nll"] - 0.08) < 1e-12 and line["teacher_forced_exact"] == 1 and line["share_of_the_way_to_clean"] == 1
    assert ladder.start_height(lines, "harsh") == "48 px and above" and ladder.start_height(lines, "bicubic_only") == "below 16 px"
    assert ladder.compare_models(words, words, "clean") == (0, 0, 0)


# ---------------------------------------------------------------- the program from start to end


@contextlib.contextmanager
def replaced(module, **values):
    before = {name: getattr(module, name) for name in values}
    vars(module).update(values)
    try:
        yield
    finally:
        vars(module).update(before)


def test_read_on_the_miniature():
    """Two images; the stored answers come from the existing path (reading.read_image, train.panel_loss)."""
    reader, output, log = adapted(False), folder("read"), []
    rows = panel.panel_rows()[1:3]
    (output / "panels").symlink_to(PANEL_FOLDER / "panels")
    tokens, small = {}, {"max_new_tokens": 6}
    for state in run.STATES:
        lora.switch(reader.model, state == "step_3000")
        tokens[state] = {row["id"]: reading.read_image(reader, panel.low_quality_image(row), **small)["token_ids"] for row in rows}
    lora.switch(reader.model, True)
    losses = train.panel_loss(reader, train.Panel(rows), {"answer_head": True, "checkpointing": True})
    (output / "validation.json").write_text(json.dumps({"teacher_forced_loss": losses}))
    load, empty = panels.load, {"all": dict(predictions=0, matched=0, ground_truth=0, official={"exact": 0})}
    all_rows, places = panel.panel_rows(), [1, 2]
    with replaced(panel, panel_rows=lambda: rows), \
            replaced(panels, load=lambda out, name, harsh: [load(out, name, all_rows)[n] for n in places]), \
            replaced(run.scoring, score=lambda rows, predictions: {"localized": empty}), \
            replaced(run, BUDGET=6, stored_tokens=tokens.get, stored_table=lambda state: empty, STEP_3000_READINGS=output,
                     STORED=dict.fromkeys(run.STATES, (0, 0, 0)), code_against_the_run=lambda: []):  # fmt: skip
        assert run.read(output, "cpu", list(run.PARTS), load=lambda *a: reader, log=log.append) == 0, log
        assert sum("PARITY PASSED" in line for line in log) == 3, log
        before = {p: p.stat().st_mtime_ns for p in output.glob("readings/*/raw/*.json")}
        assert len(before) == 2 * len(run.PARTS)
        # Finished: the model is not loaded again. One missing image: only that one is read.
        assert run.read(output, "cpu", list(run.PARTS), load=None, log=log.append) == 0
        gone = output / f"readings/step_3000_mild/raw/{rows[0]['id']}.json"
        gone.unlink()
        run.read(output, "cpu", ["step_3000_mild"], load=lambda *a: reader, log=log.append)
        assert {p for p, t in before.items() if p.stat().st_mtime_ns != t} == {gone}
        # Newer code: finished parts are kept, an unfinished one is refused.
        for part in ("step_3000_harsh", "step_3000_input_ladder", "step_3000_mild"):
            (output / f"readings/{part}/run.json").write_text("{}")
        assert run.read(output, "cpu", ["step_3000_harsh", "step_3000_input_ladder"], load=None, log=log.append) == 0
        assert (output / "readings/step_3000_input_ladder/run.json").read_text() == "{}"
        gone.unlink()
        raises(lambda: run.read(output, "cpu", ["step_3000_mild"], load=None, log=log.append), "other code")
        # Another answer than the stored one stops the program before the other parts.
        tokens["original"][rows[0]["id"]] = [1, 2]
        again = output / "again"
        again.mkdir()
        assert run.read(again, "cpu", ["original_harsh", "original_clean"], load=lambda *a: reader, log=log.append) == 3
        assert not (again / "readings/original_clean/raw").exists() and any("NOT THE STORED ANSWER" in line for line in log)


def test_summary_from_the_stored_answers():
    """The stored answers of both models with made-up scores: the counts must be the known ones."""
    output, draw = folder("summary"), random.Random(0)
    (output / "panels").symlink_to(PANEL_FOLDER / "panels")
    rows, tokenizer = panel.panel_rows(), miniature.reader().tokenizer
    stored = {
        "step_3000": {r["id"]: r for r in map(json.loads, (run.STEP_3000_READINGS / "raw.jsonl").read_text().splitlines())},
        "original": {row["id"]: run.read_json(run.ORIGINAL_READINGS / "raw" / f"{row['id']}.json")["spotting"][0] for row in rows},
    }
    validation = run.read_json(run.STEP_3000_READINGS / "validation.json")["teacher_forced_loss"]["per_image"]
    level = {"harsh": 4, "preview": 3, "mild": 2, "bicubic_only": 1, "clean": 0.2, "blank": 4}
    for part, (state, name) in run.PARTS.items():
        for row in rows:
            if name in run.LADDERS:
                target = ladder.target_of(row)
                record = {"without_target": target.quarantine}
                if target.answer:
                    ids, kinds = forward.answer_tokens(tokenizer, target.answer)
                    ids, kinds = [*ids, 151645], [*kinds, "syntax"]
                    record = {one: {"mean": validation[row["id"]], "token_ids": ids, "kinds": kinds, "predicted": ids,
                                    "loss": [level[one] + draw.random() for _ in ids]} for one in run.inputs_of(name)}  # fmt: skip
            else:
                record = dict(stored[state][row["id"]])
                record["scores"] = {key: [sign * draw.random() for _ in record["token_ids"]] for key, sign in (("log_probability", -1), ("entropy", 1))}
            run.write_json(output / "readings" / part / "raw" / f"{row['id']}.json", record)
    # Without the previews: five inputs. With them: a sixth, and every number of the five stays.
    parts = {f"{state}_{run.PREVIEW_LADDER}" for state in run.STATES}
    for part in parts:
        (output / "readings" / part).rename(output / part)
    run.summarize(output, tokenizer, log=lambda text: None)
    five = (output / "tables/original_input_ladder/table.csv").read_text().splitlines()
    assert "transcript NLL on previews: not read yet" in (output / "summary.md").read_text() and len(five) == 1 + 5 * 7
    for part in parts:
        (output / part).rename(output / "readings" / part)
    run.summarize(output, tokenizer, log=lambda text: None)
    six = (output / "tables/original_input_ladder/table.csv").read_text().splitlines()
    assert [line for line in six if not line.startswith("preview,")] == five and len(six) == len(five) + 7
    cells, checks = run.read_json(output / "cells.json"), run.read_json(output / "parity.json")
    assert all(check["passed"] for check in checks.values()), checks
    for state, wanted in run.STORED.items():
        cell = cells[f"{state}_harsh"]
        assert (cell["predictions"], cell["matched_regions"], cell["read_exactly"]) == wanted and cell["true_words"] == 270
        assert cell["true_words_below_32"] == 226
        assert len(run.read_json(output / f"tables/{state}_harsh/words.json")) == wanted[0]
    text = (output / "summary.md").read_text()
    assert text.index("## 1 The four answers") < text.index("## 2 Parity") and "NOT distinguishable" in text and "below blank:" in text
    assert "5 of the 64 images have no target (white space in a transcript)" in text and "optimistic" in text
    assert text.index("**(d)") < text.index("## 2 Parity") and text.count("the preview tells it MORE") == 2
    assert text.count("no change in words read is shown") == 4 and "(0 gained, 0 lost)" in text
    # A model whose parity fails gets no tables.
    path = output / f"readings/original_harsh/raw/{rows[0]['id']}.json"
    run.write_json(path, {**run.read_json(path), "token_ids": [1]})
    run.summarize(output, tokenizer, log=lambda text: None)
    assert set(run.read_json(output / "cells.json")) == {part for part in run.DECODED if part.startswith("step")}
    assert "the parity check of this model FAILED" in (output / "summary.md").read_text()


def test_outputs_stay_in_their_place():
    script = paths.HERE / "diagnostic_run.py"
    for place in ("/work/x", str(run.RUN), str(paths.OUTPUT / "panel/x"), str(paths.OUTPUT / "trees")):
        done = subprocess.run([os.sys.executable, script, "summarize", "--output", place], capture_output=True, text=True)
        assert done.returncode == 2 and "--output" in done.stderr, done.stderr


# ---------------------------------------------------------------- launcher (stand-ins, no card)


def test_launcher():
    work = folder("launcher")
    trees = work / "trees"
    for name in ("good", "reader_tree_smoke_r1"):
        (trees / name / "scripts/phase2/reader").mkdir(parents=True)
        (trees / name / "scripts/phase2/reader/diagnostic_run.py").touch()
        (trees / name / "FROZEN_INFO.txt").touch()
    python = work / "python"
    python.write_text('#!/bin/bash\necho "PROGRAM $* card=$CUDA_VISIBLE_DEVICES tmp=$TMPDIR $XDG_CACHE_HOME $TORCH_HOME $HF_HOME $CUDA_CACHE_PATH $TRITON_CACHE_DIR"\n[ "$3" != read ] && [ "$2" != read ] || exit ${CODE:-0}\n')
    python.chmod(0o755)
    environment_file = work / "env.sh"
    text = (LAUNCHER.parent / "reader_env.sh").read_text().replace("READER_OUTPUT=/storage/pixeltair_phase2_reader", f"READER_OUTPUT={work}")
    environment_file.write_text(text.replace("PY=/envs/scalesr/bin/python", f"PY={python}"))

    def launch(*arguments, used="2", running="", tree="good", **more):
        (work / "nvidia-smi").write_text(f'#!/bin/bash\ncase "$*" in *compute-apps*) echo "{running}" ;; *) echo "{used}" ;; esac\n')
        (work / "nvidia-smi").chmod(0o755)
        environment = {**os.environ, "PATH": f"{work}:{os.environ['PATH']}", "READER_ENV": str(environment_file), "TREE": str(trees / tree), **more}
        done = subprocess.run([str(LAUNCHER), *arguments], env=environment, capture_output=True, text=True)
        return done.returncode, done.stdout.strip().split("\n")

    refusals = [((card,), {}, "cards 4 to 7 only") for card in ("0", "1", "2", "3", "8", "4,5", "")]
    refusals += [(("5",), {"used": "500"}, "in use"), (("5",), {"used": "[N/A]"}, "nvidia-smi says"), (("5",), {"running": "4711"}, "compute processes"),
                 (("5",), {"tree": "reader_tree_smoke_r1"}, "in progress"), (("5",), {"tree": "missing"}, "no diagnostic_run.py"),
                 (("5",), {"TREE": str(paths.TREE)}, "must be a frozen tree"), (("5", "--only"), {}, "usage"), (("5", "mild"), {}, "usage"),
                 (("5", "--only", "step_3000_harsher"), {}, "no such part")]  # fmt: skip
    for arguments, options, reason in refusals:
        code, lines = launch(*arguments, **options)
        assert code == 1 and reason in lines[0] and lines[-1] == "READER_DIAGNOSTIC_EXIT 1", (arguments, options, lines)
        assert not any("PROGRAM" in line for line in lines)
    code, lines = launch("5", "--only", "original_preview", "step_3000_input_ladder_preview", used="499")
    programs = [line for line in lines if line.startswith("PROGRAM")]
    assert code == 0 and len(programs) == 2 and "read --device cuda:0 --only original_preview step_3000_input_ladder_preview card=5" in programs[0], lines
    assert "summarize" in programs[1] and lines[-1] == "READER_DIAGNOSTIC_EXIT 0"
    places = [part.removeprefix("tmp=") for part in programs[0].split() if "/mnt/" in part and not part.endswith(".py")]
    assert len(places) == 6 and all(part.startswith("/storage/pixeltair_phase2_tmp/reader_diagnostic/") for part in places), places
    code, lines = launch("5", CODE="3")  # parity failed: the summary is still written, and says so
    assert code == 3 and sum(line.startswith("PROGRAM") for line in lines) == 2 and lines[-1] == "READER_DIAGNOSTIC_EXIT 3"
    code, lines = launch("5", CODE="1")
    assert code == 1 and sum(line.startswith("PROGRAM") for line in lines) == 1
