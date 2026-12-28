"""Partial guidance: which words the OCR loss supervises in the trainer, and the record of it."""

import contextlib
import functools
import io
import json
import logging
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from gpu_training import cards_are_free
from omegaconf import OmegaConf
from recording import check_audit, check_interventions, positions, read_log
from test_conditioning import patched, raises
from test_data import script, write_dataset
from test_reports import configured, patched_environment, validation_of
from test_trainer import cell, fails, faulty
from tiny_training import run
from torch.distributed.utils import _to_kwargs

import scalesr.trainer
from scalesr.data.satext import read_image
from scalesr.logbook import Audit
from scalesr.models import text as text_module

DIRECTORY = tempfile.TemporaryDirectory()
GATES = ("all", "random_matched", "hinted")
WORDS = ("ONE", "Café", "two", "Three", "4", "five")  # the second is neither hinted nor supervised


@functools.lru_cache(maxsize=1)
def audits():
    return script("phase2/training/compare_audits")


@functools.lru_cache(maxsize=1)
def words():
    folder = Path(DIRECTORY.name) / "words"
    folder.mkdir()
    return write_dataset(folder, 16, WORDS)


def gated(gate, name, steps=4):
    config = cell("unused", ocr=0.1, steps=steps, mode="branch", visibility="bind", max_instances=2)
    config.paths.output_dir = str(Path(DIRECTORY.name) / name)
    config.paths.train_data, config.data.exclude_ids = str(words()), None
    config.text.prompt_dropout, config.text.instance_dropout = 0.2, 0.4
    config.loss.ocr.max_instances, config.loss.ocr.gate = 3, gate
    return config


def lines_of(config):
    text = (Path(config.paths.output_dir) / "ocr_audit/rank-0.jsonl").read_text()
    return [json.loads(line) for line in text.splitlines()]


def defined(gate, seed, step, micro_batch, rank, images):
    """Section 1.1 of the specification of phase 2, written out for images with WORDS."""
    origin = seed + (step - 1) * 1000003 + micro_batch * 1009 + rank
    dropout, cap, matched = (random.Random(origin + n) for n in (777767777, 888878888, 999989999))
    result = {name: [] for name in ("kept", "hinted", "common", "supervised", "eligible")}
    for _ in range(images):
        kept = []
        if dropout.random() >= 0.2:
            kept = [n for n in range(6) if dropout.random() >= 0.4]
        hinted = [n for n in kept if n != 1][:2]
        common = sorted(cap.sample([0, 2, 3, 4, 5], 3))
        both = [n for n in common if n in hinted]
        supervised = {
            "all": common,
            "hinted": both,
            "random_matched": sorted(matched.sample(common, len(both))),
        }[gate]
        for name, value in zip(result, (kept, hinted, common, supervised, 5)):
            result[name].append(value)
    return result


def test_gates_in_the_trainer():
    """The three gates train on the same images, hints and common words, drawn as specified."""
    folders, seen = [], []
    for gate in GATES:
        config = gated(gate, f"gate_{gate}")
        record = run(config, keep=True)
        check_interventions(config, record)
        lines = lines_of(config)
        for line, (_, targets, _) in zip(lines, record.batches, strict=True):
            files = [words() / f"images/{name}.jpg" for name in line["ids"]]
            assert all(torch.equal(target, read_image(file)) for target, file in zip(targets, files, strict=True))
        assert [(line["step"], line["micro_batch"]) for line in lines] == [(1 + n // 2, n) for n in range(8)]
        for line in lines:
            wanted = defined(gate, config.train.seed, line["step"], line["micro_batch"], 0, 2)
            assert {name: line[name] for name in wanted} == wanted, line
        assert {name for line in lines for name in line["ids"]} == {f"im_{n}" for n in range(16)}
        for step in read_log(config):
            assert step["ocr_eligible"] == 10 and step["ocr_set"] == 6
            assert step["ocr_count"] == (6 if gate == "all" else step["ocr_hinted"])
        folders.append(config.paths.output_dir)
        seen.append(lines)
    kept = [items for line in seen[0] for items in line["kept"]]
    assert any(not items for items in kept) and any(len(items) > 2 for items in kept)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        assert audits().compare(folders[::-1])
    total = sum(len(items) for line in seen[2] for items in line["supervised"])
    assert printed.getvalue().count(f"'ocr_hinted': {total}, ") == 3
    assert printed.getvalue().count(f"'ocr_count': {total}}}") == 2


def test_recorder_detects_wrong_gates():
    """The audit is compared with what the generator was given and with the crops that were cut out."""
    select = text_module.select_instances

    class Unused(scalesr.trainer.Gate):
        """Records a choice, but every common instance is supervised."""

        def __call__(self, eligible, common):
            super().__call__(eligible, common)
            return set(common)

    class Other(scalesr.trainer.Gate):
        def __init__(self, name, hinted, rng):
            super().__init__("all", hinted, rng)

    def uncapped(kept, config, size):
        return kept

    for number, (patches, message) in enumerate(
        (
            ({"Gate": Unused}, "the audit does not show what was supervised"),
            ({"Gate": Other}, "not the gate hinted"),
            ({"hinted_instances": uncapped}, "the audit does not show what was hinted"),
        )
    ):
        config = gated("hinted", f"wrong_{number}", steps=2)
        with faulty(**patches):
            record = run(config)
        fails(lambda: check_interventions(config, record), message)
    # What check_interventions says about numbers that are wrong in the record itself.
    config = gated("hinted", "wrong_numbers", steps=2)
    record = run(config)
    check_interventions(config, record)
    record.micro[1]["ocr"][0]["ocr_set"] += 1
    fails(lambda: check_interventions(config, record), "the counts are not those of")
    record.micro[1]["losses"]["ves"] = float("nan")
    fails(lambda: check_interventions(config, record), "micro-batch 1 is not finite")
    config = gated("hinted", "wrong_order", steps=2)
    with patched(text_module, "select_instances", lambda *args: select(*args)[::-1]):
        record = run(config)
    fails(lambda: check_interventions(config, record), "tokens are not those of the hinted instances")


def test_validation_is_not_gated():
    """The loss terms of a validation are those of all its words, whatever the gate of the training."""
    found = []
    for gate in GATES:
        config = configured("bind_ocr_loss", "unused")
        config.loss.ocr.gate, config.text.instance_dropout = gate, 0.4
        validation = validation_of(config)
        low, target = validation.inputs[1][None], validation.targets[1][None]
        found.append(validation.terms(1, low, torch.zeros(()), target))
    assert found[0] == found[1] == found[2] and found[0]["ocr_ce"] > 0 and found[0]["ocr_feat"] > 0


def test_audit_that_cannot_be_written():
    """A full disk: one message, no further line, and the training is complete."""
    config, messages, write = gated("hinted", "full", steps=2), [], Audit.write

    def full(self, row):
        if row["step"] == 2:
            raise OSError(28, "No space left on device")
        write(self, row)

    logger = logging.getLogger("scalesr")
    with (
        patched(Audit, "write", full),
        patched(logger, "warning", lambda text, *args: messages.append(text % args)),
    ):
        record = run(config)
    assert len(read_log(config)) == 2
    assert (Path(config.paths.output_dir) / "weights/ema-step-0002.safetensors").is_file()
    assert [line["step"] for line in lines_of(config)] == [1, 1]
    assert [message for message in messages if "training goes on" in message] == [
        "The record ocr_audit/rank-0.jsonl is switched off, training goes on: OSError: "
        "[Errno 28] No space left on device"
    ]
    fails(lambda: check_audit(config, record), "not one audit line per micro-batch")
    # The folder cannot be made: its parent does not exist.
    audit = Audit(Path(DIRECTORY.name) / "nowhere", 3, logging.Logger("audit"), resumed_from=1)
    audit.append({"step": 2})
    assert not audit.recording and not audit.path.exists()


def test_audit_of_a_resumed_run():
    config = gated("hinted", "resumed", steps=2)
    run(config)
    config.train.max_steps = 3
    run(config, resume=True)
    lines = lines_of(config)
    assert [line.get("step") for line in lines] == [1, 1, 2, 2, None, 3, 3]
    assert lines[4] == {"resumed_from": 2}
    output = Path(config.paths.output_dir)
    path = output / "ocr_audit/rank-0.jsonl"
    assert audits().read_lines(path) == ([*lines[:4], *lines[5:]], [2])
    assert audits().settings(output).train.max_steps == 3
    # It went on where it had ended: no step was repeated, and the folder names the resume.
    assert audits().rewinds(output) == [] and not list(audits().history_problems(output, {0: [2]}))
    assert "[], process 0 from [], the run folder shows [2]" in next(audits().history_problems(output, {0: []}))
    # The last checkpoint of the trainer is the evidence that a run is finished.
    assert not list(audits().finished(output, 3))
    assert list(audits().finished(output, 4)) == [
        "no state/step-0004/complete",
        "no weights/ema-step-0004.safetensors",
    ]
    # As if its last checkpoint had failed: resumed from step 2 again, so that step 3 is repeated.
    (output / "state/step-0003").rename(output / "failed")
    run(config, resume=True)
    assert audits().rewinds(output) == [2] and audits().read_lines(path)[1] == [2, 2]
    assert len(audits().read_lines(path)[0]) == 6
    assert not list(audits().history_problems(output, {0: [2, 2]}))


def in_two_processes(config, name, *mode):
    """The run of tiny_training.py in two processes, where DDP copies the instances as on cards."""
    path = Path(DIRECTORY.name) / f"{name}.yaml"
    OmegaConf.save(config, path)
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2"]
    environment = {**os.environ, "ACCELERATE_USE_CPU": "true", "OMP_NUM_THREADS": "2"}
    command += [str(Path(__file__).with_name("tiny_training.py")), str(path), *mode]
    return subprocess.run(command, env=environment, capture_output=True, text=True)


def test_two_processes_draw_as_specified():
    """All three generators of the second process, against the definition; the replay of the draw too."""
    config = gated("random_matched", "two", steps=2)
    done = in_two_processes(config, "two")
    assert done.returncode == 0, done.stderr[-3000:]
    for rank in (0, 1):
        file = Path(config.paths.output_dir) / f"ocr_audit/rank-{rank}.jsonl"
        lines, resumed = audits().read_lines(file)
        assert len(lines) == 4 and not resumed
        for line in lines:
            assert line["rank"] == rank
            wanted = defined("random_matched", 123, line["step"], line["micro_batch"], rank, 2)
            assert {name: line[name] for name in wanted} == wanted, line
            assert not list(audits().gate_problems("random_matched", 123, (2, 3), line))
        assert any(list(audits().gate_problems("random_matched", 124, (2, 3), line)) for line in lines)


def test_smoke_in_two_processes():
    """The GPU smoke of a phase 2 cell from its start to its end, in the layout of the training runs."""
    config = gated("hinted", "smoke_two", steps=2)
    config.data.batch_size, config.text.prompt_device = 1, ["cpu", "cpu"]
    done = in_two_processes(config, "smoke_two", "smoke")
    assert done.returncode == 0, done.stderr[-3000:]
    output = Path(config.paths.output_dir)
    for rank in (0, 1):
        lines, _ = audits().read_lines(output / f"ocr_audit/rank-{rank}.jsonl")
        assert len(lines) == 4 and any(line["kept"][0] for line in lines), lines
        assert f"process {rank}, with the recorder: " in done.stdout
    assert [path.name for path in output.glob("smoke-rank-*")] == ["smoke-rank-1-passed"]


def test_smoke_waits_for_the_other_processes():
    """The first process compares the weights on a card that the others may use until they are done."""
    folder = Path(DIRECTORY.name) / "waiting"
    folder.mkdir()
    with patched_environment(RANK="0", WORLD_SIZE="1"):
        cards_are_free(folder, seconds=0)
    for rank in ("1", "2"):
        with patched_environment(RANK="0", WORLD_SIZE="3"):
            try:
                cards_are_free(folder, seconds=0)
            except TimeoutError as error:
                assert str([n for n in (1, 2) if n >= int(rank)]) in str(error), error
            else:
                raise AssertionError("did not wait")
        with patched_environment(RANK=rank, WORLD_SIZE="3"):
            cards_are_free(folder, seconds=0)
    with patched_environment(RANK="0", WORLD_SIZE="3"):
        cards_are_free(folder, seconds=0)


def test_two_processes_with_other_instances():
    """The model is given other instances than the audit says, in the copies that DDP makes."""
    config = gated("hinted", "other_instances", steps=1)
    done = in_two_processes(config, "other_instances", "other_instances")
    assert done.returncode and "the audit does not show what was kept" in done.stderr, done.stderr[-3000:]


def test_positions_of_copies():
    """The copies are those of DDP itself; two annotations here have the same content."""

    def annotation(text, x):
        return {"text": text, "polygon": np.array([[x, 0], [x + 9, 0], [x + 9, 9], [x, 9]], np.float32)}

    batch = [[annotation("a", 0), annotation("b", 20), annotation("a", 0)], [], [annotation("a", 0)]]
    copies = _to_kwargs((), {"instances": batch}, torch.device("cpu"), False)[1][0]["instances"]
    assert [len(items) for items in copies] == [3, 0, 1] and copies[0][0] is not batch[0][0]
    assert positions(batch, copies) == [[None] * 3, [], [None]]  # without DDP a copy is a foreign object
    assert positions(batch, batch) == positions(batch, copies, copied=True) == [[0, 1, 2], [], [0]]
    first, second, third = copies[0]
    given = [[third, first], [], []]
    assert positions(batch, given, copied=True) == [[2, 0], [], []]
    # Of another image, with another text, and with another polygon of the same content.
    given = [[copies[2][0], {**second, "text": "a"}, {**first, "polygon": first["polygon"].copy()}], [], []]
    assert positions(batch, given, copied=True) == [[None] * 3, [], []]


def written(name, change=None, hints=2, dropped=True, processes=2, resumes=None, missing=()):
    """Three runs of six steps made without a trainer; change(gate, rank, lines) puts a fault in.

    resumes: per gate the steps from which train.log and config.resume-*.yaml say that it was resumed,
    after step 6 each time. missing: files that the hinted run does not have.
    """
    folders = []
    for gate in GATES:
        folder = Path(DIRECTORY.name) / f"written_{name}" / gate
        (folder / "ocr_audit").mkdir(parents=True)
        options = {
            "loss": {"ocr": {"gate": gate, "max_instances": 3}},
            "text": {"max_instances": hints, "prompt_device": ["cuda:2", "cuda:2"]},
            "train": {"max_steps": 6, "gradient_accumulation_steps": 2, "seed": 123},
        }
        OmegaConf.save(OmegaConf.create(options), folder / "config.yaml")
        steps = list(range(1, 7))
        for start in (resumes or {}).get(gate, ()):
            OmegaConf.save(OmegaConf.create(options), folder / f"config.resume-{start}.yaml")
            steps += range(start + 1, 7)
        log = "".join(f"step={step} lr=0.0001 ocr_count=1\n" for step in steps)
        (folder / "train.log").write_text(f"satext: 16 images, 0 excluded\n{log}")
        for file in ("state/step-0006/complete", "weights/ema-step-0006.safetensors"):
            (folder / file).parent.mkdir(parents=True)
            if gate != "hinted" or file not in missing:
                (folder / file).touch()
        for rank in range(processes):
            lines = []
            for n in range(12):
                line = {"step": 1 + n // 2, "micro_batch": n, "rank": rank, "ids": [f"im_{rank}_{n}"]}
                line.update(defined(gate, 123, line["step"], n, rank, 1))
                if not dropped:
                    line.update(kept=[[0, 2, 3, 4, 5]], hinted=[[0, 2, 3, 4, 5]], supervised=line["common"])
                lines.append(line)
            lines = (change and change(gate, rank, lines)) or lines
            text = "".join(line if isinstance(line, str) else json.dumps(line) + "\n" for line in lines)
            (folder / f"ocr_audit/rank-{rank}.jsonl").write_text(text)
        folders.append(folder)
    return folders


def compared(folders):
    """(exit message or None, output) of the script."""
    printed, arguments = io.StringIO(), sys.argv
    sys.argv = ["compare_audits.py", *map(str, folders)]
    try:
        with contextlib.redirect_stdout(printed):
            audits().main()
    except SystemExit as error:
        assert isinstance(error.code, str), error.code  # exit code 1
        return error.code, printed.getvalue()
    finally:
        sys.argv = arguments
    return None, printed.getvalue()


def test_compare_audits_accepts():
    folders = written("right")
    for given in (folders, folders[::-1], [folder / "ocr_audit" for folder in folders]):
        problem, printed = compared(given)
        assert problem is None and "FAILED" not in printed, printed
        assert printed.count("2 processes, 24 micro-batches, totals {'images': 24, 'ocr_eligible': 120, ") == 3
        assert printed.count(" agree in every micro-batch") == 2

    def resumed(gate, rank, lines):
        """Stopped in step 6, with a damaged line, and continued from step 4."""
        return [*lines[:11], '{"step": 6, "micro', "\n", {"resumed_from": 4}, *lines[8:]]

    problem, printed = compared(written("resumed", resumed, resumes=dict.fromkeys(GATES, [4])))
    assert problem is None and printed.count("resumed from the steps {0: [4], 1: [4]}") == 3, printed


def test_compare_audits_finds_where_runs_part():
    """One run resumed from step 4: it matches up to there, and the first other micro-batch is named."""

    def resumed(gate, rank, lines):
        if gate == "hinted":
            again = [{**line, "micro_batch": n} for n, line in enumerate(lines[8:])]
            for line in again:
                line["ids"] = [f"other_{rank}_{line['micro_batch']}"]
            return [*lines[:10], {"resumed_from": 4}, *again]

    problem, printed = compared(written("one_resumed", resumed, resumes={"hinted": [4]}))
    assert problem and "all and random_matched agree in every micro-batch" in printed
    wanted = "all and hinted stop agreeing at step 5, process 0, micro-batch 8: other micro_batch, ids\n"
    assert wanted in printed and "    8 micro-batches differ in all\n" in printed, printed
    assert printed.count("resumed from the steps {0: [4], 1: [4]}") == 1 and "complete" not in printed
    assert "history" not in printed and "not finished" not in printed

    # The earliest in the order of the training, not of the processes; and a run that ends early.
    def later(gate, rank, lines):
        if gate == "random_matched":
            lines[(9, 3)[rank]]["ids"] = ["im_x"]

    _, printed = compared(written("order", later))
    assert "random_matched stop agreeing at step 2, process 1, micro-batch 3: other ids\n" in printed

    def shorter(gate, rank, lines):
        return lines[:10] if gate == "hinted" else lines

    _, printed = compared(written("shorter", shorter))
    assert "hinted stop agreeing at step 6, process 0, micro-batch 10: missing in one of them\n" in printed


def test_compare_audits_needs_the_last_checkpoint():
    """G2-A1-R1-03: a full audit of a run that stopped in its last backward pass, or while it saved."""
    marker, average = "state/step-0006/complete", "weights/ema-step-0006.safetensors"
    for number, missing in enumerate(((marker,), (average,), (marker, average))):
        problem, printed = compared(written(f"unsaved_{number}", missing=missing))
        assert problem and "agreement up to step 6, run not finished: hinted\n" in printed, printed
        assert all(f"FAILED hinted finished: no {name}\n" in printed for name in missing)
        assert printed.count("FAILED") == len(missing)

    def stopped(gate, rank, lines):
        """In step 5, where only the first process has written a line."""
        return lines[: 9 - rank] if gate == "hinted" else lines

    problem, printed = compared(written("stopped", stopped, missing=(marker, average)))
    assert problem and "agreement up to step 4, run not finished: hinted\n" in printed, printed

    def parted(gate, rank, lines):
        if gate == "random_matched":
            lines[5]["ids"] = ["im_x"]

    problem, printed = compared(written("parted", parted, missing=(marker,)))
    assert problem and "agreement up to step 2, run not finished: hinted\n" in printed, printed


def test_compare_audits_checks_the_resumes():
    """G2-A1-R1-03: a full audit that is older than the last continuation, whose notes were not written."""
    message = "the audit cannot say which continuation produced the weights"

    def noting(*steps, ranks=(0, 1)):
        """The hinted run was resumed from these steps, after its end, with the same lines again."""

        def change(gate, rank, lines):
            result = list(lines)
            for step in steps if gate == "hinted" and rank in ranks else ():
                result += [{"resumed_from": step}, *lines[2 * step :]]
            return result

        return change

    cases = (
        ("noted", noting(4), [4], None),
        ("noted_twice", noting(4, 4), [4, 4], None),
        ("not_noted", None, [4], "process 0: the audit notes resumes from [], "),
        ("not_noted_by_one", noting(4, ranks=(0,)), [4], "process 1: the audit notes resumes from [], "),
        ("only_the_first_noted", noting(4), [4, 5], "process 0: the audit notes resumes from [4], "),
        ("again_from_the_same_step", noting(4), [4, 4], "process 0: the audit notes resumes from [4], "),
        ("again_noted_by_one", noting(4, 4, ranks=(0,)), [4, 4], "process 1: the audit notes resumes from [], "),
    )
    for name, change, resumes, wanted in cases:
        problem, printed = compared(written(name, change, resumes={"hinted": resumes}))
        if wanted is None:
            assert problem is None, printed
        else:
            assert problem and f"FAILED hinted history: {wanted}" in printed and message in printed, (name, printed)
    # The configuration of a resume is enough: the log may have lost lines on a full disk.
    folders = written("without_log", resumes={"hinted": [4]})
    (folders[2] / "train.log").write_text("step=6 lr=0.0001\n")
    problem, printed = compared(folders)
    assert problem and "the run folder shows [4]" in printed


def test_compare_audits_sees_a_single_difference():
    """G2-A1 round 1: only the hints, or only the common words, differ in one micro-batch.

    Each run still follows its own gate, so nothing but the comparison between the runs can tell.
    """

    def other_hints(gate, line):
        """Without a hinted word that is not in the common set."""
        ((*hinted,), (common,)) = line["hinted"][0], line["common"]
        spare = [n for n in hinted if n not in common]
        if spare:
            line["hinted"] = [[n for n in hinted if n != spare[0]]]
        return bool(spare)

    def other_common(gate, line):
        """Another word that is not hinted in place of one that is not."""
        (common,), (hinted,) = line["common"], line["hinted"]
        out = [n for n in common if n not in hinted]
        new = [n for n in (0, 2, 3, 4, 5) if n not in common and n not in hinted]
        if not out or not new or len(out) == len(common):
            return False
        words = sorted([n for n in common if n != out[0]] + new[:1])
        origin = 123 + (line["step"] - 1) * 1000003 + line["micro_batch"] * 1009 + line["rank"]
        draw = sorted(random.Random(origin + 999989999).sample(words, len(set(words) & set(hinted))))
        both = [n for n in words if n in hinted]
        line["common"] = [words]
        line["supervised"] = [{"all": words, "hinted": both, "random_matched": draw}[gate]]
        return True

    for gate in GATES:
        for fault, wanted in ((other_hints, "hinted"), (other_common, "common")):
            changed = []

            def change(own, rank, lines):
                if own == gate and rank == 1:
                    changed.append(next(line for line in lines if fault(gate, line)))

            problem, printed = compared(written(f"only_{gate}_{wanted}", change))
            place = f"step {changed[0]['step']}, process 1, micro-batch {changed[0]['micro_batch']}"
            pairs = 2 if gate == "all" else 1
            assert problem and printed.count(f"stop agreeing at {place}: other {wanted}\n") == pairs, printed
            assert printed.count("FAILED") == pairs, printed  # nothing else is wrong


def test_compare_audits_sequence():
    """Whole windows of consecutive micro-batches, but for the end of the data set and a resume."""

    def problems(*windows):
        lines = [{"step": n, "micro_batch": m} for n, batches in enumerate(windows, 1) for m in batches]
        return list(audits().completeness(lines, len(windows), 3))

    assert problems((0, 1, 2), (3, 4, 5)) == problems((0, 1, 2), (3, 4), (0, 1, 2)) == []
    assert problems((0, 1, 2), (0, 1, 2)) == []  # resumed, or the data set ended with the window
    assert problems((0, 1, 2), (3, 5, 6)) == ["step 2: micro-batches [3, 5, 6]"]
    assert problems((0, 1, 2), (6, 7, 8)) == ["step 1: micro-batch 2 is followed by 6"]
    assert problems((0, 1), (2, 3, 4)) == ["step 1: 2 micro-batches instead of 3"]
    assert problems((0, 1, 2), (3, 4)) == ["step 2: 2 micro-batches instead of 3"]
    assert problems((0, 1, 2, 3), (0, 1, 2)) == ["step 1: 4 micro-batches instead of 3"]


def test_compare_audits_refuses():
    """Every way in which the three runs would not be what they are said to be."""

    def edit(gates, number, **values):
        def change(gate, rank, lines):
            if gate in gates and rank == 1:
                old = lines[number]
                new = {name: value(old) if callable(value) else value for name, value in values.items()}
                assert any(old[name] != new[name] for name in new), "the fault changes nothing"
                old.update(new)

        return change

    def without(*numbers):
        return lambda gate, rank, lines: [line for n, line in enumerate(lines) if n not in numbers]

    def another(line):
        """One word more than there should be."""
        (own,) = line["supervised"]
        return [[*own, next(n for n in range(6) if n not in own)]]

    def another_draw(gate, rank, lines):
        """As many of the common words as are hinted, but others than were drawn."""
        if gate == "random_matched" and rank == 1:
            line = next(line for line in lines if 0 < len(line["supervised"][0]) < 3)
            (own,), (common,) = line["supervised"], line["common"]
            line["supervised"] = [sorted([*own[1:], next(n for n in common if n not in own)])]

    every = GATES
    cases = {
        "last": (without(11), "complete"),
        "last_step": (without(10, 11), "5 steps (1 to 5) instead of 1 to 6"),
        "middle": (without(5), "complete"),
        "first": (without(0), "complete"),
        "jump": (without(4, 5), "complete"),
        "damaged": (lambda gate, rank, lines: [*lines, '{"step"'], "has a damaged line"),
        "rank": (edit(every, 3, rank=0), "line of process 0"),
        "all": (edit(["all"], 0, supervised=lambda line: [line["common"][0][:1]]), "all gate"),
        "hinted": (edit(["hinted"], 0, supervised=another), "hinted gate"),
        "random_count": (
            edit(["random_matched"], 0, kept=[[0, 2]], hinted=[[0]], common=[[0, 2, 3]], supervised=[[0, 3]]),
            "supervised [0, 3], common [0, 2, 3]",
        ),
        "random_other": (
            edit(["random_matched"], 0, kept=[[0, 2]], hinted=[[0]], common=[[0, 2, 3]], supervised=[[5]]),
            "supervised [5], common [0, 2, 3]",
        ),
        "another_draw": (another_draw, "is not the draw of seed 123"),
        "twice": (edit(every, 0, kept=[[0, 0]], hinted=[[]]), "listed twice"),
        "not_kept": (edit(every, 0, kept=[[]], hinted=[[1]]), "hinted [1], kept []"),
        "hints": (edit(every, 0, kept=[[0, 2, 3]], hinted=[[0, 2, 3]]), "hinted [0, 2, 3], kept [0, 2, 3]"),
        "eligible": (edit(every, 0, eligible=[2]), "3 common of 2 eligible"),
        "lengths": (edit(every, 0, eligible=[5, 5]), "different lengths"),
        "ids": (edit(["hinted"], 0, ids=["im_x"]), "other ids"),
        "kept": (edit(["hinted"], 0, kept=[[0, 1, 2, 3, 4, 5]]), "other kept"),
        "more_eligible": (edit(["random_matched"], 0, eligible=[4]), "other eligible"),
    }
    for name, (change, message) in cases.items():
        problem, printed = compared(written(name, change))
        assert problem and message in problem + printed, (name, problem, printed)
    problem, printed = compared(written("no_effect", hints=5, dropped=False))
    assert problem and "FAILED effect: all and hinted" in printed, printed
    problem, _ = compared(written("one_process", processes=1))
    assert "audits of 1 processes, but 2 have trained" in problem
    folders = written("same")
    problem, _ = compared([folders[0], folders[0], folders[2]])
    assert "two runs with loss.ocr.gate: all" in problem
    raises(lambda: audits().read_run(written("none", processes=0)[0]), "audits of the processes []")
