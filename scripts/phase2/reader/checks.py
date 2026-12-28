"""The GPU acceptance checks of the reader training (plan, section 6), one card, about 30 minutes.

    python checks.py --output NEWDIR --device cuda:0 [--only NAME ...]

Writes NEWDIR/reader_smoke_report.json after every check and reader_smoke_report.md. A check is PASS or FAIL with its
numbers; one that raised is FAIL with its traceback; one that was not asked for is listed as NOT RUN. Exit code 0 only if
every check ran and passed. Every check starts from the same fresh adapters.
"""

import argparse
import importlib.util
import json
import math
import sys
import time
import traceback
from pathlib import Path

import paths  # first: it puts this tree on the path

import cv2
import numpy as np
import torch
from PIL import Image

import data as stream_data
import forward
import loading
import lora
import parity
import reading
import train

RESERVED_LIMIT_GIB = 44
HOURS_LIMIT = 30
AGREE, AGREE_COUNTING_TIES = 0.98, 0.99
HELPERS = {
    "answer_head + checkpointing": {"answer_head": True, "checkpointing": True},
    "answer_head": {"answer_head": True, "checkpointing": False},
    "checkpointing": {"answer_head": False, "checkpointing": True},
    "none": {"answer_head": False, "checkpointing": False},
}
DEFAULT = HELPERS["answer_head + checkpointing"]


def reference():
    """../grounded_kv/reading.py, whose name the reader's reading.py has too."""
    path = paths.TREE / "scripts/phase2/grounded_kv/reading.py"
    spec = importlib.util.spec_from_file_location("grounded_reading", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["grounded_reading"] = module
    spec.loader.exec_module(module)
    return module


def agreement(cases):
    """The two counts of ForcedReading.agreement, over all cases [(predicted, recorded logits, highest logits, ids)]."""
    positions = agree = tied = 0
    for predicted, recorded, highest, ids in cases:
        positions += len(ids)
        agree += sum(a == b for a, b in zip(predicted, ids))
        tied += sum(a == b for a, b in zip(recorded, highest))
    return {"positions": positions, "agree": agree, "agree_counting_ties": tied,
            "share": agree / positions, "share_counting_ties": tied / positions}  # fmt: skip


class Checks:
    def __init__(self, reader, data, audit, output, log):
        self.reader, self.data, self.audit, self.output, self.log = reader, data, audit, output, log
        self.budget = audit["decoding_budget"]["budget"]
        self.config = {"optimizer": train.OPTIMIZER, "clip": 1.0, "budget": self.budget, "memory": DEFAULT}
        self.places = {name: index for index, name in enumerate(data.dataset.ids)}
        self.parity_rows = None

    # ---- helpers

    def fresh(self):
        """The adapters as they were drawn: B zero."""
        lora.load(self.output / "initial_adapter.safetensors", self.reader.model)
        lora.switch(self.reader.model, True)
        for value in lora.adapter_state(self.reader.model).values():
            value.grad = None
        self.empty()

    def empty(self):
        if self.reader.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.reader.device)

    def optimizer(self):
        parameters = list(lora.adapter_state(self.reader.model).values())
        return train.make_optimizer(parameters), parameters

    def drawn(self):
        return train.read_drawn_image(self.reader, self.budget)

    # ---- before the adapters exist

    def loading(self):
        check = loading.check_loaded(self.reader)
        return {**check, "inventory": self.reader.inventory}

    def forward_against_reference(self):
        """Adapters absent; every finished stored reading of the 60 (low quality, scale 2)."""
        protocol, module = paths.phase1("protocol"), reference()
        stored = parity.stored_readings()
        rows = parity.development_rows(stored)
        mine, theirs, gaps, equal = [], [], [], 0
        for row, record in zip(rows, stored):
            if not record["finished"]:
                continue
            image, ids = parity.low_quality_image(row), record["token_ids"]
            with torch.no_grad():
                parts = forward.answer_loss(self.reader, forward.encode(self.reader, image, token_ids=ids))[1]
            forced = module.teacher_forced(self.reader.native, image, ids, protocol)
            mine.append((parts["predicted"], parts["recorded_logits"], parts["highest_logits"], ids))
            theirs.append((forced.predicted, forced.recorded_logits, forced.highest_logits, ids))
            gaps += [abs(a - b) for a, b in zip(parts["recorded_logits"], forced.recorded_logits)]
            equal += sum(a == b for a, b in zip(parts["predicted"], forced.predicted))
        found = agreement(mine)
        return {
            "passed": found["share"] >= AGREE and found["share_counting_ties"] >= AGREE_COUNTING_TIES,
            "bar": {"share": AGREE, "share_counting_ties": AGREE_COUNTING_TIES},
            "readings": len(mine),
            "training_forward": found,
            "reviewed_reference": agreement(theirs),
            "same_prediction_as_the_reference": equal / found["positions"],
            "largest_difference_of_a_recorded_tokens_logit": max(gaps),
            "mean_difference_of_the_recorded_tokens_logit": sum(gaps) / len(gaps),
        }

    # ---- with adapters

    def identity_at_the_start(self):
        """B is zero: adapters ON and OFF give the same logits, bit for bit, and the reading without adapters."""
        item = train.fixed_item(self.data, self.data.kept[0])
        example = forward.encode(self.reader, item["image"], item["answer"])
        with torch.no_grad():
            on = forward.answer_loss(self.reader, example)[1]
            with lora.disabled(self.reader.model):
                off = forward.answer_loss(self.reader, example)[1]
        read_on = reading.read_image(self.reader, paths.phase1("loader").drawn_image(), max_new_tokens=self.budget)
        same = all(on[key] == off[key] for key in ("recorded_logits", "highest_logits", "predicted"))
        return {"passed": same and read_on["token_ids"] == self.baseline == self.drawn(), "same_logits": same,
                "drawn_image_answer": read_on["answer"]}  # fmt: skip

    def image_dependence(self):
        """Adapters OFF: the loss of a target with its own image, the next one's and a grey one."""
        items = [train.fixed_item(self.data, index) for index in self.data.kept[:8]]
        grey, rows = Image.new("RGB", (512, 512), (128, 128, 128)), []
        with torch.no_grad(), lora.disabled(self.reader.model):
            for number, item in enumerate(items):
                images = {"own": item["image"], "other": items[(number + 1) % len(items)]["image"], "grey": grey}
                losses = {name: float(forward.answer_loss(
                    self.reader, forward.encode(self.reader, image, item["answer"]))[0])
                    for name, image in images.items()}  # fmt: skip
                rows.append({"id": item["id"], **losses})
        means = {name: sum(row[name] for row in rows) / len(rows) for name in ("own", "other", "grey")}
        changes = all(row["own"] != row["other"] and row["own"] != row["grey"] for row in rows)
        return {"passed": changes and means["own"] < min(means["other"], means["grey"]),
                "mean_loss": means, "images": rows}  # fmt: skip

    def updates_and_time(self):
        """Three real updates of 16 through the loader: gradients, movement, frozen parameters, seconds."""
        model, count = self.reader.model, 3
        frozen, before = lora.frozen_hashes(model), {n: v.detach().clone() for n, v in lora.adapter_state(model).items()}
        optimizer, parameters = self.optimizer()
        source = train.presentations(self.data, 0, count * train.ACCUMULATION, 4)
        rows, gradients = [], []
        for _ in range(count):
            start = time.perf_counter()
            items = [next(source) for _ in range(train.ACCUMULATION)]
            values = train.update(self.reader, optimizer, parameters, items, train.OPTIMIZER["lr"], 1.0, DEFAULT)
            rows.append({**values, "seconds_with_loading": time.perf_counter() - start})
            state = lora.adapter_state(model)
            gradients.append({
                "missing": [n for n, v in state.items() if v.grad is None],
                "not_finite": [n for n, v in state.items() if v.grad is not None and not v.grad.isfinite().all()],
                "zero": [n for n, v in state.items() if v.grad is not None and not v.grad.any()],
            })  # fmt: skip
        still = [n for n, v in lora.adapter_state(model).items() if torch.equal(v, before[n])]
        unchanged = lora.frozen_hashes(model) == frozen
        only_a = all(name.endswith("lora_A") for name in gradients[0]["zero"])  # B is zero in the first update
        clean = not any(g["missing"] or g["not_finite"] for g in gradients) and not gradients[-1]["zero"] and only_a
        seconds = sum(row["seconds"] for row in rows[1:]) / (count - 1)  # the loader's start is in the first
        hours = seconds * train.UPDATES / 3600
        return {
            "passed": clean and not still and unchanged and hours <= HOURS_LIMIT,
            "gradients_finite_and_nonzero": clean,
            "zero_gradients_per_update": [len(g["zero"]) for g in gradients],
            "adapter_tensors": len(before),
            "adapter_tensors_that_did_not_move": still,
            "frozen_parameters_unchanged": unchanged,
            "seconds_per_microbatch": seconds / train.ACCUMULATION,
            "projected_hours_for_5000_updates_without_validation": hours,
            "hours_limit": HOURS_LIMIT,
            "updates": rows,
        }

    def one_step(self, index, helpers):
        """Two microbatches (the second with gradients in place) and the optimizer step with its state in place: peaks."""
        item = train.fixed_item(self.data, index)
        optimizer, parameters = self.optimizer()
        for value in parameters:
            value.grad = torch.zeros_like(value)
        optimizer.step()  # allocates the moments
        self.empty()
        row = {"id": item["id"], "helpers": helpers}
        try:
            values = train.update(self.reader, optimizer, parameters, [item, item], 5e-5, 1.0, HELPERS[helpers])
            row.update(completed=True, seconds_per_microbatch=values["seconds"] / 2, answer_tokens=values["longest_answer"])
        except torch.OutOfMemoryError as error:
            row.update(completed=False, error=str(error)[:200])
        if self.reader.device.type == "cuda":
            row["peak_allocated_gib"] = torch.cuda.max_memory_allocated(self.reader.device) / 2**30
            row["peak_reserved_gib"] = torch.cuda.max_memory_reserved(self.reader.device) / 2**30
        row["fits"] = row["completed"] and row.get("peak_reserved_gib", math.inf) <= RESERVED_LIMIT_GIB
        optimizer.zero_grad(set_to_none=True)
        del optimizer
        self.empty()
        return row

    def longest_examples(self):
        """The longest training targets of the audit, down to the first that fits, and the four settings on two crops."""
        longest = self.audit["training"]["target_tokens_end_of_turn_included"]["longest"]
        rows, standard = [], "answer_head + checkpointing"
        for entry in longest:
            rows.append({**self.one_step(self.places[entry["id"]], standard), "audit_tokens": entry["tokens"]})
            self.log(f"longest: {rows[-1]}")
            if rows[-1]["fits"] and len(rows) >= 3:
                break
        fitting = [row["audit_tokens"] for row in rows if row["fits"]]
        settings = [self.one_step(index, helpers) for index in (self.data.kept[0], self.places[longest[0]["id"]])
                    for helpers in HELPERS]  # fmt: skip
        right = all(row["audit_tokens"] == row["answer_tokens"] for row in rows if row["completed"])
        return {
            "passed": rows[0]["fits"] and right,
            "limit_reserved_gib": RESERVED_LIMIT_GIB,
            "largest_length_that_fits": max(fitting, default=None),
            "lengths_agree_with_the_audit": right,
            "longest": rows,
            "settings": settings,
        }

    def overfit_and_reload(self):
        """The overfit test, then its adapter saved, exchanged for the fresh one, loaded again."""
        model, items = self.reader.model, train.overfit_items(self.data)
        result = train.overfit(self.reader, items, self.config, self.log)

        def read():
            return [reading.read_image(self.reader, item["image"], max_new_tokens=self.budget)["token_ids"]
                    for item in items]  # fmt: skip

        trained = read()
        lora.save(self.output / "overfit_adapter.safetensors", model)
        self.fresh()
        untrained = read()
        lora.load(self.output / "overfit_adapter.safetensors", model)
        again, off = read(), self.drawn()
        reload = {
            "same_tokens_after_reload": again == trained,
            "trained_answers_differ_from_untrained": trained != untrained,
            "adapter_off_is_the_baseline": off == self.baseline,
        }
        return {"passed": result["passed"] and all(reload.values()), "overfit_passed": result["passed"],
                "reload": reload, "overfit": result}  # fmt: skip

    def validation(self):
        """The validation of the training run on the first four panel images."""
        from panel import panel_rows

        rows = panel_rows()[:4]
        baseline = {"drawn_image_token_ids": self.baseline, "frozen_sha256": lora.frozen_hashes(self.reader.model)}
        numbers = train.validate(self.reader, train.Panel(rows), self.config, baseline, self.output / "validation",
                                 self.log)  # fmt: skip
        results = json.loads((self.output / "validation/validation.json").read_text())
        failed = [name for name, value in results.items() if "failed" in value or value.get("passed") is False]
        return {"passed": not failed, "failed_parts": failed, "numbers": numbers}


BEFORE = ("loading", "forward_against_reference")
AFTER = ("identity_at_the_start", "image_dependence", "updates_and_time", "longest_examples", "overfit_and_reload",
         "validation")  # fmt: skip
SHOWN = 1500  # characters of one value in the markdown; everything is in the JSON


def report(output, results, about):
    names = [*BEFORE, *AFTER]
    states = {name: "NOT RUN" if name not in results else "PASS" if results[name]["passed"] else "FAIL" for name in names}
    everything = all(state == "PASS" for state in states.values())
    train.write_json(output / "reader_smoke_report.json",
                     {"passed": everything, "states": states, **about, "checks": results})  # fmt: skip
    lines = ["# Reader smoke report", "", f"Overall: {'PASS' if everything else 'NOT PASSED'}", ""]
    lines += [f"- {key}: {value}" for key, value in about.items()]
    lines += ["", "| check | result |", "|---|---|", *(f"| {name} | {state} |" for name, state in states.items())]
    for name in names:
        lines += ["", f"## {name}: {states[name]}", "", (getattr(Checks, name).__doc__ or "").strip(), ""]
        for key, value in results.get(name, {}).items():
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            if key == "traceback":
                lines += ["```", text, "```"]
            else:
                lines.append(f"- {key}: {text[:SHOWN]}{' ... (see the JSON)' if len(text) > SHOWN else ''}")
    (output / "reader_smoke_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return everything


def run(checks, wanted, about):
    """The checks in order; the adapters are injected between the two groups."""
    results, log = {}, checks.log

    def one(name):
        if name not in wanted:
            return
        start = time.perf_counter()
        try:
            results[name] = getattr(checks, name)()
        except Exception:
            results[name] = {"passed": False, "traceback": traceback.format_exc()}
        results[name]["seconds_of_the_check"] = time.perf_counter() - start
        log(f"{name}: {'PASS' if results[name]['passed'] else 'FAIL'} ({results[name]['seconds_of_the_check']:.0f} s)")
        if "traceback" in results[name]:
            log(results[name]["traceback"])
        report(checks.output, results, about)
        checks.empty()

    for name in BEFORE:
        one(name)
    image = paths.phase1("loader").drawn_image()
    checks.baseline = reading.read_image(checks.reader, image, max_new_tokens=checks.budget)["token_ids"]
    lora.inject(checks.reader.model, train.SEED)
    lora.save(checks.output / "initial_adapter.safetensors", checks.reader.model)
    optimizer, _ = checks.optimizer()
    record = lora.trainable_parameters(checks.reader.model, optimizer, about["base_model_sha256"])
    train.write_json(checks.output / "reader_trainable_parameters.json", record)
    for name in AFTER:
        checks.fresh()
        one(name)
    return report(checks.output, results, about)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--only", nargs="+", choices=[*BEFORE, *AFTER], default=[*BEFORE, *AFTER])
    args = parser.parse_args()
    output = train.prepare_output(args.output, False)
    torch.set_num_threads(train.THREADS)
    shared = paths.phase1("shared")
    cv2.setNumThreads(1)
    audit_file = paths.RECORDS / "reader_data_audit.json"
    audit = json.loads(audit_file.read_text())
    data = stream_data.ReaderData(
        paths.TRAIN_DATA, paths.DEGRADATION, paths.EXCLUDE_IDS, paths.EXCLUDE_SHA256, train.SEED
    )
    if data.split["kept_ids_sha256"] != audit["split"]["kept_ids_sha256"]:
        raise SystemExit("The audit was made of another set of training crops")
    base = shared.base_identity(paths.BASE_MODEL)
    output.mkdir(parents=True)
    log = train.Log(output)
    about = {
        "started": time.strftime("%F %T"),
        "tree": str(paths.TREE),
        "base_model_sha256": base,
        "code_sha256": lora.combined(train.code_files()),
        "audit_sha256": train.file_sha256(audit_file),
        "budget": audit["decoding_budget"]["budget"],
        "versions": f"torch {torch.__version__}, numpy {np.__version__}",
    }
    reader = loading.load_reader(args.device)
    passed = run(Checks(reader, data, audit, output, log), args.only, about)
    log(f"{'ALL CHECKS PASSED' if passed else 'NOT PASSED'}: {output / 'reader_smoke_report.md'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
