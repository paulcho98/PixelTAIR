"""Watches the real trainer: do text and OCR loss reach its forward and its backward pass?"""

import contextlib
import json
import math
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from accelerate.state import GradientState
from checks import reach
from safetensors.torch import load_file
from torch.nn.parallel import DistributedDataParallel

import scalesr.trainer
from scalesr.instances import select_instances
from scalesr.losses import ocr as ocr_module
from scalesr.models import text as text_module
from scalesr.models.weights import weight_state

GENERATOR_TERMS = ("perceptual", "adversarial", "low_l1", "ivpm", "ves", "ocr_ce", "ocr_feat")


def read_log(config):
    text = (Path(config.paths.output_dir) / "train.log").read_text()
    steps = [dict(re.findall(r"(\w+)=(\S+)", line)) for line in text.splitlines() if "step=" in line]
    return [{name: float(value) for name, value in step.items()} for step in steps]


def gradient_of(value, source):
    return torch.autograd.grad(value, source, retain_graph=True, allow_unused=True)[0]


def positions(annotations, chosen, copied=False):
    """Per image, where the chosen objects are among its annotations; None for a foreign one.

    copied: the chosen instances went through DistributedDataParallel, which rebuilds every list and
    dictionary on its way to a card, but passes on what it finds in them. A copy then has the very
    polygon array of its annotation, which no other annotation has, however alike the two are.
    """

    def same(own, one):
        if copied:
            return own["polygon"] is one["polygon"] and own["text"] == one["text"]
        return own is one

    return [
        [next((n for n, own in enumerate(items) if same(own, one)), None) for one in some]
        for items, some in zip(annotations, chosen, strict=True)
    ]


@contextlib.contextmanager
def recorded(config, keep=False):
    """Patch scalesr.trainer for one run and yield what its training steps did.

    forwards: per generator forward
        expected: text tokens that the instances given to the model should contribute
        keys: text keys beyond the base prompt that some image token can see
        reach: per layer, what checks.reach measured by running that layer as SLR runs it here,
            with these inputs, in this gradient and module mode (branch only)
        attention: per layer, the gradient norm at the instance values in the real backward
        encoded: the token ids that the understanding branch encoded are those of the instances
            that select_instances keeps of the given ones, in this order (branch only)
    micro: per micro-batch of the generator
        sync: whether the gradients were synchronised
        ocr: per call of the OCR loss, its terms, which of them require a gradient, and its counts
        derivatives: d total / d term for every generator term (None: not connected)
        parts, whole: gradient norms at the prediction of each OCR term and of all terms together
        errors: per backward, the distance of the gradient that arrived to that of all terms
        losses: every term and the total
    guidance: per micro-batch with OCR loss and image, positions in its list of annotations
        kept: the instances that were given to the model
        hinted: those of them that conditioned the generator
        supervised: those whose crops were cut out of the output
    times: when each optimizer step of the generator began
    copied: whether the instances reach the model as copies, see positions()
    start: LoRA and VES immediately before the first step.
    given, batches, supervised, steps: with keep, the target images and instances that entered the
        backbone model, the inputs of predict, the instances given to the OCR
        loss, and the LoRA and VES gradients at each step.
    """
    trainer = scalesr.trainer
    lists = ("forwards", "micro", "given", "batches", "supervised", "steps", "norms")
    lists += ("guidance", "times")
    record = SimpleNamespace(model=None, start=None, copied=False, **{name: [] for name in lists})
    calls, given, images, conditioned, encoded = [], [], [], [], []
    encode = text_module.encode_branches
    names = ("training_model", "optimizers", "predict", "generator_losses", "OCRLoss")
    original = {name: getattr(trainer, name) for name in names}

    def training_model(config):
        model, ids = original["training_model"](config)
        record.model = model
        base, length = model.get_base_model(), ids.shape[1]

        def watched(cache, norms):
            """The same values, but reporting the gradient that reaches the instance columns."""
            layers = []
            for number, (key, value) in enumerate(cache):
                value = value.detach().clone().requires_grad_()

                def after(gradient, number=number):
                    norms[number] = gradient[:, :, length:].float().norm().item()

                value.register_hook(after)
                layers.append((key, value))
            return layers

        def outer(module, args, options):
            if not torch.is_grad_enabled():  # a validation, not a micro-batch
                return
            given[:] = [options.get("instances")]
            conditioned.clear()
            encoded.clear()
            if keep:
                record.given.append((options["target"].cpu(), given[0]))

        def inner(module, args, options):
            if not torch.is_grad_enabled():
                return
            cache, visible, grid = args[3], options.get("visible"), args[4]
            batch, total = cache[0][0].shape[0], cache[0][0].shape[2]
            entry = {"expected": 0, "keys": batch * (total - length), "reach": [], "attention": []}
            record.forwards.append(entry)
            if visible is not None:
                entry["keys"] = visible.any(1).sum().item() - batch * length
            selected = []
            if given[0] is not None:
                text = base.conditioner.config
                selected = [select_instances(items, text, grid) for items in given[0]]
            conditioned[:] = [[item for item, _ in items] for items in selected]
            if config.text.mode == "global_seq":
                sizes = [
                    len(base.conditioner.global_tokens([item for item, _ in items])) - length
                    for items in selected
                    if items
                ]
                entry["expected"] = sum(sizes)
            else:
                counted = base.conditioner.instance_tokens if any(selected) else None
                wanted = [counted(item) for items in selected for item, _ in items]
                entry["expected"] = sum(map(len, wanted))
                entry["encoded"] = encoded == wanted
            if entry["keys"]:
                if config.text.mode == "branch":
                    entry["reach"] = reach(base, args, options, selected, length)
                entry["attention"] = [0.0] * len(cache)
                return (*args[:3], watched(cache, entry["attention"]), *args[4:]), options

        base.register_forward_pre_hook(outer, with_kwargs=True)
        base.slr.register_forward_pre_hook(inner, with_kwargs=True)
        return model, ids

    def optimizers(model, *args):
        base = model.get_base_model()
        record.start = {k: v.detach().cpu().clone() for k, v in weight_state(model, base.ves).items()}
        result = original["optimizers"](model, *args)
        named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]

        def before(*unused):
            record.times.append(time.perf_counter())
            lora = [p.grad.float() for name, p in named if "lora_" in name]
            record.norms.append(sum(grad.square().sum().item() for grad in lora) ** 0.5)
            if keep:
                record.steps.append({name: p.grad.float().cpu().clone() for name, p in named})

        result[2].register_step_pre_hook(before)
        return result

    def predict(model, ids, lq, hq, instances=None):
        record.copied = isinstance(model, DistributedDataParallel) and bool(model.device_ids)
        if keep:
            record.batches.append((lq.cpu(), hq.cpu(), instances))
        images[:] = [original["predict"](model, ids, lq, hq, instances), hq]
        return images[0]

    def generator_losses(prediction, *args):
        total, items = original["generator_losses"](prediction, *args)
        terms = args[-1] or {}
        entry = {"sync": GradientState().sync_gradients, "ocr": list(calls), "errors": []}
        calls.clear()
        record.micro.append(entry)
        entry["losses"] = {**{n: term.item() for n, term in items.items()}, "total": total.item()}
        entry["derivatives"] = {}
        for name, term in items.items():
            entry["derivatives"][name] = None
            if term.requires_grad:
                derivative = gradient_of(total, term)
                entry["derivatives"][name] = None if derivative is None else derivative.item()
        parts = {
            name: gradient_of(term, prediction) for name, term in terms.items() if term.requires_grad
        }
        whole = sum(value for name, value in items.items() if name not in parts)
        whole = gradient_of(whole, prediction) + sum(parts.values())
        entry["parts"] = {name: part.norm().item() for name, part in parts.items()}
        entry["whole"] = whole.norm().item()

        def after(gradient):
            sent = gradient * config.train.gradient_accumulation_steps
            entry["errors"].append((sent - whole).norm().item())

        prediction.register_hook(after)
        return total, items

    class OCRLoss(original["OCRLoss"]):
        def __call__(self, *args):
            annotations, crops, cut = args[2], [[] for _ in args[2]], ocr_module.rectified_crops

            def watched(source, polygons, *rest):
                if source is args[0]:
                    for index, polygon in polygons:
                        crops[index].append(polygon)
                return cut(source, polygons, *rest)

            ocr_module.rectified_crops = watched
            try:
                items, counts = super().__call__(*args)
            finally:
                ocr_module.rectified_crops = cut
            nothing = [[] for _ in annotations]
            outlines = [[item["polygon"] for item in items] for items in annotations]
            record.guidance.append(
                {
                    "kept": positions(annotations, given[0] or nothing, record.copied),
                    "hinted": positions(annotations, conditioned or nothing, record.copied),
                    "supervised": positions(outlines, crops),
                }
            )
            if keep:
                record.supervised.append(annotations)
            connected = [name for name, term in items.items() if term.requires_grad]
            values = {name: value.item() for name, value in {**items, **counts}.items()}
            # The output of this micro-batch against its high-quality images.
            right = args[0] is images[0][0] and args[1] is images[1]
            calls.append({**values, "connected": connected, "right images": right})
            return items, counts

    def encode_branches(model, cache, attach, token_ids):
        encoded[:] = token_ids
        return encode(model, cache, attach, token_ids)

    patches = (training_model, optimizers, predict, generator_losses, OCRLoss)
    try:
        text_module.encode_branches = encode_branches
        for name, value in zip(names, patches):
            setattr(trainer, name, value)
        yield record
    finally:
        text_module.encode_branches = encode
        for name, value in original.items():
            setattr(trainer, name, value)


def check_interventions(config, record):
    """The optimizer steps used the text (A) and the OCR loss (L) exactly when configured."""
    steps, accumulation = read_log(config), config.train.gradient_accumulation_steps
    assert len(steps) == config.train.max_steps
    # Whole accumulation windows: one forward, one loss and one backward per micro-batch.
    sync = [entry["sync"] for entry in record.micro]
    assert sync == ([False] * (accumulation - 1) + [True]) * len(steps), f"windows: {sync}"
    assert len(record.forwards) == len(record.micro)
    check_text(config, record.forwards)
    for step in steps:
        total = sum(step.get(name, 0) for name in GENERATOR_TERMS)
        assert abs(total - step["generator_total"]) <= 1e-4 * total, "the total misses a logged term"
    check_ocr(config, record.micro, steps)
    check_finite(record)
    check_audit(config, record)


def check_finite(record):
    for number, entry in enumerate(record.micro):
        values = [*entry["losses"].values(), *entry["parts"].values(), *entry["errors"], entry["whole"]]
        assert all(map(math.isfinite, values)), f"micro-batch {number} is not finite: {entry}"
    assert all(map(math.isfinite, record.norms)), f"gradients are not finite: {record.norms}"


def check_audit(config, record):
    """OUTPUT/ocr_audit of this process against what the model was given and what was cut out."""
    output, limit = Path(config.paths.output_dir), config.loss.ocr.max_instances
    if config.loss.ocr.ce == config.loss.ocr.feat == 0:
        assert not (output / "ocr_audit").exists(), "an OCR audit without an OCR loss"
        return
    rank, step = int(os.environ.get("RANK", 0)), 1
    lines = (output / f"ocr_audit/rank-{rank}.jsonl").read_text().splitlines()
    assert len(lines) == len(record.guidance) == len(record.micro), "not one audit line per micro-batch"
    for line, seen, entry in zip(map(json.loads, lines), record.guidance, record.micro):
        assert (line["step"], line["rank"]) == (step, rank), f"the audit has a wrong step or rank: {line}"
        step += entry["sync"]
        for name, found in seen.items():
            assert line[name] == found, f"the audit does not show what was {name}: {line}, {found}"
        guided = [
            [n for n in common if n in hinted] for common, hinted in zip(line["common"], line["hinted"])
        ]
        for common, supervised, few in zip(line["common"], line["supervised"], guided, strict=True):
            right = {
                "all": supervised == common,
                "hinted": supervised == few,
                "random_matched": len(supervised) == len(few) and set(supervised) <= set(common),
            }
            assert right[config.loss.ocr.gate], f"not the gate {config.loss.ocr.gate}: {line}"
        assert [len(items) for items in line["common"]] == [min(n, limit) for n in line["eligible"]]
        counts = [sum(map(len, items)) for items in (line["common"], guided, line["supervised"])]
        logged = [entry["ocr"][0][f"ocr_{name}"] for name in ("eligible", "set", "hinted", "count")]
        assert logged == [sum(line["eligible"]), *counts], f"the counts are not those of {line}: {logged}"


def check_text(config, forwards):
    for entry in forwards:
        print({**entry, "reach": f"{len(entry['reach'])} layers"})
    if config.text.mode == "none":
        assert not any(f["keys"] for f in forwards), "text keys in a cell without text"
        return
    assert any(f["keys"] for f in forwards), "no text key ever reached the backbone in training"
    for entry in forwards:
        assert entry["keys"] == entry["expected"], "not the keys of the instances given to the model"
        assert entry.get("encoded", True), "the encoded tokens are not those of the hinted instances"
        if not entry["keys"]:
            continue
        assert min(entry["attention"]) > 0, "attention did not use the text keys in training"
        if config.text.mode == "branch":
            assert len(entry["reach"]) == len(entry["attention"])
            for layer in entry["reach"]:
                assert layer["leak"] == 0, f"text reaches tokens outside its region: {layer}"
                assert layer["used"] > 0, f"an instance does not reach its region: {layer}"


def check_ocr(config, micro, steps):
    enabled = [f"ocr_{name}" for name in ("ce", "feat") if config.loss.ocr[name] > 0]
    for step in steps:
        assert ("ocr_ce" in step) == ("ocr_feat" in step) == bool(enabled)
    for entry in micro:
        print(entry)
        assert len(entry["errors"]) == 1, "not one backward per micro-batch"
        wanted = {"perceptual", "adversarial", "low_l1", "ves"}
        wanted |= {"ivpm"} if config.data.kind == "hfaid" else set()
        for name in wanted:
            assert entry["derivatives"][name] == 1, f"the total misses {name}: {entry['derivatives']}"
        assert len(entry["ocr"]) == bool(enabled), "not one OCR observation per micro-batch"
        if not enabled or not entry["ocr"][0]["ocr_count"]:
            assert not enabled or entry["ocr"][0]["right images"]
            assert not entry["parts"] and entry["errors"][0] < 0.01 * entry["whole"]
            continue
        ocr = entry["ocr"][0]
        assert ocr["right images"], "the OCR loss does not compare the output with the ground truth"
        assert ocr["connected"] == enabled, f"a supervised OCR term has no gradient: {ocr}"
        assert all(ocr[name] > 0 for name in enabled)
        derivatives = {name: entry["derivatives"][name] for name in enabled}
        assert derivatives == dict.fromkeys(enabled, 1.0), f"total misses an OCR term: {derivatives}"
        smallest = min(entry["parts"][name] for name in enabled)
        assert smallest > 0 and entry["errors"][0] < 0.5 * smallest, "backward misses the OCR"
    if enabled:
        assert any(entry["ocr"][0]["ocr_count"] for entry in micro), "the OCR loss was never supervised"


def check_progress(config, record):
    """14, 15. Optimizer steps from the configured start, in the saved weights; IVPM by data kind."""
    steps = read_log(config)
    assert len(record.norms) == len(steps) == config.train.max_steps
    assert all(norm > 0 for norm in record.norms)
    assert steps[-1]["lr"] > 0, "the learning rate stayed at zero"
    if config.data.kind == "hfaid":
        assert any(step["ivpm"] > 0 for step in steps), "the two views were always identical"
    else:
        assert all(step["ivpm"] == 0 for step in steps), "IVPM with a single view"
    start, scratch = record.start, config.train.init_weights is None
    if scratch:
        assert not any(value.any() for name, value in start.items() if "lora_B" in name)
    else:
        given = load_file(config.train.init_weights)
        wrong = [k for k in given if not torch.equal(start[k].float(), given[k].float())]
        assert start.keys() == given.keys() and not wrong, f"training did not start from: {wrong[:3]}"
    folder, step = Path(config.paths.output_dir), config.train.max_steps
    files = [f"state/step-{step:04d}/model.safetensors", f"weights/ema-step-{step:04d}.safetensors"]
    for path in files:
        state = load_file(folder / path)
        for group in ("lora.", "ves."):
            names = [name for name in state if name.startswith(group)]
            if scratch:  # LoRA B and the last VES weight start at exactly zero
                names = [n for n in names if "lora_B" in n or n == "ves.mlp.2.weight"]
            changed = sum(not torch.equal(state[n].float(), start[n].float()) for n in names)
            print(f"{path}: {changed} of {len(names)} {group}* tensors updated")
            assert changed > 0.5 * len(names), f"{group}* was not updated"
