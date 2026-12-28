"""Mutation sweep: every single fault below has to be caught by a CPU acceptance test.

    python tests/pixeltair/mutations.py [--jobs 6] [name filter ...]

Each mutation replaces one piece of source in a temporary copy of the repository (which is never
edited) and runs the named tests there until one fails. "R4-02" and the like mark faults that a review
injected. EQUIVALENT lists replacements that cannot change the behaviour, with the reason.
"""

import argparse
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INSTANCES, TEXT, SLR = "scalesr/instances.py", "scalesr/models/text.py", "scalesr/models/slr.py"
OCR, TRAINER, LOSSES = "scalesr/losses/ocr.py", "scalesr/trainer.py", "scalesr/losses/objectives.py"
SATEXT, ORACLE, TRAINING = "scalesr/data/satext.py", "scripts/oracle_text.py", "scalesr/models/training.py"
ATTENTION, BACKBONE, CONFIG = "scalesr/models/attention.py", "scalesr/models/backbone.py", "scalesr/config.py"
EXPERIMENT, PIPELINE = "scalesr/experiment.py", "scalesr/pipeline.py"
MANIFESTS, CHECKPOINT = "scripts/build_manifests.py", "scalesr/checkpoint.py"

SEMANTICS = "test_semantics_in_every_mode"
GEOMETRY = "test_mask_geometry"
SELECT = "test_selection"
CELLS = "test_oracle_cells_are_those"
SHUFFLE = "test_data.test_shuffle"
CROPS = ("test_rectangle", "test_crop_orientation", "test_upsampling")
PAIRS = ("test_crops_keep", "test_capped")
SMOKE = "test_cells_with_text"
A0L1 = "test_cells_without_text"
HFAID = "test_hfaid_still"
OPTIONS = "test_every_text_option"
FAULTS = "with_gradients"

WINDOW = "    shape = (*hidden.shape[:2], -1, attention.head_dim)\n"


def cell_mutations():
    """Every setting of every oracle cell, replaced by another value."""
    end = '    "C4u": {**BIND, "slot": "user"},\n}\n'
    cells = {
        "C0": ("none", "think", "all", False),
        "C1": ("global_seq", "user", "all", False),
        "C2": ("branch", "think", "all", False),
        "C3": ("branch", "think", "focus", False),
        "C4": ("branch", "think", "bind", False),
        "C5": ("branch", "think", "bind", False),
        "C6": ("branch", "think", "all", True),
        "C7": ("branch", "think", "bind", True),
        "C4u": ("branch", "user", "bind", False),
    }
    others = {
        "mode": ("none", "global_seq", "branch"),
        "slot": ("think", "user"),
        "visibility": ("all", "focus", "bind"),
        "position": (False, True),
    }
    for cell, settings in cells.items():
        for (option, values), setting in zip(others.items(), settings):
            if cell == "C0" and option != "mode":
                continue
            for value in values:
                if value != setting:
                    name = f"CELLS {cell}: {option} {setting} -> {value}"
                    if (cell, option, value) == ("C3", "visibility", "all"):
                        name = "R5-05 " + name
                    change = f'CELLS["{cell}"] = {{**CELLS["{cell}"], "{option}": {value!r}}}\n'
                    yield name, ORACLE, end, end + change, (CELLS,)


def option_mutations():
    """The metadata round trip of every option: not stored, so that loading falls back."""
    line = '    del text["prompt_device"]\n'
    options = ("mode", "visibility", "position", "slot", "template", "global_template", "dilate")
    options += ("max_instances", "instance_dropout", "prompt_dropout")
    for name in options:
        yield f"metadata: {name} lost", TRAINING, line, f'{line}    del text["{name}"]\n', (OPTIONS,)


def term_mutations():
    """Every term of the generator total: dropped, or kept without its gradient."""
    line = "    return sum(items.values()), items\n\n\ndef discriminator"
    rest = "sum(v for k, v in items.items() if k != {0!r})"
    for name in ("perceptual", "adversarial", "low_l1", "ivpm", "ves", "ocr_ce", "ocr_feat"):
        test = HFAID if name == "ivpm" else A0L1
        for kind, extra in (("dropped", ""), ("detached", " + items.get({0!r}, total * 0).detach()")):
            change = f"    total = sum(items.values())\n    total = {rest}{extra}\n    return total, items"
            change = change.format(name) + "\n\n\ndef discriminator"
            review = {"ocr_cedetached": "R3-04 ", "ocr_featdetached": "R3-04 "}.get(name + kind, "")
            yield f"{review}generator total: {name} {kind}", LOSSES, line, change, (test,)


SELECTION = [
    ("empty strings accepted", INSTANCES, "return 0 < len(text)", "return 0 <= len(text)", (SELECT,)),
    ("25 characters refused", INSTANCES, "len(text) <= MAX", "len(text) < MAX", (SELECT,)),
    ("space refused", INSTANCES, "all(32 <= ord", "all(33 <= ord", (SELECT,)),
    ("non-ASCII accepted", INSTANCES, "<= 126 for", "<= 1260 for", (SELECT,)),
    (
        "cap before the filter",
        INSTANCES,
        "    for instance in instances:\n        if len(selected)",
        '    for instance in instances[: config["max_instances"]]:\n        if len(selected)',
        (SELECT,),
    ),
    ("cap off by one", INSTANCES, "if len(selected) == config", "if len(selected) > config", (SELECT,)),
    ("off-image instances kept", INSTANCES, "if cells.any():", "if True:", (SELECT,)),
    (
        "order reversed",
        INSTANCES,
        "selected.append((instance, cells))",
        "selected.insert(0, (instance, cells))",
        (SELECT,),
    ),
    ("cells: rows and columns swapped", INSTANCES, "return cells.astype(bool)", "return cells.astype(bool).T", (GEOMETRY,)),
    ("cells: polygon x and y swapped", INSTANCES, "np.floor(polygon_points(polygon))", "np.floor(polygon_points(polygon)[:, ::-1])", (GEOMETRY,)),
    ("cells: rounded up", INSTANCES, "np.floor(polygon_points", "np.ceil(polygon_points", (GEOMETRY,)),
    ("cells: one column off", INSTANCES, "return cells.astype(bool)", "return np.roll(cells, 1, 1).astype(bool)", (GEOMETRY,)),
    ("cells: one row off", INSTANCES, "return cells.astype(bool)", "return np.roll(cells, 1, 0).astype(bool)", (GEOMETRY,)),
    ("cells: only fully covered", INSTANCES, ".max((1, 3))", ".min((1, 3))", (GEOMETRY,)),
    ("cells: no dilation", INSTANCES, "    if dilate:", "    if False:", (GEOMETRY,)),
    ("cells: dilation too small", INSTANCES, "np.ones((2 * dilate + 1, 2 * dilate + 1)", "np.ones((dilate + 1, dilate + 1)", (GEOMETRY,)),
    ("cells: always dilated", INSTANCES, "    if dilate:", "    dilate = dilate or 1\n    if dilate:", (GEOMETRY,)),
    ("cells: option dilate ignored", INSTANCES, 'grid, config["dilate"])', "grid, 0)", ("test_selection_dilates",)),
    ("self-intersection never found", INSTANCES, "    if count < 3:\n        return True\n", "    return False\n", ("test_self_intersection",)),
    ("self-intersection: proper crossings missed", INSTANCES, "    if ((signs[0] * signs[1] < 0) & (signs[2] * signs[3] < 0)).any():", "    if False:", ("test_self_intersection",)),
    ("self-intersection: touching edges missed", INSTANCES, "        if ((side == 0) & inside).any():", "        if False:", ("test_self_intersection",)),
]

DROPOUT = [
    ("prompt dropout never applied", INSTANCES, 'if rng.random() < config["prompt_dropout"]:', "if False:", ("test_dropout",)),
    ("instance dropout inverted", INSTANCES, 'rng.random() >= config["instance_dropout"]', 'rng.random() < config["instance_dropout"]', ("test_dropout",)),
    ("dropout skipped in training", TRAINER, 'instances = drop_instances(batch["instances"], config.text, rng)', 'instances = batch["instances"]', ("test_dropout_in_the_trainer",)),
    ("dropout also hides text from the OCR loss", TRAINER, 'ocr(prediction, hq, batch["instances"], rng, gate)', "ocr(prediction, hq, instances, rng, gate)", ("test_dropout_in_the_trainer",)),
    ("dropout with the same draw at every step", TRAINER, "random.Random(origin_seed + 777767777)", "random.Random(777767777)", ("test_dropout_in_the_trainer",)),
    ("OCR cap with the same draw at every step", TRAINER, "random.Random(origin_seed + 888878888)", "random.Random(888878888)", ("test_dropout_in_the_trainer",)),
    ("R6-04 conditioning sorted by instance count", TRAINER, 'drop_instances(batch["instances"],', 'drop_instances(sorted(batch["instances"], key=len, reverse=True),', ("test_images_keep",)),
    ("OCR annotations sorted by instance count", TRAINER, 'ocr(prediction, hq, batch["instances"], rng, gate)', 'ocr(prediction, hq, sorted(batch["instances"], key=len, reverse=True), rng, gate)', ("test_images_keep",)),
    (
        "dropout applied at evaluation",
        TEXT,
        "        selected = [select_instances(items, self.config, grid) for items in instances]\n        if not",
        "        import random\n        from scalesr.instances import drop_instances\n"
        "        instances = drop_instances(instances, self.config, random.Random(0))\n"
        "        selected = [select_instances(items, self.config, grid) for items in instances]\n        if not",
        (OPTIONS,),
    ),
]

SHOWN = '                shown = {"all": torch.ones_like(cells), "focus": region, "bind": cells}\n'
CONDITIONING = [
    ("slots swapped", TEXT, '        if config["slot"] == "think":', '        if config["slot"] != "think":', (SEMANTICS,)),
    ("attach point one token early", TEXT, "self.attach = len(attach)\n        if self", "self.attach = len(attach) - 1\n        if self", (SEMANTICS,)),
    ("R1-09 attach point eight tokens early", TEXT, "encode_branches(model, cache, self.attach, token_ids)", "encode_branches(model, cache, self.attach - 8, token_ids)", (SEMANTICS,)),
    (
        "R2-09 user slot at the last occurrence of the prompt",
        TEXT,
        "            attach = base[: start + len(prompt)]\n",
        "            attach = base[: base.rindex(prompt) + len(prompt)]\n",
        ("test_user_attach",),
    ),
    ("instance time index off by one", TEXT, "index = torch.arange(attach, attach + length", "index = torch.arange(attach + 1, attach + 1 + length", (SEMANTICS,)),
    ("instance time index from the end of the prompt", TEXT, "index = torch.arange(attach, attach + length", "index = torch.arange(374, 374 + length", (SEMANTICS,)),
    ("instances encoded with spatial index 1", TEXT, "[index, torch.zeros_like(index), torch.zeros_like(index)]", "[index, torch.ones_like(index), torch.zeros_like(index)]", (SEMANTICS,)),
    ("instance tokens see later ones", TEXT, "device=device).triu(1)", "device=device).triu(length)", (SEMANTICS,)),
    ("instance tokens do not see themselves", TEXT, "device=device).triu(1)", "device=device).triu(0)", (SEMANTICS,)),
    ("template ignored", TEXT, 'self.config["template"].replace("{text}", instance["text"])', 'instance["text"]', (SEMANTICS,)),
    ("text lowercased", TEXT, '.replace("{text}", instance["text"])', '.replace("{text}", instance["text"].lower())', (SEMANTICS,)),
    ("all acts as bind", TEXT, SHOWN, SHOWN.replace("torch.ones_like(cells)", "cells"), (SEMANTICS,)),
    ("focus acts as bind", TEXT, SHOWN, SHOWN.replace('"focus": region', '"focus": cells'), (SEMANTICS,)),
    ("focus acts as all", TEXT, SHOWN, SHOWN.replace('"focus": region', '"focus": torch.ones_like(cells)'), (SEMANTICS,)),
    ("bind acts as focus", TEXT, SHOWN, SHOWN.replace('"bind": cells', '"bind": region'), (SEMANTICS,)),
    ("bind acts as all", TEXT, SHOWN, SHOWN.replace('"bind": cells', '"bind": torch.ones_like(cells)'), (SEMANTICS,)),
    ("region is the intersection", TEXT, "torch.stack(maps).any(0)", "torch.stack(maps).all(0)", (SEMANTICS,)),
    ("padding visible", TEXT, "visible = torch.zeros(len(selected), count, length + extra", "visible = torch.ones(len(selected), count, length + extra", (SEMANTICS,)),
    ("last prompt token hidden", TEXT, "visible[..., :length] = True", "visible[..., : length - 1] = True", (SEMANTICS,)),
    ("mask one column early", TEXT, "visible[index, :, length + start : length + stop]", "visible[index, :, length + start - 1 : length + stop - 1]", (SEMANTICS,)),
    ("mask written to the first sample", TEXT, "visible[index, :, length + start", "visible[0, :, length + start", (SEMANTICS,)),
    ("keys restart at the first instance in every sample", TEXT, "            start = 0\n            for cells, size", "            start = number = 0\n            for cells, size", (SEMANTICS,)),
    ("token order reversed", TEXT, "offset[index, start:stop] = torch.arange(size)", "offset[index, start:stop] = torch.arange(size).flip(0)", (SEMANTICS,)),
    ("keys of the wrong instance", TEXT, "                number += 1\n", "                number = (number + 2) % len(flat)\n", (SEMANTICS,)),
    ("position ignored", TEXT, '            if self.config["position"]:\n                key', "            if False:\n                key", (SEMANTICS,)),
    ("position always on", TEXT, '            if self.config["position"]:\n                key', "            if True:\n                key", (SEMANTICS,)),
    ("R1-09 anchor row and column swapped", TEXT, "rotary_emb_hw, key, anchors)", "rotary_emb_hw, key, anchors.flip(-1))", (SEMANTICS,)),
    ("anchor negated", TEXT, "rotary_emb_hw, key, anchors)", "rotary_emb_hw, key, -anchors)", (SEMANTICS,)),
    ("anchor at the last cell", TEXT, "[int(axis.min()) for axis", "[int(axis.max()) for axis", (SEMANTICS,)),
    ("R6-03 anchor at the first occupied cell", TEXT, "[int(axis.min()) for axis", "[int(axis[0]) for axis", (SEMANTICS,)),
    (
        "R5-04 anchors restart at the first instance in every sample",
        TEXT,
        "        encoded = encode_branches(model, cache",
        "        anchors = torch.cat([anchors[: len(items)] for items in selected])\n        encoded = encode_branches(model, cache",
        (SEMANTICS,),
    ),
    ("rotation of the temporal part", TEXT, "    return torch.cat((temporal, row, column), -1)\n", "    temporal = temporal.roll(1, -1)\n    return torch.cat((temporal, row, column), -1)\n", (SEMANTICS,)),
    ("rotated parts exchanged", TEXT, "torch.cat((temporal, row, column), -1)", "torch.cat((temporal, column, row), -1)", (SEMANTICS,)),
    ("column not rotated", TEXT, "    column = rotate(column, *rotation(column, anchors[:, 1:]))\n", "", (SEMANTICS,)),
    ("column rotated by the row", TEXT, "rotation(column, anchors[:, 1:])", "rotation(column, anchors[:, :1])", (SEMANTICS,)),
    ("temporal frequencies for the position", TEXT, "row = rotate(row, *rotation(row, anchors[:, :1]))", "row = rotate(row, *(t.square() for t in rotation(row, anchors[:, :1])))", (SEMANTICS,)),
    ("values rotated as well", TEXT, "rotary_emb_hw, key, anchors)\n", "rotary_emb_hw, key, anchors)\n                value = anchor_keys(layer.self_attn.rotary_emb_hw, value, anchors)\n", (SEMANTICS,)),
    ("instances of another layer", TEXT, "return [branches.added[layer] for layer in range(len(cache))]", "return [branches.added[max(layer - 1, 0)] for layer in range(len(cache))]", (SEMANTICS,)),
    ("shared prefix changed by the encoding", TEXT, "        self.added[layer_idx] = (key_states, value_states)\n", "        self.added[layer_idx] = (key_states, value_states)\n        self.prefix[layer_idx][0][..., -1, :] += 1\n", (SEMANTICS,)),
    ("prompt mask built on the prompt's device", TEXT, "native.create_block_causal_mask(torch.arange(prompt_ids.shape[1])).to(device)", "native.create_block_causal_mask(text_index)", ("test_encoding_on_another",)),
    ("prompt masks not checked", TEXT, "    if not ((mask == 0) == shown).all() or not ((mask == -torch.inf) == ~shown).all():\n", "    if False:\n", ("test_corrupted_masks",)),
    ("prompt masks checked for their values only", TEXT, "    if not ((mask == 0) == shown).all() or not ((mask == -torch.inf) == ~shown).all():\n", "    if not ((mask == 0) | (mask == -torch.inf)).all():\n", ("test_corrupted_masks",)),
    ("mask of the instances not checked", TEXT, '            attention_mask={"full_attention": checked_mask(mask)},\n', '            attention_mask={"full_attention": mask},\n', ("test_corrupted_masks",)),
    ("prompt device not made current", TEXT, 'return torch.cuda.device(device) if device.type == "cuda" else nullcontext()', "return nullcontext()", ("test_forwards_run_on",)),
    ("prompt device not made current for the instances", TEXT, "    with current_device(device):\n        model.language_model.model(", "    with nullcontext():\n        model.language_model.model(", ("test_forwards_run_on",)),
    ("R10-03 position lost in bfloat16 only", TEXT, '            if self.config["position"]:\n                key', '            if self.config["position"] and key.dtype != torch.bfloat16:\n                key', ("test_working_precision",)),
    ("R10-02 acceptance on another GPU than the current one", "tests/pixeltair/gpu_conditioning.py", "    select_device(args.device)\n", "", ("test_generator_gpu_is",)),
    ("R10-02 reference on another GPU than the current one", "tests/pixeltair/forward.py", "    select_device(args.device)\n", "", ("test_generator_gpu_is",)),
    ("R10-04 no check per image", "tests/pixeltair/checks.py", '    assert not wrong, f"{name}: images that lose', '    assert True, f"{name}: images that lose', ("test_batch_control",)),
    ("R10-04 non-finite outputs averaged", "tests/pixeltair/checks.py", '            assert torch.isfinite(result).all(), "an output is not finite"\n', "", ("test_batch_control",)),
    ("R10-05 keys and values not compared", "tests/pixeltair/checks.py", "                    same &= all(torch.equal(a.cpu(), b) for a, b in zip(pair, expected))\n", "                    pass\n", ("test_busy_prompts_compares",)),
    ("R11-01 no limit for single cells", "tests/pixeltair/checks.py", "largest = close_images(together, alone, CELL_LIMIT, name)", "largest = errors.max().item()", ("test_batch_control_checks_single",)),
    (
        "R11-02 values lost in positioned bfloat16 batches",
        TEXT,
        "            layers.append(\n                tuple(\n",
        '            if self.config["position"] and value.dtype == torch.bfloat16 and len(selected) > 1:\n                value = value * 0\n'
        "            layers.append(\n                tuple(\n",
        ("test_working_precision",),
    ),
    ("R11-02 a single instance not anchored in bfloat16", TEXT, '            if self.config["position"]:\n                key', '            if self.config["position"] and not (key.dtype == torch.bfloat16 and len(flat) == 1):\n                key', ("test_working_precision",)),
    (
        "R11-03 global_seq lost in bfloat16 next to a sample without text",
        TEXT,
        "        if not any(selected):\n            return None\n",
        '        lost = self.config["mode"] == "global_seq" and cache[0][0].dtype == torch.bfloat16\n'
        "        if not any(selected) or lost and not all(selected):\n            return None\n",
        ("test_working_precision",),
    ),
    ("R11-04 cuda without an index not resolved", "tests/pixeltair/forward.py", '    if device.type == "cuda" and device.index is None:\n', "    if False:\n", ("test_generator_gpu_is",)),
    ("R11-05 keys not compared", "tests/pixeltair/checks.py", "for a, b in zip(pair, expected))\n                wrong", "for a, b in zip(pair[1:], expected[1:]))\n                wrong", ("test_busy_prompts_compares",)),
    ("R11-05 values not compared", "tests/pixeltair/checks.py", "for a, b in zip(pair, expected))\n                wrong", "for a, b in zip(pair[:1], expected[:1]))\n                wrong", ("test_busy_prompts_compares",)),
    ("R11-06 a bfloat16 check removed from the script", "tests/pixeltair/gpu_conditioning.py", '"global_reference", "batch_invariance", "encodings")', '"batch_invariance", "encodings")', ("test_working_precision",)),
    ("R12-01 effects of the single images only", "tests/pixeltair/checks.py", "for shown, other in ((alone, together), (together, alone)):", "for shown, other in ((alone, together),):", ("test_batch_control",)),
    (
        "R12-02 mixed batches without their text, in inference in bfloat16",
        SLR,
        "        layers = self.offload.iter_layers()",
        "        if visible is not None and temporal is None and hidden.dtype == torch.bfloat16:\n"
        "            if not torch.is_grad_enabled() and (visible.any(1).sum(-1) == 374).any():\n"
        "                cache, visible = [(k[:, :, :374], v[:, :, :374]) for k, v in cache], None\n"
        "        layers = self.offload.iter_layers()",
        ("test_working_precision",),
    ),
    (
        "R12-02 mixed batches without their text inside the attention",
        "scalesr/models/attention.py",
        "    images = visible.new_ones(",
        "    if query.dtype == torch.bfloat16 and not torch.is_grad_enabled() and len(visible) == 3:\n"
        "        visible = visible & (torch.arange(visible.shape[-1], device=visible.device) < 374)\n"
        "    images = visible.new_ones(",
        ("test_working_precision",),
    ),
    ("R12-02 mixed batch not told from no text", "tests/pixeltair/checks.py", '            check_differs(f"{text} in a batch", together, plain, batch)\n', "", ("test_lost_text",)),
    ("R12-02 single sample not told from no text", "tests/pixeltair/checks.py", '                check_differs(f"{text} alone", alone, plain_alone[index], [items])\n', "", ("test_lost_text",)),
    ("R12-02 real images not told from no text", "tests/pixeltair/checks.py", '                check_differs(f"{name}, {size} at a time", result, without, selected)\n', "                pass\n", ("test_batch_control", "test_lost_text")),
    ("R12-02 real texts not compared with their encoding", "tests/pixeltair/checks.py", "            error = max(self.encodings([instances[i : i + n] for i in starts[n]]) for n in starts)\n", "            error = 0\n", ("test_lost_text",)),
    ("R12-03 limit for cells of 0.3", "tests/pixeltair/checks.py", "CELL_LIMIT = 0.2\n", "CELL_LIMIT = 0.3\n", ("test_batch_control_checks_single",)),
    ("R12-03 no limit for cells of global_seq", "tests/pixeltair/checks.py", "close_images(together, alone, CELL_LIMIT, name)", 'close_images(together, alone, CELL_LIMIT + (name == "global_seq"), name)', ("test_batch_control_checks_single",)),
    ("R13-01 layers without text accepted", "tests/pixeltair/checks.py", "        assert len(calls) == len(given), f", "        assert True, f", ("test_forwards_are_watched",)),
    ("R13-01 mask of the forward not compared", "tests/pixeltair/checks.py", "            assert same(shown, visible), f", "            assert True, f", ("test_forwards_are_watched",)),
    ("R13-01 temporal index not compared", "tests/pixeltair/checks.py", '            assert same(options.get("temporal"), temporal), ', "            assert True, ", ("test_forwards_are_watched",)),
    ("R13-01 given keys and values not copied", "tests/pixeltair/checks.py", "given.extend([tensor.detach().clone() for tensor in pair] for pair in args[3])", "given.extend(args[3])", ("test_forwards_are_watched",)),
    ("R13-05 keys of the forward not compared", "tests/pixeltair/checks.py", "zip((\"keys\", \"values\"), given[number], (key, value))", "list(zip((\"keys\", \"values\"), given[number], (key, value)))[1:]", ("test_forwards_are_watched",)),
    ("R13-05 values of the forward not compared", "tests/pixeltair/checks.py", "zip((\"keys\", \"values\"), given[number], (key, value))", "list(zip((\"keys\", \"values\"), given[number], (key, value)))[:1]", ("test_forwards_are_watched",)),
    (
        "R13-01 focus of a single sample seen by all, in place",
        SLR,
        "        layers = self.offload.iter_layers()",
        "        if visible is not None and len(visible) == 1:\n            visible.fill_(True)\n"
        "        layers = self.offload.iter_layers()",
        ("test_working_precision",),
    ),
    (
        "R13-01 text of mixed batches zeroed in place, in inference in bfloat16",
        SLR,
        "        layers = self.offload.iter_layers()",
        "        if visible is not None and hidden.dtype == torch.bfloat16 and not torch.is_grad_enabled():\n"
        "            if (visible.any(1).sum(-1) == 374).any():\n"
        "                for tensor in (t for pair in cache for t in pair):\n"
        "                    tensor[:, :, 374:] = 0\n"
        "        layers = self.offload.iter_layers()",
        ("test_working_precision",),
    ),
    ("R13-02 clear effects counted on either side", "tests/pixeltair/checks.py", "    assert visible >= 2, f", "    assert True, f", ("test_control_statistics",)),
    ("R13-03 lost cells accepted", "tests/pixeltair/checks.py", "    assert 1 - limit < low and high < 1 + limit, f", "    assert True, f", ("test_batch_control_checks_single",)),
    ("R13-03 lost cells looked for from one side", "tests/pixeltair/checks.py", "zip(effects, effects[::-1], masks):", "zip(effects[:1], effects[::-1], masks):", ("test_batch_control_checks_single",)),
    ("R13-04 user slot attached after the think block in bfloat16", TEXT, "encode_branches(model, cache, self.attach, token_ids)", "encode_branches(model, cache, 371 if cache[0][0].dtype == torch.bfloat16 else self.attach, token_ids)", ("test_working_precision",)),
    ("R13-04 encodings of the user slot not compared", "tests/pixeltair/checks.py", 'for s in ("think", "user")]', 'for s in ("think",)]', ("test_oracle_cells_are",)),
    ("R13 equal oracle cells accepted", "tests/pixeltair/checks.py", "                check_differs(name, outputs[first], outputs[second], batch)\n", "                pass\n", ("test_oracle_cells_are",)),
    ("R13 oracle cells of single samples only", "tests/pixeltair/checks.py", "        for batch in ([ITEMS], [ITEMS, ITEMS[:2]], [ITEMS, [], ITEMS[:2]]):", "        for batch in ([ITEMS],):", ("test_oracle_cells_are",)),
    ("R13 prompt of a sample without text lost in bfloat16, global_seq", TEXT, "prefixes.append([(k[index : index + 1], v[index : index + 1]) for k, v in cache])", "prefixes.append([(k[index : index + 1], v[index : index + 1] * (v.dtype != torch.bfloat16)) for k, v in cache])", ("test_working_precision",)),
    (
        "R13 prompt of batches changed in bfloat16",
        TEXT,
        "        encoded = encode_branches(model, cache",
        "        if len(selected) > 1 and cache[0][0].dtype == torch.bfloat16:\n            cache = [(k, v * 1.01) for k, v in cache]\n"
        "        encoded = encode_branches(model, cache",
        ("test_working_precision",),
    ),
    ("R14-01 number of generator calls not checked", "tests/pixeltair/checks.py", "        assert runs == [depth], f", "        assert True, f", ("test_forwards_are_watched",)),
    ("R14-02 encodings of bind not compared", "tests/pixeltair/checks.py", 'for v in ("all", "bind") for', 'for v in ("all",) for', ("test_oracle_cells_are",)),
    ("R14-02 encodings of bind compared in one slot", "tests/pixeltair/checks.py", 'for v in ("all", "bind") for s in ("think", "user")]', 'for v in ("all", "bind") for s in ("think", "user") if (v, s) != ("bind", "user")]', ("test_oracle_cells_are",)),
    ("R14-03 selection of the real images not compared", "tests/pixeltair/checks.py", "            assert used == selected, f", "            assert True, f", ("test_selection_of_the_real",)),
    ("R14-03 numbers not selected", "scalesr/instances.py", '        if eligible_text(instance["text"]):', '        if eligible_text(instance["text"]) and not instance["text"][0].isdigit():', ("test_selection",)),
    ("R14-04 type of the mask not compared", "tests/pixeltair/checks.py", "return actual.dtype == expected.dtype and torch.equal(actual, expected)", "return torch.equal(actual, expected)", ("test_forwards_are_watched",)),
    ("R14-05 time of the image not compared", "tests/pixeltair/checks.py", "                assert (indexes[0] == self.ids.shape[1]).all(), ", "                assert True, ", ("test_forwards_are_watched",)),
    ("R14-06 oracle cells that are not finite", "tests/pixeltair/checks.py", "                assert torch.isfinite(outputs[cell]).all(), f", "                assert True, f", ("test_oracle_cells_are",)),
    ("R14-07 nearly lost cells accepted", "tests/pixeltair/checks.py", "    assert ratio > left, f", "    assert True, f", ("test_control_statistics",)),
    ("R14-08 grid of 512x512 for every image", "tests/pixeltair/checks.py", "        grid = pixels.shape[-2] // 32, pixels.shape[-1] // 32\n", "        grid = GRID\n", ("test_forwards_are_watched",)),
    ("R9-01 seed on the smoke's allowlist", "tests/pixeltair/gpu_training.py", '    "train.max_steps",\n    "train.save_every",\n', '    "train.max_steps",\n    "train.seed",\n    "train.save_every",\n', ("test_smoke_overrides_keep",)),
    ("R3-01 conditioner keeps the model", TEXT, "        self.prompt = prompt\n", "        self.prompt = prompt\n        self.keep = model._build_t2i_query\n", ("test_conditioner_does_not",)),
]

GLOBAL = [
    ("global_seq: longest length for all samples", TEXT, "lengths[:, None].expand(-1, count),", "lengths.max().expand(len(lengths), count),", (SEMANTICS,)),
    ("R1-09 global_seq: temporal index of the plain prompt", TEXT, "            lengths[:, None].expand(-1, count),\n", "            None,\n", (SEMANTICS,)),
    ("global_seq: padding visible", TEXT, "real[:, None].expand(-1, count, -1)", "torch.ones_like(real)[:, None].expand(-1, count, -1)", (SEMANTICS,)),
    ("global_seq: slots swapped", TEXT, 'if self.config["slot"] == "user":\n            prompt', 'if self.config["slot"] != "user":\n            prompt', (SEMANTICS,)),
    ("global_seq: order by column", TEXT, "return min(y for _, y in points), min(x for x, _ in points)", "return min(x for x, _ in points), min(y for _, y in points)", ("test_global_order",)),
    ("R6-06 global_seq: order by the first point", TEXT, "return min(y for _, y in points), min(x for x, _ in points)", "return points[0][1], points[0][0]", ("test_global_order",)),
    ("global_seq: rows only, ties in manifest order", TEXT, "return min(y for _, y in points), min(x for x, _ in points)", "return min(y for _, y in points)", ("test_global_order",)),
    ("global_seq: manifest order", TEXT, "sorted(instances, key=corner)", "instances", (SEMANTICS,)),
    ("global_seq: think slot outside the think block", TEXT, '            think += addition + "\\n"\n', "            think = addition + think\n", ("test_global_order",)),
    ("global_seq: texts of the first sample", TEXT, "ids = self.global_tokens([item for item, _ in items])", "ids = self.global_tokens([item for item, _ in selected[0] or items])", (SEMANTICS,)),
]

CONSUMED = "    if max(grid) <= 16 and visible is not None:\n"
GENERATION = [
    ("mask ignored", SLR, CONSUMED, "    if visible is not None:\n        visible = torch.ones_like(visible)\n" + CONSUMED, (SEMANTICS,)),
    ("temporal override ignored", SLR, "index = indexes[i : i + 1] if i or temporal is None else temporal", "index = indexes[i : i + 1]", (SEMANTICS,)),
    ("temporal override on the row axis", SLR, "if i or temporal is None else temporal", "if i != 1 or temporal is None else temporal", (SEMANTICS,)),
    ("mask ignored above 512x512", SLR, "mask = None if visible is None else visible[:, None]", "mask = None", ("test_large_grid",)),
    ("image tokens masked by the text", ATTENTION, "images = visible.new_ones(", "images = visible.new_zeros(", (SEMANTICS,)),
    ("chunked mask misaligned", ATTENTION, "part = mask[..., index * chunk_size : (index + 1) * chunk_size, :]", "part = mask[..., :chunk_size, :]", ("test_partition_with_mask",)),
    (
        "R3-03 text ignored only with gradients",
        SLR,
        WINDOW,
        "    if visible is not None and torch.is_grad_enabled():\n        prefix, visible = [t[:, :, :374] for t in prefix], None\n" + WINDOW,
        (SEMANTICS,),
    ),
    (
        "R4-02 bind acts as all only with gradients",
        SLR,
        WINDOW,
        "    if visible is not None and torch.is_grad_enabled():\n        visible = visible.any(1, keepdim=True).expand_as(visible)\n" + WINDOW,
        (SEMANTICS,),
    ),
    ("R4-02 bind acts as all only in training (smoke alone)", SLR, WINDOW, "    if visible is not None and torch.is_grad_enabled():\n        visible = visible.any(1, keepdim=True).expand_as(visible)\n" + WINDOW, (SMOKE,)),
    ("R3-03 text ignored only with gradients (smoke alone)", SLR, WINDOW, "    if visible is not None and torch.is_grad_enabled():\n        prefix, visible = [t[:, :, :374] for t in prefix], None\n" + WINDOW, (SMOKE,)),
    ("R2-05 instances never reach the model", TRAINING, 'extra = {} if instances is None else {"instances": instances}', "extra = {}", (SMOKE,)),
    ("R1-05 instances ignored at inference", PIPELINE, "        if instances:\n", "        if False:\n", (OPTIONS,)),
    ("R1-05 stored text section ignored", BACKBONE, '{**config.get("text", {}), **(text or {})}', "{**(text or {})}", (OPTIONS,)),
    ("caller cannot override the stored section", BACKBONE, '{**config.get("text", {}), **(text or {})}', '{**(text or {}), **config.get("text", {})}', (OPTIONS,)),
    ("R1-04 understanding branch in training mode", TRAINING, "    base.language_model.eval()\n", "", ("test_modes_with_dropout",)),
    ("generation modules left in eval", TRAINING, '        if name.endswith("_mot_gen"):\n', "        if False:\n", ("test_modes_with_dropout",)),
]

SAMPLES = "            polygons, texts = [polygons[n] for n in keep], [texts[n] for n in keep]\n"
SUPERVISION = [
    ("crop: bottom edge not reversed", OCR, "along(points[half:][::-1], u)", "along(points[half:], u)", CROPS),
    ("crop: top and bottom exchanged", OCR, "    top, bottom = along(points[:half], u), along(points[half:][::-1], u)\n", "    bottom, top = along(points[:half], u), along(points[half:][::-1], u)\n", CROPS),
    ("R6-05 crop: only the four corners of the polygon", OCR, "    top, bottom = along(points[:half], u), along(points[half:][::-1], u)\n", "    top, bottom = along(points[[0, half - 1]], u), along(points[[-1, half]], u)\n", ("test_crop_follows",)),
    ("crop: read backwards", OCR, "    top, bottom = along(points[:half], u), along(points[half:][::-1], u)\n", "    u = u[::-1]\n    top, bottom = along(points[:half], u), along(points[half:][::-1], u)\n", CROPS),
    ("R1-03 crop: samples outside the box", OCR, "margin = np.minimum(0.5, length / 2)", "margin = 0 * length", CROPS),
    ("crop: corners aligned", OCR, "align_corners=False", "align_corners=True", CROPS),
    ("crop: x and y exchanged", OCR, "* scale - 1\n", "* scale - 1\n            grid = grid[..., ::-1].copy()\n", CROPS),
    ("crop: order of the images instead of the polygons", OCR, "return torch.cat(crops)[torch.tensor(order).argsort().to(images.device)]", "return torch.cat(crops)", CROPS),
    ("crop: always from the first image", OCR, "images[index : index + 1].float()", "images[:1].float()", CROPS),
    ("R5-03 transcriptions of the first instances", OCR, SAMPLES, SAMPLES.replace("[texts[n] for n in keep]", "texts[: len(keep)]"), PAIRS),
    ("polygons of the first instances", OCR, SAMPLES, SAMPLES.replace("[polygons[n] for n in keep]", "polygons[: len(keep)]"), PAIRS),
    ("ground-truth crops of the first instances", OCR, "real = real[torch.tensor(keep, dtype=torch.long, device=real.device)]", "real = real[: len(keep)]", PAIRS),
    ("crops of the ground truth in both places", OCR, "self.recognizer.features(rectified_crops(prediction, polygons, size))", "self.recognizer.features(rectified_crops(target + 0 * prediction, polygons, size))", PAIRS),
    ("readability judged on the output", OCR, "            real = rectified_crops(target, polygons, size)\n", "            real = rectified_crops(prediction, polygons, size)\n", PAIRS),
    ("readability read from the output", OCR, "read = self.recognizer.read(real)", "read = self.recognizer.read(rectified_crops(prediction, polygons, size))", PAIRS),
    ("readability ignored", OCR, 'if self.config["require_gt_readable"] and texts:', "if False:", PAIRS),
    ("readability without case", OCR, "if read[n] == texts[n]]", "if read[n].lower() == texts[n].lower()]", ("test_readable_gate",)),
    ("self-intersecting polygons accepted", OCR, '            and not self_intersects(instance["polygon"])\n', "", ("test_eligibility",)),
    ("texts that PARSeq cannot encode accepted", OCR, '            and self.recognizer.can_encode(instance["text"])\n', "", ("test_eligibility",)),
    ("R1-01 mean over the instances", OCR, "        images = len(prediction)\n", "        images = len(texts)\n", PAIRS),
    ("sum without the number of images", OCR, "        images = len(prediction)\n", "        images = 1\n", PAIRS),
    ("cap ignored", OCR, 'if len(numbers) > self.config["max_instances"]:', "if False:", ("test_capped", "test_instance_limit")),
    ("cap takes the first instances", OCR, 'numbers = sorted(rng.sample(numbers, self.config["max_instances"]))', 'numbers = numbers[: self.config["max_instances"]]', ("test_instance_limit", "test_capped")),
    ("cap over the batch", OCR, "for n, (index, _) in enumerate(polygons) if index == image]", "for n, (index, _) in enumerate(polygons)]", ("test_capped", "test_instance_limit")),
    ("cap before readability", OCR, "            keep = range(len(texts))\n", "            keep = self.limit(polygons, rng)\n", ("test_capped",)),
    ("eligible count after the cap", OCR, '"ocr_eligible": torch.tensor(float(len(eligible)))', '"ocr_eligible": torch.tensor(float(len(texts)))', ("test_capped",)),
    ("weights of the two terms exchanged", OCR, 'items["ocr_ce"] = loss * self.config["ce"]', 'items["ocr_ce"] = loss * self.config["feat"]', PAIRS),
    ("cross-entropy sees the next character", OCR, "device=memory.device).triu(1)", "device=memory.device).triu(2)", ("test_ce_does_not",)),
    ("cross-entropy averages over the padding", OCR, "return losses.sum(1) / (target != tokenizer.pad_id).sum(1)", "return losses.mean(1)", ("test_ce_matches",)),
    (
        "R6-02 upper and lower case exchanged in the vocabulary",
        OCR,
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
        ("test_vocabulary",),
    ),
    ("OCR loss on the low-quality image", TRAINER, 'ocr(prediction, hq, batch["instances"], rng, gate)', 'ocr(prediction, lq, batch["instances"], rng, gate)', (A0L1,)),
    ("OCR loss never called", TRAINER, "                if ocr is not None:\n", "                if False:\n", (A0L1,)),
    ("R2-05 OCR terms logged only", LOSSES, "    return sum(items.values()), items\n\n\ndef discriminator", '    return sum(v for k, v in items.items() if "ocr" not in k), items\n\n\ndef discriminator', (A0L1,)),
    (
        "R4-03 OCR detached on micro-batches that do not synchronise",
        TRAINER,
        '                    extra, counts = ocr(prediction, hq, batch["instances"], rng, gate)\n',
        '                    extra, counts = ocr(prediction, hq, batch["instances"], rng, gate)\n'
        "                    if not accelerator.sync_gradients:\n"
        "                        extra = {k: v.detach() for k, v in extra.items()}\n",
        (A0L1,),
    ),
    ("R3-08 TF32 inside the recognizer", OCR, "        cudnn.allow_tf32 = False\n        yield\n", "        yield\n", ("test_strict_float32",)),
    ("R3-08 matmul TF32 inside the recognizer", OCR, "            matmul.allow_tf32 = False\n", "            pass\n", ("test_strict_float32",)),
]

RUN = [
    ("R1-02 only the listed ids excluded", SATEXT, "if source_image(name) not in sources)", "if name not in excluded)", ("test_siblings",)),
    ("only the siblings excluded", SATEXT, "if source_image(name) not in sources)", "if source_image(name) not in sources or name in excluded)", ("test_siblings",)),
    ("exclusion ignored", SATEXT, "listed = read_ids(exclude_ids) if exclude_ids else []", "listed = []", ("test_siblings",)),
    ("R5-02 substituted or empty exclusion list", SATEXT, "if exclude_ids_sha256 is not None and", "if False and", ("test_wrong_exclusion",)),
    ("R5-02 digest not passed by the trainer", TRAINER, "            config.data.exclude_ids_sha256,\n", "", ("test_trainer_verifies",)),
    ("unknown excluded ids ignored", SATEXT, "        if missing:\n", "        if False:\n", ("test_wrong_exclusion",)),
    ("image of another record", SATEXT, 'path = self.directory / f"{self.ids[index]}.jpg"', 'path = self.directory / f"{self.ids[index - 1]}.jpg"', ("test_data.test_dataset",)),
    ("annotations of another record", SATEXT, "for i in range(self.stops[index], self.stops[index + 1])", "for i in range(self.stops[index - 1], self.stops[index])", ("test_data.test_dataset",)),
    ("polygons in another order than the texts", SATEXT, "self.polygons = np.stack(polygons) if", "self.polygons = np.stack(polygons[::-1]) if", ("test_data.test_dataset",)),
    ("annotations of a batch reversed", SATEXT, 'batch["instances"] = [sample["instances"] for sample in samples]', 'batch["instances"] = [sample["instances"] for sample in samples[::-1]]', ("test_data.test_dataset",)),
    ("R1-06 resume without a comparison", EXPERIMENT, "    if changed:\n", "    if False:\n", ("test_every_other_key",)),
    ("R2-01 unresolved configuration in the identity", EXPERIMENT, "OmegaConf.to_container(config, resolve=True)", "OmegaConf.to_container(config)", ("test_resume_refuses",)),
    ("R2-01 recognizer content not compared", EXPERIMENT, "file_sha256(ocr.checkpoint) if ocr.ce > 0", '"used" if ocr.ce > 0', ("test_every_other_key",)),
    ("R3-02 base model not compared", EXPERIMENT, "base_sha256(paths.base_model)", '"base"', ("test_every_other_key",)),
    ("R3-02 ConvNeXtV2 not compared", EXPERIMENT, "file_sha256(convnext) if convnext", '"file" if convnext', ("test_every_other_key",)),
    ("R3-02 DINOv3 not compared", EXPERIMENT, "file_sha256(paths.dinov3_weights)", '"file"', ("test_every_other_key",)),
    ("R4-01 initial weights not compared", EXPERIMENT, 'file_sha256(init) if init else "scratch"', '"any"', ("test_every_other_key",)),
    ("R4-01 seed on the allowlist", EXPERIMENT, '    "train.max_steps",\n', '    "train.max_steps",\n    "train.seed",\n', ("test_resume_refuses",)),
    ("R4-04 code not compared", EXPERIMENT, '{"code": code_sha256()}', '{"code": ""}', ("test_resume_refuses",)),
    ("R2-03 annotations not compared", EXPERIMENT, 'split.get("annotations_sha256")', "None", ("test_split_is",)),
    ("R2-03 retained ids not compared", EXPERIMENT, 'split.get("ids_sha256")', "None", ("test_split_is",)),
    ("R5-01 dotted keys accepted", CONFIG, "    wrong = list(dotted_keys(OmegaConf.to_container(given)))\n", "    wrong = []\n", ("test_dotted_keys",)),
    ("R5-01 duplicate names accepted", EXPERIMENT, "        if twice:\n", "        if False:\n", ("test_dotted_keys",)),
    ("R4-01 config.yaml overwritten by a resume", TRAINER, "        record = output / f\"config.resume-", "        _ = output / f\"config.resume-", ("test_resume_refuses",)),
    ("R3-05 learning rate zero", "scalesr/optimization.py", "        return 1.0\n", "        return 0.0\n", (A0L1,)),
    ("R4-05 VES not initialised", "scalesr/models/weights.py", "    ves.load_state_dict(fusion, strict=True)\n", "", (A0L1,)),
    ("initial weights not loaded", TRAINER, "        initialise_weights(model, config)\n", "        pass\n", (A0L1,)),
    ("R1-11 quoted boolean accepted", CONFIG, "    if not isinstance(ocr.require_gt_readable, bool):\n", "    if False:\n", ("test_training_configs",)),
    ("R2-10 booleans accepted as numbers", INSTANCES, " and not isinstance(value, bool) and math", " and math", ("test_training_configs",)),
    ("R3-07 float crop accepted", CONFIG, "    if any(isinstance(size, bool) or not isinstance(size, int) for size in ocr.crop):\n", "    if False:\n", ("test_training_configs",)),
    ("R6-07 eligibility probe without the digest", "tests/pixeltair/gpu_ocr.py", "exclude_ids, test_data.digest_of_configs()", "exclude_ids", ("test_wrong_exclusion",)),
    ("R7-01 cell error averaged over rows", "tests/pixeltair/checks.py", ".square().float(), 32).mean(-3)", ".square().float(), 32).mean(-2)", ("test_cell_error",)),
    ("R7-02 smoke reports another cell", "tests/pixeltair/gpu_training.py", "    check_definition(cell, config)\n", "", ("test_smoke_overrides_keep",)),
    ("reload: limits of float32 for bfloat16", "tests/pixeltair/checks.py", "    assert 0.4 < share < 1.6, f", "    assert 0.95 < share < 1.05, f", ("test_reload_share",)),
    ("reload: text lost in bfloat16 accepted", "tests/pixeltair/checks.py", "    assert 0.4 < share < 1.6, f", "    assert True, f", ("test_reload_share",)),
    ("reload: text altered in float32 accepted", "tests/pixeltair/checks.py", "    assert 0.95 < precise < 1.05, f", "    assert True, f", ("test_reload_share",)),
    ("reload: float32 with the prompt encoded in bfloat16", "tests/pixeltair/checks.py", ".prompt_cache = None  # encoded in bfloat16\n", "  # encoded in bfloat16\n", ("test_resume_and_reload",)),
    ("asl0-01 any initial weights accepted", "tests/pixeltair/gpu_training.py", "file_sha256(config.train.init_weights) != RELEASED:", "False:", ("test_smoke_overrides_keep",)),
    ("asl0-02 loaded weights not compared", "tests/pixeltair/gpu_training.py", '        assert not wrong, f"{len(wrong)} loaded', '        assert True, f"{len(wrong)} loaded', ("test_smoke_loads",)),
    ("asl0-02 loads not counted", "tests/pixeltair/gpu_training.py", "    assert len(loaded) == 3, f", "    assert True, f", ("test_smoke_loads",)),
    (
        "asl0-03 words of the sentence lost, its length kept",
        TEXT,
        "                prefix = encode_prompt(model, torch.tensor([ids]",
        "                extra = len(ids) - length\n"
        "                ids = [*ids[:364], *[ids[364]] * extra, *ids[364 + extra :]]\n"
        "                prefix = encode_prompt(model, torch.tensor([ids]",
        ("test_gradient_depends",),
    ),
    ("asl0 is bind", "configs/pixeltair/asl0.yaml", "  mode: global_seq\n  visibility: all\n", "  mode: branch\n  visibility: bind\n", ("test_training_configs", "test_smoke_overrides_keep")),
    ("asl0 has its sentence in the think block", "configs/pixeltair/asl0.yaml", "  slot: user\n", "  slot: think\n", ("test_training_configs", "test_smoke_overrides_keep")),
    ("asl0 without prompt dropout", "configs/pixeltair/asl0.yaml", "  prompt_dropout: 0.2\n", "  prompt_dropout: 0.0\n", ("test_training_configs",)),
    ("asl0 with OCR loss", "configs/pixeltair/asl0.yaml", "    ce: 0.0\n", "    ce: 0.05\n", ("test_training_configs", "test_smoke_overrides_keep")),
    ("asl0 smoke runs a1l0", "tests/pixeltair/gpu_training.py", '"asl0": ("asl0", [])', '"asl0": ("a1l0", [])', ("test_smoke_overrides_keep",)),
    ("asl0 defined as bind", "tests/pixeltair/gpu_training.py", '"asl0": (("global_seq", "all", False, "user"), False', '"asl0": (BIND, False', ("test_smoke_overrides_keep",)),
    ("asl1 is bind", "configs/pixeltair/asl1.yaml", "  mode: global_seq\n  visibility: all\n", "  mode: branch\n  visibility: bind\n", ("test_training_configs", "test_smoke_overrides_keep")),
    ("asl1 has its sentence in the think block", "configs/pixeltair/asl1.yaml", "  slot: user\n", "  slot: think\n", ("test_training_configs", "test_smoke_overrides_keep")),
    ("asl1 without prompt dropout", "configs/pixeltair/asl1.yaml", "  prompt_dropout: 0.2\n", "  prompt_dropout: 0.0\n", ("test_training_configs",)),
    ("asl1 without OCR loss", "configs/pixeltair/asl1.yaml", "    ce: 0.05  # initial guesses, not tuned: see docs/PIXELTAIR.md\n    feat: 0.1\n", "    ce: 0.0\n    feat: 0.0\n", ("test_training_configs", "test_smoke_overrides_keep")),
    ("asl1 with an OCR weight of its own", "configs/pixeltair/asl1.yaml", "    ce: 0.05  #", "    ce: 0.5  #", ("test_training_configs",)),
    ("asl1 writes to the folder of asl0", "configs/pixeltair/asl1.yaml", "results/pixeltair/asl1\n", "results/pixeltair/asl0\n", ("test_training_configs",)),
    ("asl1 smoke runs asl0", "tests/pixeltair/gpu_training.py", '"asl1": ("asl1", [])', '"asl1": ("asl0", [])', ("test_smoke_overrides_keep",)),
    ("asl1 smoke runs a1l1", "tests/pixeltair/gpu_training.py", '"asl1": ("asl1", [])', '"asl1": ("a1l1", [])', ("test_smoke_overrides_keep",)),
    ("asl1 defined as bind", "tests/pixeltair/gpu_training.py", '"asl1": (("global_seq", "all", False, "user"), True', '"asl1": (BIND, True', ("test_smoke_overrides_keep",)),
    ("asl1 defined without OCR loss", "tests/pixeltair/gpu_training.py", '"asl1": (("global_seq", "all", False, "user"), True', '"asl1": (("global_seq", "all", False, "user"), False', ("test_smoke_overrides_keep",)),
    ("asl1 text not checked next to the OCR loss", "tests/pixeltair/recording.py", "    check_text(config, record.forwards)\n", "    if config.text.mode != \"global_seq\" or config.loss.ocr.ce == 0:\n        check_text(config, record.forwards)\n", ("test_smoke_detects",)),
    ("asl1 OCR loss not checked next to a sentence", "tests/pixeltair/recording.py", "    check_ocr(config, record.micro, steps)\n", "    if config.text.mode != \"global_seq\":\n        check_ocr(config, record.micro, steps)\n", ("test_smoke_detects",)),
    ("asl1 reads another recognizer", "configs/pixeltair/asl1.yaml", "weights/parseq-bb5792a6.pt", "weights/parseq-other.pt", ("test_cells_name_the",)),
    ("asl1 starts from other weights", "configs/pixeltair/asl1.yaml", "scalesr_v1.safetensors", "scalesr_v2.safetensors", ("test_cells_name_the",)),
    ("asl1-R1-02 committed files not compared", "tests/pixeltair/test_data.py", "        check_pairs({name: committed_settings(path) for name, path in files.items()})\n", "        pass\n", ("test_cells_name_the",)),
    ("asl1-R1-02 recognizer replaced before the comparison", "tests/pixeltair/test_data.py", "OmegaConf.merge(DEFAULTS, OmegaConf.load(path))\n", 'OmegaConf.merge(DEFAULTS, OmegaConf.load(path), {"loss": {"ocr": {"checkpoint": "empty"}}})\n', ("test_cells_name_the",)),
    ("asl1-R1-02 initial weights replaced before the comparison", "tests/pixeltair/test_data.py", "OmegaConf.merge(DEFAULTS, OmegaConf.load(path))\n", 'OmegaConf.merge(DEFAULTS, OmegaConf.load(path), {"train": {"init_weights": "empty"}})\n', ("test_cells_name_the",)),
    ("asl1-R1-02 any recognizer accepted", "tests/pixeltair/gpu_training.py", "file_sha256(config.loss.ocr.checkpoint) != RECOGNIZER:", "False:", ("test_smoke_overrides_keep",)),
    ("asl1-R1-02 recognizer checked without OCR loss", "tests/pixeltair/gpu_training.py", "if DEFINITIONS[cell][1] and file_sha256", "if config.data.kind == \"satext\" and file_sha256", ("test_smoke_overrides_keep",)),
    ("asl1-R1-02 recognizer checked with bind only", "tests/pixeltair/gpu_training.py", "if DEFINITIONS[cell][1] and file_sha256", "if DEFINITIONS[cell][:2] == (BIND, True) and file_sha256", ("test_smoke_overrides_keep",)),
    ("asl1-R1-02 another recognizer pinned", "tests/pixeltair/gpu_training.py", "abc805f3d3dc7e57aae45c8ec4f7b7cd00", "abc805f3d3dc7e57aae45c8ec4f7b7cd01", ("test_smoke_overrides_keep",)),
    ("asl1-R1-03 dropout hides the words of a sentence from the OCR loss", TRAINER, 'ocr(prediction, hq, batch["instances"], rng, gate)', 'ocr(prediction, hq, instances if config.text.mode == "global_seq" else batch["instances"], rng, gate)', ("test_dropout_in_the_trainer",)),
    ("global_seq: dropped sample without the released prompt", TEXT, "prefixes.append([(k[index : index + 1], v[index : index + 1]) for k, v in cache])", "prefixes.append([(k[index : index + 1], v[index : index + 1] * 0) for k, v in cache])", ("test_sentences_in",)),
    ("R7-04 optimizer moments not restored", CHECKPOINT, "        opt.load_state_dict(values)\n", "        pass\n", ("test_resume_restores",)),
    ("R7-04 schedulers not restored", CHECKPOINT, "        schedule.load_state_dict(values)\n", "        pass\n", ("test_resume_restores",)),
    ("R7-04 EMA not restored", CHECKPOINT, '    ema.shadow = training["ema"]\n', "", ("test_resume_restores",)),
    ("R2-06 uncapped share reported", "tests/pixeltair/gpu_ocr.py", '"supervised": min(readable, limit)', '"supervised": readable', ("test_supervised_share",)),
]

REPORTS = [
    ("reports: random numbers not restored", "scalesr/validation.py", "        restore_random_state(state)\n", "        pass\n", ("leave_a_run_without_text",)),
    ("reports: model left in eval mode", "scalesr/validation.py", "            module.training = training\n", "", ("test_validation_measures",)),
    ("reports: buffers of the first forward kept", "scalesr/validation.py", "            module._buffers.clear()\n            module._buffers.update(buffers)\n", "", ("test_two_processes_with_reports",)),
    ("reports: EMA weights left in the model", "scalesr/validation.py", "        for parameter, value in zip(parameters, own):\n            parameter.data = value\n", "        pass\n", ("test_validation_measures",)),
    ("reports: trained weights shown as EMA", "scalesr/validation.py", '(("ema", ema.shadow), ', '(("ema", [p.data for p in parameters]), ', ("test_validation_measures",)),
    ("reports: never with text", "scalesr/validation.py", "instances = [self.instances[number]] if with_text else None", "instances = None", ("test_validation_measures",)),
    ("reports: words compared without case", "scalesr/validation.py", "sum(a == b for a, b in zip(read, texts))", "sum(a.lower() == b.lower() for a, b in zip(read, texts))", ("test_scores",)),
    ("reports: outputs not clamped", "scalesr/validation.py", "error = (output.clamp(-1, 1) - target)", "error = (output - target)", ("test_scores",)),
    ("reports: validates on test images", SATEXT, "records.keys() - excluded - set(self.ids)", "records.keys() - set(self.ids)", ("test_validation_images",)),
    ("reports: last micro-batch instead of the mean", "scalesr/logbook.py", "self.sums.get(name, 0) + value.detach().double()", "value.detach().double() * self.batches", ("test_values_of_a_step",)),
    ("reports: inputs drawn anew", "scalesr/validation.py", "        seed = int.from_bytes(", "        seed = int(torch.randint(2**31, ())) or int.from_bytes(", ("test_validation_images",)),
    ("reports: inputs made with any number of threads", "scalesr/validation.py", "    if torch.get_num_threads() != 1:", "    if False:", ("test_validation_images",)),
    ("reports: other validation inputs accepted", "scalesr/validation.py", "    if found != sha256:", "    if False:", ("test_validation_images",)),
    ("reports: inputs of another data set", "scalesr/validation.py", "if not inputs or inputs.keys() != dataset.held_out.keys():", "if False:", ("test_validation_images",)),
    ("reports: failed pictures end the training", "scalesr/validation.py", "        except OSError as problem:", "        except KeyError as problem:", ("test_reports_that_cannot",)),
    ("reports: validation of other weights reused", "scalesr/logbook.py", 'r.get("validation_of") == subject', '"validation_of" in r', ("test_validations_of_a",)),
    ("reports: validation of another continuation reused", "scalesr/logbook.py", 'if old["step"] <= row["resumed_from"]]', "]", ("test_history",)),
    ("reports: resumption not noted", "scalesr/logbook.py", "        if resumed_from is not None:\n            self.recording", "        if False:\n            self.recording", ("test_uploads_are_named", "test_validations_of_a")),
    ("reports: failed record ends the training", "scalesr/logbook.py", 'self.attempt(self.what, lambda: self.write(row))', "not self.write(row)", ("test_reports_that_cannot",)),
    ("reports: written behind a damaged line", "scalesr/logbook.py", 'line = line if handle.read(1) == b"\\n" else b"\\n" + line', "pass", ("test_reports_that_cannot",)),
    ("reports: end of the training waits for the upload", "scalesr/logbook.py", 'communicate(b"finish\\n", timeout=CLOSE_SECONDS)', 'communicate(b"finish\\n", timeout=60)', ("test_upload_failures",)),
    ("reports: hanging upload left behind", "scalesr/logbook.py", "for number in (signal.SIGTERM, signal.SIGKILL):", "for number in ():", ("test_upload_failures",)),
    ("reports: dead upload not started again", "scalesr/logbook.py", "        if self.uploads.poll() is not None:  # it died", "        if False:  # it died", ("test_upload_failures",)),
    ("reports: W&B run without an account", "scalesr/logbook.py", "        if not value:\n", "        if False:\n", ("test_where_a_run",)),
    ("reports: W&B run moves on resume", "scalesr/logbook.py", "    if resume:\n        try:", "    if False:\n        try:", ("test_where_a_run",)),
    ("reports: W&B sweep accepted", "scalesr/logbook.py", "    if upload.foreign_context():", "    if False:", ("test_where_a_run",)),
    ("reports: missing package not reported", "scalesr/logbook.py", '    if PathFinder.find_spec("wandb") is None:', "    if False:", ("test_missing_package",)),
    ("reports: wandb in the training process", TRAINER, 'sys.modules.setdefault("wandb", None)\n', "", ("test_training_process",)),
    ("reports: learning rate of the next step", TRAINER, '                rate = optimizer.param_groups[0]["lr"]\n                optimizer.step()\n                schedule.step()\n', '                optimizer.step()\n                schedule.step()\n                rate = optimizer.param_groups[0]["lr"]\n', ("test_values_of_a_step",)),
    ("reports: lines sent twice", "scalesr/upload.py", "    present = 0 if offline else run.step", "    present = 0", ("test_uploads_are_named",)),
    ("reports: one failure ends the upload", "scalesr/upload.py", "            if not args.follow:\n                sys.exit(1)", "            sys.exit(1)", ("test_upload_failures",)),
    ("reports: upload misses the end of the training", "scalesr/upload.py", "            if ready or os.getppid() != parent:", "            if ready:", ("test_upload_outlives",)),
    ("reports: sweep in a settings file accepted", "scalesr/upload.py", "    if context.sweep_id or context.launch:", "    if context.launch:", ("test_settings_files",)),
    ("reports: launch in a settings file accepted", "scalesr/upload.py", "    if context.sweep_id or context.launch:", "    if context.sweep_id:", ("test_settings_files",)),
    ("reports: another run than asked for accepted", "scalesr/upload.py", "    if any(found[name] != destination[name] for name in IDENTITY):\n        raise Refused(f\"wandb", "    if False:\n        raise Refused(f\"wandb", ("test_upload_to_another",)),
    ("reports: delivered to the run that was asked for", "scalesr/upload.py", "IDENTITY = (\"entity\", \"project\", \"id\")", "IDENTITY = (\"entity\", \"project\")", ("test_upload_to_another",)),
    ("reports: blocked upload never ends", "scalesr/upload.py", "        time.sleep(LAST_SECONDS)\n", "        time.sleep(1000)\n", ("test_blocked_upload",)),
    ("reports: upload goes on after a change of the run", "scalesr/upload.py", "        # Asked after reading: lines written for another destination come after the change of the file.\n        check_destination(output, destination)\n", "", ("test_upload_stops_when",)),
    ("reports: statistics of all cards", "scalesr/upload.py", "x_disable_stats=True, x_disable_machine_info=True", "", ("test_uploads_are_named",)),
    ("reports: number of validation images not uploaded", "scalesr/upload.py", '    if "validation_of" in row:', "    if False:", ("test_number_of_validation",)),
    ("reports: WANDB_MODE ignored by hand", "scalesr/upload.py", 'args.offline or os.environ.get("WANDB_MODE") == "offline"', "args.offline", ("test_settings_files",)),
    ("reports: fresh start over old reports", TRAINER, 'for name in ("train.log", *REPORTS) if', 'for name in ("train.log",) if', ("test_fresh_start",)),
    ("reports: pictures written over", "scalesr/validation.py", "        while folder.exists():", "        while False:", ("test_validations_of_a", "test_reports_leave")),
    ("reports: damaged run file ends the resume", "scalesr/logbook.py", "        except (OSError, ValueError):\n            return  # none", "        except FileNotFoundError:\n            return  # none", ("test_resume_with",)),
    ("reports: damaged run file replaced", "scalesr/logbook.py", "            upload.read_run(path)  # never replaced", "            path.unlink()  # never replaced", ("test_resume_with",)),
    ("reports: unreadable record ends the resume", "scalesr/logbook.py", 'lambda: self.path.is_file() and self.write({"resumed_from": resumed_from}),\n            )', 'lambda: None) if self.path.is_file() else True', ("test_resume_with",)),
    ("reports: damaged line stops the upload", "scalesr/upload.py", "        except ValueError:\n            row = None", "        except KeyError:\n            row = None", ("test_reports_that_cannot",)),
    ("prompt devices: empty list means none", TRAINING, 'if config.text.mode == "none" or config.text.prompt_device is None:', 'if config.text.mode == "none" or not config.text.prompt_device:', ("test_prompt_devices_per",)),
    ("reports: every process reports", TRAINER, "if accelerator.is_main_process and (config.logging.wandb", "if (config.logging.wandb", ("test_two_processes_with_reports",)),
    ("reports: part of the experiment", EXPERIMENT, '    "validation.weights",\n', "", ("test_report_options",)),
    ("prompt devices: all processes use the first", TRAINING, "    return devices[process]\n", "    return devices[0]\n", ("test_prompt_devices_per",)),
    ("prompt devices: number not checked", TRAINING, "    if len(devices) != processes:\n", "    if False:\n", ("test_prompt_devices_per",)),
    ("prompt devices: on the generator of another process", TRAINING, "card != rank and card < processes:", "False:", ("test_prompt_devices_per",)),
    ("prompt devices: card that does not exist", TRAINING, "card >= torch.cuda.device_count():", "False:", ("test_prompt_devices_per",)),
    ("prompt devices: checked after the model is loaded", TRAINER, "    prompt_card = own_prompt_device(\n        config, accelerator.process_index, accelerator.num_processes, accelerator.device\n    )\n", "    training_model(config)\n    prompt_card = own_prompt_device(\n        config, accelerator.process_index, accelerator.num_processes, accelerator.device\n    )\n", ("test_prompt_devices_per",)),
    ("prompt devices: branch not left out by DDP", TRAINING, "{name for name, tensor in named if id(tensor) in apart}", "set()", ("test_understanding_branch_is",)),
]

COMPARE = "scripts/phase2/training/compare_audits.py"
LOGBOOK, SMOKES, RECORDING = "scalesr/logbook.py", "tests/pixeltair/gpu_training.py", "tests/pixeltair/recording.py"
CHOICE = ("test_gates_choose",)
GATED = ("test_gates_in_the_trainer",)
REFUSED = ("test_compare_audits",)
GATES = [
    ("gate: all supervises the hinted words", OCR, "            self.supervised = self.common\n", "            self.supervised = self.guided\n", CHOICE),
    ("gate: hinted supervises all words", OCR, "            self.supervised = self.guided\n", "            self.supervised = self.common\n", CHOICE),
    ("gate: random takes the hinted words", OCR, "sorted(self.rng.sample(places, len(guided)))", "guided", ("test_random_gate_ignores",)),
    ("gate: random takes the first words", OCR, "sorted(self.rng.sample(places, len(guided)))", "places[: len(guided)]", ("test_random_gate_ignores",)),
    ("gate: random takes one word less", OCR, "self.rng.sample(places, len(guided))", "self.rng.sample(places, max(len(guided) - 1, 0))", CHOICE),
    ("gate: random counts hinted words outside the common set", OCR, "for places, guided in zip(self.common, self.guided)", "for places, guided in zip(self.common, self.hinted)", CHOICE),
    ("gate: random choice not in order", OCR, "sorted(self.rng.sample(places, len(guided)))", "self.rng.sample(places, len(guided))", GATED),
    ("gate: words that are not hinted", OCR, "if place in hinted]", "if place not in hinted]", CHOICE),
    ("gate: hints of another image", OCR, "for places, hinted in zip(self.common, self.hinted)", "for places, hinted in zip(self.common, self.hinted[::-1])", CHOICE),
    ("gate: unknown name accepted", OCR, '            raise ValueError(f"Unknown loss.ocr.gate: {self.name}")', "            self.supervised = self.common", CHOICE),
    ("gate: choice not applied", OCR, "                keep = [n for n in keep if places[n] in supervised]\n", "", CHOICE),
    ("gate: chooses before the cap", OCR, "supervised = gate(eligible, common)", "supervised = gate(eligible, eligible)", CHOICE),
    ("gate: positions among the usable words", OCR, "places.append((index, place))", "places.append((index, len(places)))", CHOICE),
    (
        "gate: validation gated by its configuration",
        OCR,
        "            if gate is not None:\n                supervised",
        '            gate = gate or Gate(self.config["gate"], [[] for _ in instances], rng)\n            if gate is not None:\n                supervised',
        ("test_gate_all_is", "test_validation_is_not_gated"),
    ),
    ("gate: common set counted after the gate", OCR, '"ocr_set": torch.tensor(float(len(common)))', '"ocr_set": torch.tensor(float(len(texts)))', CHOICE),
    ("gate: supervised counted as hinted", OCR, "sum(map(len, gate.guided))", "sum(map(len, gate.supervised))", CHOICE),
    ("gate: hints before the dropout", TRAINER, "hinted_instances(kept, config.text", 'hinted_instances(batch["instances"], config.text', GATED),
    ("gate: hints without the selection of the conditioner", TRAINER, "[[item for item, _ in select_instances(items, config, grid)] for items in kept]", "kept", GATED),
    ("gate: hints on another grid", TRAINER, "tuple(length // CELL for length in size)", "tuple(length // CELL // 4 for length in size)", GATED),
    ("gate: always all", TRAINER, "                        config.loss.ocr.gate,\n", '                        "all",\n', GATED),
    ("gate: the same draw at every step", TRAINER, "random.Random(origin_seed + 999989999)", "random.Random(999989999)", GATED),
    ("gate: the draw of the cap", TRAINER, "random.Random(origin_seed + 999989999)", "random.Random(origin_seed + 888878888)", GATED),
    ("gate: the draw of the dropout", TRAINER, "random.Random(origin_seed + 999989999)", "random.Random(origin_seed + 777767777)", GATED),
    ("gate: default is hinted", CONFIG, '    "gate": "all",', '    "gate": "hinted",', ("test_partial_configs",)),
    ("gate: unknown name in the configuration", CONFIG, "    if ocr.gate not in OCR_GATES:\n", "    if False:\n", ("test_partial_configs",)),
    ("gate: accepted without text", CONFIG, '    if ocr.gate != "all" and text["mode"] == "none":\n', "    if False:\n", ("test_partial_configs",)),
    ("audit: step before the update", TRAINER, '"step": step + 1,', '"step": step,', GATED),
    ("audit: no micro-batch", TRAINER, '"micro_batch": batch_index,', '"micro_batch": 0,', GATED),
    ("audit: every process is the first", TRAINER, '"rank": accelerator.process_index,', '"rank": 0,', ("test_two_processes_with_a_gate",)),
    ("audit: ids of a batch reversed", TRAINER, '"ids": batch["id"],', '"ids": batch["id"][::-1],', GATED),
    ("audit: hinted shown as kept", TRAINER, '"kept": places(batch["instances"], kept),', '"kept": gate.hinted,', GATED),
    ("audit: only the common words shown as hinted", TRAINER, '"hinted": gate.hinted,', '"hinted": gate.guided,', GATED),
    ("audit: supervised shown as common", TRAINER, '"common": gate.common,', '"common": gate.supervised,', GATED),
    ("audit: common shown as supervised", TRAINER, '"supervised": gate.supervised,', '"supervised": gate.common,', GATED),
    ("audit: eligible after the cap", OCR, "sum(image == n for image, _ in eligible)", "sum(image == n for image, _ in common)", GATED),
    ("audit: all processes write one file", TRAINER, "Audit(output, accelerator.process_index,", "Audit(output, 0,", ("test_two_processes_with_a_gate",)),
    ("audit: resumption not noted", TRAINER, "audit = Audit(output, accelerator.process_index, logger, step if resume else None)", "audit = Audit(output, accelerator.process_index, logger)", ("test_audit_of_a_resumed",)),
    ("audit: fresh start over an old one", LOGBOOK, '"validation", AUDIT)', '"validation")', ("test_fresh_start",)),
    ("audit: a folder that cannot be made ends the training", LOGBOOK, "self.recording = self.attempt(self.what, lambda: self.path.parent.mkdir(exist_ok=True))", "self.path.parent.mkdir(exist_ok=True)", ("test_audit_that_cannot",)),
    ("audit: an existing folder switches it off", LOGBOOK, "mkdir(exist_ok=True)", "mkdir()", ("test_audit_of_a_resumed",)),
    ("partial_all_ocr is gated", "configs/pixeltair/partial_all_ocr.yaml", "    gate: all\n", "    gate: hinted\n", ("test_partial_configs",)),
    ("partial_all_ocr leaves its gate to the default", "configs/pixeltair/partial_all_ocr.yaml", "    gate: all\n", "", ("test_partial_configs",)),
    ("partial_random_gate is hinted", "configs/pixeltair/partial_random_gate.yaml", "    gate: random_matched\n", "    gate: hinted\n", ("test_partial_configs",)),
    ("partial_cond_gate is random", "configs/pixeltair/partial_cond_gate.yaml", "    gate: hinted\n", "    gate: random_matched\n", ("test_partial_configs",)),
    ("partial_cond_gate writes to another folder", "configs/pixeltair/partial_cond_gate.yaml", "results/pixeltair/partial_cond_gate\n", "results/pixeltair/partial_random_gate\n", ("test_partial_configs",)),
    ("partial_cond_gate with another prompt dropout", "configs/pixeltair/partial_cond_gate.yaml", "  prompt_dropout: 0.2\n", "  prompt_dropout: 0.1\n", ("test_partial_configs",)),
    ("partial_random_gate hides no word", "configs/pixeltair/partial_random_gate.yaml", "  instance_dropout: 0.4\n", "  instance_dropout: 0.0\n", ("test_partial_configs",)),
    ("partial_all_ocr trains on the development split", "configs/pixeltair/partial_all_ocr.yaml", "exclude_ids: configs/pixeltair/phase2_exclude_ids.txt", "exclude_ids: configs/pixeltair/satext_test_ids.txt", ("test_partial_configs",)),
    ("partial_random_gate does not verify its split", "configs/pixeltair/partial_random_gate.yaml", "aa93c3020056944c77a8dfecb4a2e0d7d2ee72341b5ba18293462726817eedde", "null", ("test_partial_configs",)),
    ("a test image in the split of phase 2", "configs/pixeltair/phase2_exclude_ids.txt", "sa_827622_crop_0\n", "", ("test_phase2_split",)),
    ("smoke of partial_all_ocr runs another cell", SMOKES, '"partial_all_ocr": ("partial_all_ocr", LAUNCH)', '"partial_all_ocr": ("partial_cond_gate", LAUNCH)', ("test_smoke_overrides_keep",)),
    ("smoke of partial_random_gate runs another cell", SMOKES, '"partial_random_gate": ("partial_random_gate", LAUNCH)', '"partial_random_gate": ("partial_cond_gate", LAUNCH)', ("test_smoke_overrides_keep",)),
    ("smoke of partial_cond_gate runs another cell", SMOKES, '"partial_cond_gate": ("partial_cond_gate", LAUNCH)', '"partial_cond_gate": ("partial_random_gate", LAUNCH)', ("test_smoke_overrides_keep",)),
    ("smoke of partial_cond_gate defined as all", SMOKES, '"partial_cond_gate": "hinted"}', '"partial_cond_gate": "all"}', ("test_smoke_overrides_keep",)),
    ("smokes of phase 2 with another accumulation", SMOKES, '["train.gradient_accumulation_steps=8"]', '["train.gradient_accumulation_steps=4"]', ("test_smoke_overrides_keep",)),
    ("smokes of phase 2 write the optimizer states", SMOKES, 'if Path(path).name != "training.pt":', "if True:", ("test_smoke_keeps_one",)),
    ("smokes of phase 1 without a resumable state", SMOKES, "saving = contextlib.nullcontext() if resumable else without_optimizer_states()", "saving = without_optimizer_states()", ("test_smoke_keeps_one",)),
    ("smoke checks the split of stage 1 only", SMOKES, 'check_split(seen["dataset"], config.data.exclude_ids_sha256)', 'check_split(seen["dataset"], None)', ("test_smoke_keeps_one",)),
    ("smoke: split of phase 2 not told from stage 1", "tests/pixeltair/test_data.py", "    if digest == PHASE2_DIGEST:\n", "    if False:\n", ("test_phase2_split",)),
    ("smoke: audit not compared with the run", RECORDING, "            assert line[name] == found, f", "            assert True, f", ("test_recorder_detects",)),
    ("smoke: rule of the gate not checked", RECORDING, "            assert right[config.loss.ocr.gate], f", "            assert True, f", ("test_recorder_detects",)),
    ("smoke: counts not compared with the audit", RECORDING, '        assert logged == [sum(line["eligible"]), *counts], f', "        assert True, f", ("test_recorder_detects",)),
    ("smoke: encoded words not compared", RECORDING, '        assert entry.get("encoded", True), ', "        assert True, ", ("test_recorder_detects",)),
    ("smoke: values that are not finite accepted", RECORDING, "        assert all(map(math.isfinite, values)), f", "        assert True, f", ("test_recorder_detects",)),
    ("smoke: copies of DDP taken for foreign instances", RECORDING, "    record.copied = isinstance(model, DistributedDataParallel) and bool(model.device_ids)\n", "    pass\n", ("test_smoke_in_two",)),
    ("smoke: copies matched by their content", RECORDING, 'own["polygon"] is one["polygon"]', '(own["polygon"] == one["polygon"]).all()', ("test_positions_of",)),
    ("smoke: text of a copy not compared", RECORDING, ' and own["text"] == one["text"]', "", ("test_positions_of",)),
    ("smoke: copies accepted without DDP", RECORDING, "        if copied:\n", "        if True:\n", ("test_positions_of",)),
    ("smoke: CPU processes without the copies of the cards", "tests/pixeltair/tiny_training.py", "    torch.nn.parallel.DistributedDataParallel = CopyingDDP  # where accelerate looks it up\n", "", ("test_two_processes_draw",)),
    ("smoke: later processes do not say that they are done", SMOKES, "        notes[rank].touch()\n", "", ("test_smoke_waits",)),
    ("smoke: first process does not wait for the others", SMOKES, "    end = time.monotonic() + seconds\n", "    return\n", ("test_smoke_waits",)),
    ("smoke: audit not read", RECORDING, "    check_finite(record)\n    check_audit(config, record)\n", "    check_finite(record)\n", ("test_recorder_detects",)),
    ("audits: all not checked", COMPARE, '"all": supervised != common,', '"all": False,', REFUSED),
    ("audits: hinted not checked", COMPARE, '"hinted": supervised != both,', '"hinted": False,', REFUSED),
    ("audits: random number not checked", COMPARE, "len(supervised) != len(both) or not set(supervised)", "not set(supervised)", REFUSED),
    ("audits: random outside the common set", COMPARE, "len(supervised) != len(both) or not set(supervised) <= set(common)", "len(supervised) != len(both)", REFUSED),
    ("audits: instances listed twice accepted", COMPARE, "if any(len(set(items)) != len(items) for", "if False and any(len(set(items)) != len(items) for", REFUSED),
    ("audits: hinted without being kept", COMPARE, "if not set(hinted) <= set(kept) or len(hinted) > hints:", "if len(hinted) > hints:", REFUSED),
    ("audits: more hints than the limit", COMPARE, "if not set(hinted) <= set(kept) or len(hinted) > hints:", "if not set(hinted) <= set(kept):", REFUSED),
    ("audits: size of the common set not checked", COMPARE, "        if len(common) != min(eligible, cap):", "        if False:", REFUSED),
    ("audits: ids not compared", COMPARE, 'SHARED = ("ids", ', "SHARED = (", REFUSED),
    ("audits: kept not compared", COMPARE, '("ids", "kept", "hinted",', '("ids", "hinted",', REFUSED),
    ("audits: eligible not compared", COMPARE, '"common", "eligible")\nLISTS', '"common")\nLISTS', REFUSED),
    ("audits: missing steps accepted", COMPARE, "    if found != list(range(1, steps + 1)):", "    if False:", REFUSED),
    ("audits: incomplete steps accepted", COMPARE, "        if len(batches) != accumulation and not", "        if False and not", REFUSED),
    ("audits: jumps between steps accepted", COMPARE, "        if after not in (None, 0, batches[-1] + 1):", "        if False:", ("test_compare_audits_sequence",)),
    ("audits: jumps inside a step accepted", COMPARE, "        if batches != list(range(first, first + len(batches))):", "        if False:", ("test_compare_audits_sequence",)),
    ("audits: end of the data refused", COMPARE, "and not (len(batches) < accumulation and after == 0)", "", ("test_compare_audits_sequence",)),
    ("audits: damaged line accepted", COMPARE, "    if None in lines:\n", "    lines = [line for line in lines if line]\n    if False:\n", REFUSED),
    ("audits: lines before a resume kept", COMPARE, 'if old and old["step"] <= resumed[-1]]', "if old]", REFUSED),
    ("audits: lines of another process accepted", COMPARE, 'if line["rank"] != rank),', "if False),", REFUSED),
    ("audits: missing processes accepted", COMPARE, "if OmegaConf.is_list(devices) and len(devices) != len(files):", "if False:", REFUSED),
    ("audits: equal gates accepted", COMPARE, "        if gate in runs:\n", "        if False:\n", REFUSED),
    ("audits: runs without an effect accepted", COMPARE, "            if not count:\n", "            if False:\n", REFUSED),
    ("audits: longer run accepted", COMPARE, "max(map(len, [*first.values()", "min(map(len, [*first.values()", REFUSED),
    ("audits: last difference named", COMPARE, "step, first = problems[0]", "step, first = problems[-1]", REFUSED),
    ("audits: other runs than the first not compared", COMPARE, 'common = [matched("all", gate, runs) for gate in GATES[1:]]', 'common = [matched("all", "random_matched", runs), None]', REFUSED),
    ("audits: problems do not fail", COMPARE, "    return not problems\n", "    return True\n", REFUSED),
    ("gate: every process draws like the first", TRAINER, "random.Random(origin_seed + 999989999)", "random.Random(origin_seed - accelerator.process_index + 999989999)", ("test_two_processes_draw",)),
    ("audits: unfinished run accepted", COMPARE, 'good = ranks, good and right and done', 'good = ranks, good and right', REFUSED),
    ("audits: marker of the last checkpoint not needed", COMPARE, '(f"state/step-{steps:04d}/complete", ', "(", REFUSED),
    ("audits: averaged weights not needed", COMPARE, ', f"weights/ema-step-{steps:04d}.safetensors"):', ",):", REFUSED),
    ("audits: agreement of an unfinished run beyond its end", COMPARE, "step = min([*ends, *(last for last in common if last is not None)])", "step = max(ends)", REFUSED),
    ("audits: agreement counts the first other step", COMPARE, "    return step - 1\n", "    return step\n", REFUSED),
    ("audits: resumes not compared with the folder", COMPARE, "        if missing or noted != resumed[0]:", "        if False:", REFUSED),
    ("audits: configurations of resumes ignored", COMPARE, "sorted((files - set(noted)) | set(again - Counter(noted)))", "sorted(set(again - Counter(noted)))", REFUSED),
    ("audits: repeated steps in the log ignored", COMPARE, "sorted((files - set(noted)) | set(again - Counter(noted)))", "sorted(files - set(noted))", REFUSED),
    ("audits: random draw not repeated", COMPARE, "supervised != sorted(rng.sample(common, len(both))):", "False:", REFUSED),
    ("audits: random draw without the process", COMPARE, ' * 1009 + line["rank"]\n', " * 1009\n", ("test_compare_audits_accepts",)),
    ("audits: hinted not compared", COMPARE, '("ids", "kept", "hinted",', '("ids", "kept",', ("test_compare_audits_sees",)),
    ("audits: common not compared", COMPARE, '"hinted", "common", "eligible")\nLISTS', '"hinted", "eligible")\nLISTS', ("test_compare_audits_sees",)),
    ("audits: settings of the first start", COMPARE, "resumes[max(resumes)] if resumes else", "", ("test_audit_of_a_resumed",)),
]

CHOSEN = '    if cell != "C5" or len(set(texts)) < 2:\n'
ORACLE_RUN = [
    ("R6-01 Real-Text polygons read as x and y blocks", MANIFESTS, 'np.reshape(i["polygon"], (-1, 2)).tolist()', 'np.reshape(i["polygon"], (2, -1)).T.tolist()', ("test_realtext",)),
    ("C5 not permuted", ORACLE, "    step = max(map(len, ordered))\n", "    step = 0\n", (SHUFFLE, "test_oracle_cells_and")),
    ("C5 rotated by one", ORACLE, "    step = max(map(len, ordered))\n", "    step = 1\n", (SHUFFLE,)),
    ("C5 permutation without the seed", ORACLE, 'random.Random(f"{seed}:{image_id}")', 'random.Random(f"{image_id}")', ("test_shuffle_depends",)),
    ("C5 permutation without the image id", ORACLE, 'random.Random(f"{seed}:{image_id}")', 'random.Random(f"{seed}")', ("test_shuffle_depends", "test_oracle_cells_and")),
    ("C5 groups never shuffled", ORACLE, "    rng.shuffle(ordered)\n", "", ("test_shuffle_depends", "test_oracle_cells_and")),
    ("C5 within a group never shuffled", ORACLE, "        rng.shuffle(group)\n", "        pass\n", ("test_shuffle_depends",)),
    ("C4 permuted as C5", ORACLE, CHOSEN, '    if cell not in ("C4", "C5") or len(set(texts)) < 2:\n', ("test_oracle_cells_and",)),
    ("R1-08 C5 shuffles before the selection", ORACLE, "    used = [item for item, _ in select_instances(instances, config, GRID)]\n    texts", '    used = instances if cell == "C5" else [i for i, _ in select_instances(instances, config, GRID)]\n    texts', (SHUFFLE,)),
    ("C5 moves the polygons too", ORACLE, '    used = [{**item, "text": text} for item, text in zip(used, permuted)]\n', "    used = used[1:] + used[:1]\n", ("test_oracle_cells_and",)),
    ("C5 counts exchanged", ORACLE, "return used, True, len(texts) - fixed, fixed", "return used, True, fixed, len(texts) - fixed", ("test_oracle_cells_and",)),
    ("oracle runs the manifest strings", ORACLE, "restore(pipe, image, used or None)", 'restore(pipe, image, row["instances"] or None)', ("test_every_cell",)),
    ("oracle runs C5 with the manifest strings", ORACLE, "restore(pipe, image, used or None)", 'restore(pipe, image, (row["instances"] if cell == "C5" else used) or None)', ("test_every_cell",)),
    ("oracle runs without the text", ORACLE, "restore(pipe, image, used or None)", "restore(pipe, image, None)", ("test_every_cell",)),
    ("oracle inherits options of the weights", ORACLE, "{**text_config(CELLS[cell]), ", "{**CELLS[cell], ", ("test_cells_ignore",)),
    ("oracle switches cells without a new load", ORACLE, "    text = {**text_config(CELLS[cell])", '    text = {**text_config(CELLS[args.cells[0]])', ("test_every_cell",)),
    ("R3-06 unsafe manifest ids", ORACLE, "        if not safe_name(name):\n", "        if False:\n", ("test_manifest_ids",)),
    ("R2-02 used output folder accepted", ORACLE, "    if output.exists() and (", "    if False and (", ("test_one_run",)),
    ("R2-02 base model identified by its path", ORACLE, '"base_model_sha256": base_sha256(args.base_model)', '"base_model_sha256": args.base_model', ("test_one_run",)),
]

EQUIVALENT = [
    ("position rotated with the module of the first layer", "all layers build rotary_emb_hw from the same configuration; it has no weights"),
    ("global_seq: base prefix of sample 0 for a sample without text", "the base prefix is one cache expanded over the batch"),
    ("scale left out of joint_attention", "its default 1/sqrt(head_dim) is attention.scaling"),
    ("text filter left out of the OCR eligibility", "can_encode accepts a subset: 1 to 25 characters of ASCII 33..126"),
]


def catalogue():
    lists = (SELECTION, DROPOUT, CONDITIONING, GLOBAL, GENERATION, SUPERVISION, RUN, ORACLE_RUN, REPORTS, GATES)
    result = [entry for group in lists for entry in group]
    result += [*cell_mutations(), *option_mutations(), *term_mutations()]
    assert len({name for name, *_ in result}) == len(result)
    return result


def copy_tree(directory):
    for name in ("scalesr", "scripts", "configs", "tests"):
        ignored = shutil.ignore_patterns("__pycache__", "eval", "pixeltair_eval")
        shutil.copytree(ROOT / name, directory / name, ignore=ignored)
    shutil.copy(ROOT / "train.py", directory)
    for name in ("weights", ".git"):
        (directory / name).symlink_to(ROOT / name)


def run_tests(directory, tests, threads):
    environment = {**os.environ, "OMP_NUM_THREADS": str(threads), "PYTHONDONTWRITEBYTECODE": "1"}
    command = [sys.executable, str(directory / "tests/pixeltair/run_cpu.py"), "-x", *tests]
    result = subprocess.run(
        command, cwd=directory, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    return result.returncode, result.stdout


def judge(mutation, threads):
    """(verdict, detail): KILLED by which test, SURVIVED, or INVALID if no test could run."""
    name, path, old, new, tests = mutation
    with tempfile.TemporaryDirectory(prefix="mutation-") as directory:
        directory = Path(directory)
        copy_tree(directory)
        source = (directory / path).read_text()
        if source.count(old) != 1 or old == new:
            return "INVALID", f"{source.count(old)} places in {path}"
        (directory / path).write_text(source.replace(old, new))
        code, output = run_tests(directory, tests, threads)
    failed = re.findall(r"^FAILED (\S+)", output, re.M)
    if failed:
        errors = re.findall(r"^(\w*(?:Error|Exception)\b.*)", output, re.M)
        return "KILLED", f"{failed[0]} ({errors[-1][:70] if errors else '?'})"
    if code == 0 and re.search(r"^ok ", output, re.M):
        return "SURVIVED", ", ".join(tests)
    return "INVALID", output[-300:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("names", nargs="*", help="Only mutations whose name contains one of these")
    args = parser.parse_args()
    chosen = [m for m in catalogue() if not args.names or any(n in m[0] for n in args.names)]
    tests = sorted({test for *_, names in chosen for test in names})
    known = [
        f"{path.stem}.{name}"
        for path in Path(__file__).parent.glob("test_*.py")
        for name in re.findall(r"^def (test_\w+)", path.read_text(), re.M)
    ]
    idle = [test for test in tests if not any(test in name for name in known)]
    if idle:
        sys.exit(f"No test is called {idle}")
    with tempfile.TemporaryDirectory(prefix="mutation-") as directory:
        copy_tree(Path(directory))
        code, output = run_tests(Path(directory), tests, 8)
        ran = re.findall(r"^ok +(\S+)", output, re.M)
        if code:
            sys.exit(f"The unmodified code fails:\n{output[-3000:]}")
    print(f"unmodified code passes {len(ran)} tests; {len(chosen)} mutations", flush=True)
    bad = []
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        verdicts = pool.map(lambda mutation: judge(mutation, args.threads), chosen)
        for (name, path, *_), (verdict, detail) in zip(chosen, verdicts):
            print(f"{verdict:8} | {name} | {path} | {detail}", flush=True)
            if verdict != "KILLED":
                bad.append(name)
    for name, reason in EQUIVALENT:
        print(f"EQUIVALENT | {name} | {reason}")
    if bad:
        sys.exit(f"{len(bad)} not killed: {bad}")
    print(f"all {len(chosen)} mutations killed")


if __name__ == "__main__":
    main()
