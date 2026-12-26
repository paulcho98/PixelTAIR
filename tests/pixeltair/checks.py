"""Acceptance checks of the text conditioning on any loaded model (miniature or released)."""

import contextlib
import itertools
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from forward import fixed_pixels
from omegaconf import OmegaConf
from tiny import ITEMS, ROOT, polygon, quad

from scalesr.instances import polygon_cells, select_instances, text_config
from scalesr.losses.ocr import strict_float32
from scalesr.models import slr as slr_module
from scalesr.models.backbone import prompt_prefix_cache
from scalesr.models.training import training_mode
from scalesr.models.text import (
    TextConditioner,
    anchor_keys,
    current_device,
    encode_prompt,
    prompt_device,
)
from scalesr.third_party.sensenova_u1 import modeling_neo_chat as native
from scalesr.third_party.sensenova_u1 import modeling_qwen3 as qwen

COMMIT = "722e4d1"
GRID = (16, 16)
# The methods of Checks that define what the conditioning means; they hold in every mode.
SEMANTICS = (
    "all_visible",
    "explicit_attention",
    "base_prefix",
    "encodings",
    "independent_instances",
    "causal_reference",
    "binding",
    "regions",
    "position",
    "position_alone",
    "finite",
    "tokens",
    "batch_invariance",
    "global_reference",
    "oracle_cells",
)


def close(actual, expected, tolerance, name):
    """Largest relative error of any single vector (last dimension), so local errors count fully."""
    actual, expected = actual.float(), expected.float()
    assert actual.shape == expected.shape, f"{name}: {actual.shape} against {expected.shape}"
    error = ((actual - expected).norm(dim=-1) / expected.norm(dim=-1).clamp_min(1e-6)).max().item()
    assert error <= tolerance, f"{name}: relative error {error:.3g} of one vector"
    return error


def cell_errors(actual, expected):
    """RMS error of every 32x32 cell, relative to the RMS of its image: [(B,) 3, H, W]."""
    square = torch.nn.functional.avg_pool2d((actual - expected).square().float(), 32).mean(-3)
    return (square / expected.float().square().mean((-3, -2, -1))[..., None, None]).sqrt()


def check_control(name, errors, control, factor):
    """Median and 99th percentile of errors against factor times those of a control without text.

    Not the maximum, whose value in the control says little: see CELL_LIMIT.
    """
    report = {}
    for label, share in (("median", 0.5), ("p99", 0.99)):
        value, limit = (e.float().flatten().quantile(share).item() for e in (errors, control))
        report[label] = (value, limit)
        assert value <= factor * limit, f"{name}: {label} {value:.3g}, without text {limit:.3g}"
    return report


# Largest error of a cell when real images are restored in pairs instead of alone, in bfloat16. On the
# released weights: 0.060 for bind and without text, 0.092 for global_seq (0.168 in fours). An image
# with the wrong text differs by 0.27 to 0.63 in its worst cell where the text has a clear effect.
CELL_LIMIT = 0.2


def check_cells(name, plain, alone, plain_together, together, clear=0.1, limit=0.75, left=0.3):
    """In every single cell that the text alone changes by clear, it does so in a batch, and vice versa.

    The share is 1 if all of the effect is there and 0 if the cell is that of the same batch without
    text. On real pairs of the released weights 0.54 to 1.35 (679 shares); below 0.08 rounding wins.
    From 0.08 on, the smaller of the two effects is more than left of the larger (at least 0.59 there).
    """
    shares = []
    effects = alone - plain, together - plain_together
    sizes = cell_errors(alone, plain), cell_errors(together, plain_together)
    masks = sizes[0] >= clear, sizes[1] >= clear
    for shown, other, mask in zip(effects, effects[::-1], masks):
        products = [
            torch.nn.functional.avg_pool2d((part * shown).float(), 32).sum(-3)[mask]
            for part in (other, shown)
        ]
        shares.append(products[0] / products[1])
    shares = torch.cat(shares)
    low, high = shares.min().item(), shares.max().item()
    assert 1 - limit < low and high < 1 + limit, f"{name}: a cell loses its text: {low:.3g}, {high:.3g}"
    larger = torch.maximum(*sizes)
    ratio = (torch.minimum(*sizes) / larger)[larger >= 0.08].min().item()
    assert ratio > left, f"{name}: a cell has {ratio:.3g} of its effect on one side"
    return round(low, 3), round(high, 3), round(ratio, 3)


def check_effects(name, plain, alone, together, clear=0.15, cells=8):
    """Per image: the part of the effect of its text alone that is there in a batch, and vice versa.

    Measured in the cells where the text changes the image most, 1 if all of it is there, 0 if the
    image looks as without text. From each side on which the text changes some cell by at least
    clear, so that neither result can lose its text unnoticed; the share further from 1 counts.
    Below clear, bfloat16 rounding is as large as the effect (batch_exact covers those in float32).
    On released outputs, clear effects gave 0.95 to 1.16 even against a float32 encoding.
    """
    shares = {}
    visible = (cell_errors(alone, plain).amax((-2, -1)) >= clear).sum().item()
    assert visible >= 2, f"{name}: the text alone is visible in {visible} images only"
    for shown, other in ((alone, together), (together, alone)):
        for index, effect in enumerate(cell_errors(shown, plain)):
            if effect.max() < clear:
                continue
            strongest = effect >= effect.flatten().topk(cells).values[-1]
            mask = strongest.repeat_interleave(32, 0).repeat_interleave(32, 1)
            wanted = (shown[index] - plain[index]) * mask
            share = ((other[index] - plain[index]) * wanted).sum() / wanted.square().sum()
            share = round(share.item(), 3)
            shares[index] = max(share, shares.get(index, 1.0), key=lambda value: abs(value - 1))
    wrong = {index: share for index, share in shares.items() if not 0.7 < share < 1.3}
    assert not wrong, f"{name}: images that lose or change their text in a batch: {wrong}"
    return shares


def close_images(actual, expected, tolerance, name):
    """Largest of cell_errors."""
    error = cell_errors(actual, expected).max().item()
    assert error <= tolerance, f"{name}: relative error {error:.3g} of one cell"
    return error


def check_differs(name, outputs, plain, texts):
    """Every sample with text differs from the same sample of the same batch without any text.

    Exact, so that it also holds for texts whose effect is smaller than the rounding of a batch.
    """
    for index, text in enumerate(texts):
        if text:
            assert not torch.equal(outputs[index], plain[index]), f"{name}: no text in sample {index}"


def rms(tensor):
    return tensor.float().square().mean().sqrt().item()


def round_frequencies(base):
    """load_model has always rounded the rotary frequencies to bfloat16; training does not."""
    for layer in base.language_model.model.layers:
        layer.self_attn.rotary_emb.to(torch.bfloat16)
        layer.self_attn.rotary_emb_hw.to(torch.bfloat16)


def snapshot(conditioner):
    """What check_options compares, copied: nothing here may keep a model alive."""
    if conditioner is None:
        return None
    return dict(conditioner.config), conditioner.attach, list(conditioner.base_ids)


def check_options(model, config, trained):
    """The reloaded model has every conditioning option, and the attach point, of the training."""
    loaded = snapshot(model.conditioner)
    if config.text.mode == "none":
        assert loaded is None and trained is None
        return
    wanted = text_config(OmegaConf.to_container(config.text, resolve=True))
    for options, *_ in (loaded, trained):
        changed = {
            name: (value, options[name])
            for name, value in wanted.items()
            if name != "prompt_device" and options[name] != value
        }
        assert not changed, f"conditioning options differ: {changed}"
    assert loaded[1:] == trained[1:], "attach point or prompt differ"


def in_float32(model, ids, pixels, instances):
    """Outputs of a loaded model without and with text in float32. Converts the model for good."""
    model.float()
    getattr(model, "get_base_model", lambda: model)().prompt_cache = None  # encoded in bfloat16
    ids = ids.to(pixels.device).expand(len(pixels), -1)
    with torch.no_grad(), strict_float32():  # the trainer allows TF32
        return {
            name: model(pixel_values=pixels, input_ids=ids, observation=pixels, instances=items).cpu()
            for name, items in (("plain", None), ("text", instances))
        }


def share_left(genuine, inference):
    """The part of the change caused by the text in genuine that is also in inference."""
    expected = genuine["text"] - genuine["plain"]
    actual = inference["text"] - inference["plain"]
    return ((actual * expected).mean() / expected.square().mean()).item()


def compare_reload(genuine, inference, rounded, untrained, exact=None, factor=3):
    """Acceptance 14: the reloaded model against the training forward of the same weights.

    Each argument maps "plain" (no text) and, for text cells, "text" to an output for one input.
    genuine is the real training forward. rounded is the same with the rotary frequencies rounded to
    bfloat16, as load_model has always done, and untrained is genuine without the LoRA. No absolute
    tolerance: errors are compared with errors and effects measured on the same input.
    exact, for text cells: the training forward and the reloaded model again, by in_float32. In
    bfloat16 the share of the text effect that is left depends on the rounding: on real weights 0.68
    to 1.23 for a correct model, and 0.58 to 1.14 for the training forward against itself. In float32
    it is 0.99 to 1.00, so the narrow limit is there; the wide one finds text that is lost in bfloat16.
    """
    gap = {name: rms(inference[name] - genuine[name]) for name in genuine}
    close_gap = {name: rms(inference[name] - rounded[name]) for name in genuine}
    trained = rms(genuine["plain"] - untrained["plain"])
    print(f"inference against training forward: {gap}")
    print(f"inference against training forward with rounded frequencies: {close_gap}")
    print(f"effect of the LoRA: {trained:.3g}")
    assert gap["plain"] < 0.5 * trained, "the reloaded weights do not give the trained output"
    if "text" not in genuine:
        return
    for name, values in (("training forward", gap), ("rounded frequencies", close_gap)):
        assert values["text"] <= factor * values["plain"], f"text adds to the discrepancy: {name}"
    # Rounding noise is as large as the effect in single pixels but not aligned with it: measure how
    # much of the effect is there (1), rather than the distance.
    share, precise = share_left(genuine, inference), share_left(*exact)
    print(f"effect of the text: {rms(genuine['text'] - genuine['plain']):.3g}, share left after reloading")
    print(f"    {share:.3g} in bfloat16, {precise:.4f} in float32")
    assert 0.4 < share < 1.6, f"conditioning is lost in bfloat16 after reloading: {share:.3g}"
    assert 0.95 < precise < 1.05, f"conditioning is lost or altered after reloading: {precise:.4f}"


def reference_forward(base, weights, device, output, commit=None, options=()):
    """Run forward.py on the working tree, or on an export of commit."""
    with tempfile.TemporaryDirectory() as directory:
        tree = ROOT
        if commit is not None:
            archive = subprocess.run(
                ["git", "-C", str(ROOT), "archive", commit, "scalesr"], check=True, stdout=subprocess.PIPE
            )
            subprocess.run(["tar", "-x", "-C", directory], input=archive.stdout, check=True)
            tree = directory
        environment = {**os.environ, "PYTHONPATH": str(tree), "PYTHONDONTWRITEBYTECODE": "1"}
        script = Path(__file__).with_name("forward.py")
        command = [sys.executable, str(script), "--base-model", str(base), "--weights", str(weights)]
        command += ["--device", str(device), "--output", str(output), *options]
        subprocess.run(command, check=True, env=environment, cwd=directory)
    return torch.load(output)


def check_unmodified(base, weights, device, directory, options=()):
    """1. mode none is bitwise equal to the unmodified code."""
    old = reference_forward(base, weights, device, Path(directory) / "old.pt", COMMIT, options)
    new = reference_forward(base, weights, device, Path(directory) / "new.pt", None, options)
    assert old.keys() == new.keys()
    for size in old:
        assert torch.equal(old[size], new[size]), f"output at {size} differs from {COMMIT}"
    return old


def reach(base, args, options, selected, length):
    """Which image tokens the values of the text keys influence, layer by layer.

    Runs base.slr with each single layer in place of the stack on the inputs of a real forward
    (args, options), in the current gradient and module mode, and differentiates the output tokens.
    selected holds the (instance, cells) pairs per image. The region of an instance follows from
    text.visibility and those cells, not from the mask in options. Returns per layer
        leak: the largest gradient that tokens outside its region send to an instance, or that any
            token sends to padding. All operations but the attention act on single tokens: exactly 0.
        used: the smallest gradient norm that an instance receives from its own region.
    """
    slr, stack, conditioner = base.slr, base.language_model.model, base.conditioner
    model, hidden, indexes, cache, grid = args
    layers, visibility, results = stack.layers, conditioner.config["visibility"], []
    parts = []
    for sample, items in enumerate(selected):
        column = length
        everywhere = torch.ones(grid[0] * grid[1], dtype=torch.bool)
        maps = [torch.from_numpy(cells).flatten() for _, cells in items]
        for (item, _), cells in zip(items, maps):
            region = {"all": everywhere, "focus": sum(maps) > 0, "bind": cells}[visibility]
            size = len(conditioner.instance_tokens(item))
            parts.append((sample, slice(column, column + size), region.to(hidden.device)))
            column += size
        parts.append((sample, slice(column, cache[0][0].shape[2]), ~everywhere.to(hidden.device)))
    try:
        for number in range(len(layers)):
            stack.layers = layers[number : number + 1]
            with torch.enable_grad():
                values = cache[number][1].detach().clone().requires_grad_()
                single = list(cache)
                single[number] = (cache[number][0], values)
                output = slr.forward(model, hidden.detach(), indexes, single, grid, **options).float()
            leak, used = 0.0, []
            for sample, columns, region in parts:
                for tokens, inside in ((output[sample, region], True), (output[sample, ~region], False)):
                    if not tokens.numel() or columns.start == columns.stop:
                        continue
                    gradient = torch.autograd.grad(
                        tokens.sum(), values, retain_graph=True, allow_unused=True
                    )[0]
                    gradient = 0 if gradient is None else gradient[sample, :, columns].float()
                    gradient = torch.as_tensor(gradient)
                    if inside:
                        used.append(gradient.norm().item())
                    else:
                        leak = max(leak, gradient.abs().max().item())
            results.append({"leak": leak, "used": min(used)})
    finally:
        stack.layers = layers
    return results


def written_out(attention, hidden, indexes, prefix, visible, temporal):
    """The generation-side attention of the specification for grids up to 16, without shortcuts."""
    batch, count = hidden.shape[:2]
    size, half, quarter = attention.head_dim, attention.head_dim // 2, attention.head_dim // 4
    times = indexes[:1].expand(batch, -1) if temporal is None else temporal

    def turned(part, rotation, positions):
        cos, sin = rotation(hidden, positions)
        return part * cos[:, None] + qwen.rotate_half(part) * sin[:, None]

    def heads(projection, time_norm, space_norm):
        value = projection(hidden).view(batch, count, -1, size)
        time = time_norm(value[..., :half]).transpose(1, 2)
        space = space_norm(value[..., half:]).transpose(1, 2)
        parts = (
            turned(time, attention.rotary_emb, times),
            turned(space[..., :quarter], attention.rotary_emb_hw, indexes[1:2]),
            turned(space[..., quarter:], attention.rotary_emb_hw, indexes[2:3]),
        )
        return torch.cat(parts, -1).float()

    gen = attention
    query = heads(gen.q_proj_mot_gen, gen.q_norm_mot_gen, gen.q_norm_hw_mot_gen)
    key = heads(gen.k_proj_mot_gen, gen.k_norm_mot_gen, gen.k_norm_hw_mot_gen)
    value = gen.v_proj_mot_gen(hidden).view(batch, count, -1, size).transpose(1, 2).float()
    key, value = (torch.cat((old.float(), new), 2) for old, new in zip(prefix, (key, value)))
    shown = torch.cat((visible, visible.new_ones(batch, count, count)), -1)
    outputs, shared = [], query.shape[1] // key.shape[1]
    with torch.autocast(hidden.device.type, enabled=False):
        for head in range(query.shape[1]):
            scores = query[:, head] @ key[:, head // shared].transpose(1, 2) / size**0.5
            weights = scores.masked_fill(~shown, -torch.inf).softmax(-1)
            outputs.append(weights @ value[:, head // shared])
    output = torch.stack(outputs, 2).reshape(batch, count, -1).to(hidden.dtype)
    return attention.o_proj_mot_gen(output)


# Gradient mode and module mode. Training runs in the last one, inference in the first.
MODES = {
    "inference": (False, False),
    "gradients": (True, False),
    "training modules": (False, True),
    "training": (True, True),
}


class Checks:
    """The semantics of the conditioning, in the mode that use() selects (inference at first).

    dtype float32 removes the rounding noise, which in bfloat16 is larger than any useful tolerance:
    several percent of a key or value vector even between two encodings of the released prompt.
    tolerance is for single vectors, encoding_tolerance for those of a whole encoding, and
    cell_tolerance for 32x32 cells of the output."""

    def __init__(
        self,
        model,
        input_ids,
        tolerance,
        dtype=torch.bfloat16,
        cell_tolerance=None,
        encoding_tolerance=None,
    ):
        self.model, self.ids, self.tolerance = model, input_ids, tolerance
        self.encoding_tolerance = encoding_tolerance or tolerance
        self.cell_tolerance = cell_tolerance or tolerance  # synthetic batches, and batch_exact
        self.dtype = dtype
        if dtype != torch.bfloat16:
            model.to(dtype)
            with torch.no_grad():
                cache = encode_prompt(model, input_ids.to(prompt_device(model)))
            model.prompt_cache = [(k.to(input_ids.device), v.to(input_ids.device)) for k, v in cache]
        self.device = input_ids.device
        self.tokenizer, self.prompt = model.conditioner.tokenizer, model.conditioner.prompt
        self.cache = [(k.clone(), v.clone()) for k, v in model.prompt_cache]
        self.gradients = False

    @contextlib.contextmanager
    def use(self, mode):
        """Everything inside runs in this mode; with gradients there is a real graph."""
        self.gradients, training = MODES[mode]
        parameter = self.model.language_model.model.layers[0].self_attn.q_proj_mot_gen.weight
        try:
            if training:
                training_mode(self.model, self.model)
            self.model.slr.gradient_checkpointing = training
            parameter.requires_grad_(self.gradients)
            yield self
        finally:
            self.gradients = False
            self.model.eval()
            self.model.slr.gradient_checkpointing = False
            parameter.requires_grad_(False)

    def mode(self):
        return torch.enable_grad() if self.gradients else torch.inference_mode()

    def configure(self, **text):
        config = text_config({"mode": "branch", **text})
        self.model.conditioner = TextConditioner(config, self.tokenizer, self.model, self.prompt)
        return self.model.conditioner

    def context(self):
        enabled = self.dtype == torch.bfloat16
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=enabled)

    def expected_text(self, instances, batch, grid):
        """The mask and the temporal index that instances stand for, written out; None without text."""
        length, conditioner = self.ids.shape[1], self.model.conditioner
        count = grid[0] * grid[1]
        described = [conditioner.describe(items, grid) for items in instances or []]
        if not any(tokens for _, tokens in described):
            return None, None
        config, columns, lengths = conditioner.config, [], []
        for used, tokens in described:
            sizes = [len(ids) for ids in tokens]
            if config["mode"] == "global_seq":
                lengths.append(sum(sizes) or length)
                columns.append(torch.ones(count, lengths[-1], dtype=torch.bool))
                continue
            cells = [polygon_cells(item["polygon"], grid, config["dilate"]).ravel() for item in used]
            regions = {"all": [cell | True for cell in cells], "bind": cells}
            regions["focus"] = [np.any(cells, axis=0)] * len(cells)
            shown = [np.ones((count, length), dtype=bool)]
            for region, size in zip(regions[config["visibility"]], sizes):
                shown.append(np.repeat(region[:, None], size, axis=1))
            columns.append(torch.from_numpy(np.concatenate(shown, axis=1)))
        total = max(part.shape[1] for part in columns)
        pad = torch.nn.functional.pad
        visible = torch.stack([pad(part, (0, total - part.shape[1])) for part in columns])
        temporal = torch.tensor(lengths)[:, None].expand(batch, count) if lengths else None
        return visible.to(self.device), temporal if temporal is None else temporal.to(self.device)

    @contextlib.contextmanager
    def watched(self, instances, batch, grid):
        """In the forward inside: the text of every sample reaches the attention of every layer.

        The mask and the temporal index are those that the instances stand for, and the keys and
        values those that the generator was given, copied before it runs. Exact and in the mode of
        the run, for any batch and however weak the effect on the image.
        """
        given, calls, runs = [], [], []
        attend, window = slr_module.joint_attention, slr_module.window_attention
        visible, temporal = self.expected_text(instances, batch, grid)

        def same(actual, expected):
            if actual is None or expected is None:
                return actual is expected
            return actual.dtype == expected.dtype and torch.equal(actual, expected)

        def before(module, args, options):
            runs.append(len(args[3]))
            assert (options.get("visible") is None) == (visible is None), "text is lost or appears"
            if visible is not None:
                given.extend([tensor.detach().clone() for tensor in pair] for pair in args[3])

        def layer(attention, hidden, indexes, *args, **options):
            assert same(options.get("temporal"), temporal), "another temporal index"
            if temporal is None:  # then the images are at indexes[0], after the released prompt
                assert (indexes[0] == self.ids.shape[1]).all(), "the image is at another time"
            return window(attention, hidden, indexes, *args, **options)

        def attention(query, key, value, shown, **options):
            number = len(calls)
            calls.append(number)
            assert same(shown, visible), f"layer {number} sees other tokens than its own text"
            for name, old, new in zip(("keys", "values"), given[number], (key, value)):
                assert torch.equal(new[:, :, : old.shape[2]], old), f"layer {number}: other {name}"
            return attend(query, key, value, shown, **options)

        handle = self.model.slr.register_forward_pre_hook(before, with_kwargs=True)
        slr_module.joint_attention, slr_module.window_attention = attention, layer
        try:
            yield
        finally:
            slr_module.joint_attention, slr_module.window_attention = attend, window
            handle.remove()
        depth = len(self.model.language_model.model.layers)
        assert runs == [depth], f"the generator ran with {runs} cached layers, expected once with {depth}"
        assert len(calls) == len(given), f"{len(calls)} of {len(given)} layers attend to the text"

    def run(self, instances=None, batch=1, size=512, pixels=None, watch=True):
        pixels = fixed_pixels(size, size, batch).to(self.device) if pixels is None else pixels
        grid = pixels.shape[-2] // 32, pixels.shape[-1] // 32
        watch = watch and max(pixels.shape[-2:]) <= 512  # above, attention is split into windows
        watched = self.watched(instances, len(pixels), grid) if watch else contextlib.nullcontext()
        with watched, self.mode(), self.context():
            return self.model(
                pixel_values=pixels.to(self.dtype),
                input_ids=self.ids.expand(pixels.shape[0], -1),
                observation=pixels,
                instances=instances,
            ).float().detach()

    def encode(self, instances, **text):
        conditioner = self.configure(**text)
        with self.mode(), self.context():
            cache = prompt_prefix_cache(self.model, self.ids.expand(len(instances), -1))
            encoded = conditioner(self.model, instances, cache, self.ids.shape[1], GRID)
        assert encoded is not None, "no text is encoded"
        return encoded

    def zero_instances(self, reference):
        """2. Without instances the output is that of the unmodified code."""
        self.configure()
        assert torch.equal(self.run(None).cpu(), reference)
        assert torch.equal(self.run([[]]).cpu(), reference)
        assert torch.equal(self.run([[{**ITEMS[0], "text": "é" * 3}]]).cpu(), reference)

    def layer_inputs(self, batch=1):
        generator = torch.Generator().manual_seed(2)
        width = self.model.language_model.model.norm_mot_gen.weight.shape[0]
        hidden = torch.randn((batch, 256, width), generator=generator).to(self.device, self.dtype)
        positions = torch.arange(256, device=self.device)
        text = torch.full_like(positions, self.ids.shape[1])
        indexes = torch.stack([text, positions // 16, positions % 16])
        hidden.requires_grad_(self.gradients)
        return self.model.language_model.model.layers[0].self_attn, hidden, indexes

    def all_visible(self):
        """3. An all-visible mask equals the unmasked joint attention over the same keys."""
        layers, visible, _ = self.encode([ITEMS])
        attention, hidden, indexes = self.layer_inputs()
        with self.mode(), self.context():
            plain = slr_module.window_attention(attention, hidden, indexes, layers[0], GRID)
            masked = slr_module.window_attention(attention, hidden, indexes, layers[0], GRID, visible=visible)
        assert visible.all()
        return close(masked, plain, self.tolerance, "all-visible mask")

    def explicit_attention(self):
        """2-7, 10. Each layer computes the softmax written out here, for every kind of text input."""
        worst = 0
        batches = ([ITEMS], [ITEMS, ITEMS[:1]], [ITEMS, [], ITEMS[:1]])
        kinds = (
            {},
            {"visibility": "focus"},
            {"visibility": "bind"},
            {"visibility": "bind", "position": True},
            {"mode": "global_seq", "slot": "user"},
        )
        for text, batch in itertools.product(kinds, batches):
            layers, visible, temporal = self.encode(batch, **text)
            _, hidden, indexes = self.layer_inputs(len(batch))
            options = {"visible": visible, "temporal": temporal}
            for layer, prefix in zip(self.model.language_model.model.layers, layers):
                attention = layer.self_attn
                with self.mode(), self.context():
                    actual = slr_module.window_attention(
                        attention, hidden, indexes, prefix, GRID, **options
                    ).detach()
                with torch.no_grad(), self.context():
                    expected = written_out(attention, hidden, indexes, prefix, **options)
                worst = max(worst, close(actual, expected, self.tolerance, f"attention {text}"))
        return worst

    def base_prefix(self):
        """4. The base prefix is the same with and without instances."""
        layers, _, _ = self.encode([ITEMS], visibility="bind", position=True)
        self.run([ITEMS])
        length = self.ids.shape[1]
        for (key, value), (k, v), (k0, v0) in zip(layers, self.model.prompt_cache, self.cache):
            assert torch.equal(k, k0) and torch.equal(v, v0)
            assert torch.equal(key[:, :, :length], k0) and torch.equal(value[:, :, :length], v0)

    def split(self, layers, items, sample=0):
        start, parts = self.ids.shape[1], []
        for item in items:
            stop = start + len(self.model.conditioner.instance_tokens(item))
            parts.append([(k[sample, :, start:stop], v[sample, :, start:stop]) for k, v in layers])
            start = stop
        return parts

    def encodings(self, batches=None):
        """4, 5, 9, 10. The text of every sample is encoded as the plain sequence it stands for.

        For one sample, a batch, and a batch with a sample without text. encoding_tolerance is coarse
        in bfloat16, where two encodings of one text differ (measured 0.1): it tells a text from a
        lost one (1) and from one encoded at the attach point of the other slot (1.1). With batches,
        for those and the current configuration only.
        """
        kinds, worst = [None], 0
        if batches is None:
            batches = [ITEMS], [ITEMS, ITEMS[:1]], [ITEMS, [], ITEMS[:1]]
            kinds = [{"visibility": v, "slot": s} for v in ("all", "bind") for s in ("think", "user")]
            kinds.append({"mode": "global_seq", "slot": "user"})
        for text in kinds:
            conditioner = self.model.conditioner if text is None else self.configure(**text)
            branch, references = conditioner.config["mode"] == "branch", {}
            start, prompt = self.ids.shape[1], conditioner.base_ids[: conditioner.attach]
            for batch in batches:
                described = [conditioner.describe(items, GRID)[1] for items in batch]
                if not any(described):
                    continue
                with self.mode(), self.context():
                    cache = prompt_prefix_cache(self.model, self.ids.expand(len(batch), -1))
                    encoded = conditioner(self.model, batch, cache, start, GRID)
                assert encoded is not None, "no text is encoded"
                layers = encoded[0]
                for sample, parts in enumerate(described):
                    if branch or not parts:  # the released prompt, exactly
                        for pair, released in zip(layers, self.cache):
                            for actual, value in zip(pair, released):
                                assert torch.equal(actual[sample, :, :start], value[0]), "prompt"
                    column = start if branch else 0
                    for own in map(tuple, parts):
                        if own not in references:
                            whole = [*prompt, *own] if branch else list(own)
                            ids = torch.tensor([whole], device=prompt_device(self.model))
                            with self.mode(), self.context():
                                references[own] = encode_prompt(self.model, ids)
                        for pair, expected in zip(layers, references[own]):
                            for actual, value in zip(pair, expected):
                                actual = actual[sample, :, column : column + len(own)]
                                value = value[0, :, -len(own) :].to(actual.device)
                                name = f"encoding of sample {sample} of {len(batch)}"
                                error = close(actual, value, self.encoding_tolerance, name)
                                worst = max(worst, error)
                        column += len(own)
        return worst

    def independent_instances(self):
        """5. An instance is encoded the same alone, with others, in any order and in a batch."""
        together = self.split(self.encode([ITEMS])[0], ITEMS)
        backwards = self.split(self.encode([ITEMS[::-1]])[0], ITEMS[::-1])[::-1]
        batched = self.split(self.encode([[ITEMS[1]], ITEMS])[0], ITEMS, sample=1)
        worst = 0
        for number, item in enumerate(ITEMS):
            alone = self.split(self.encode([[item]])[0], [item])[0]
            for other in (together, backwards, batched):
                for pair, expected in zip(other[number], alone):
                    for actual, value in zip(pair, expected):
                        worst = max(worst, close(actual, value, self.tolerance, f"instance {number}"))
        return worst

    def causal_reference(self):
        """5, 9. Keys and values equal those of the plain causal sequence P[:n] + instance."""
        worst = 0
        for slot, text in (("think", "<think>\n\n"), ("user", None)):
            parts = self.split(self.encode([ITEMS], slot=slot)[0], ITEMS)
            query = self.model._build_t2i_query(self.prompt, native.SYSTEM_MESSAGE_FOR_GEN, text)
            if text is None:
                query = query[: query.index(self.prompt) + len(self.prompt)]
            attach = self.tokenizer(query)["input_ids"]
            assert len(attach) == {"think": 371, "user": 364}[slot]
            for item, part in zip(ITEMS, parts):
                own = self.tokenizer(f' "{item["text"]}"')["input_ids"]
                sequence = torch.tensor([attach + own], device=prompt_device(self.model))
                with self.mode(), self.context():
                    reference = encode_prompt(self.model, sequence)
                for pair, expected in zip(part, reference):
                    for actual, value in zip(pair, expected):
                        value = value[0, :, len(attach) :].to(actual.device)
                        name = f"{slot} {item['text']}"
                        worst = max(worst, close(actual, value, self.tolerance, name))
        return worst

    def global_reference(self):
        """10. global_seq equals the plain path given the whole query as its prompt."""
        batch = [ITEMS[:1], ITEMS]
        pixels = fixed_pixels(512, 512, 2).to(self.device)
        prompts = (
            ' The image features the texts "HELLO".',
            ' The image features the texts "HELLO", "Cafe {x}", "a much longer string".',
        )
        queries = [
            self.tokenizer(
                self.model._build_t2i_query(
                    self.prompt + addition,
                    native.SYSTEM_MESSAGE_FOR_GEN,
                    "<think>\n\n</think>\n\n<img>",
                ),
                return_tensors="pt",
            )["input_ids"].to(self.device)
            for addition in prompts
        ]
        _, visible, temporal = self.encode(batch, mode="global_seq", slot="user")
        assert temporal is not None
        for index, query in enumerate(queries):
            assert (temporal[index] == query.shape[1]).all()
            assert (visible[index].sum(-1) == query.shape[1]).all()
        output, plain = self.run(batch, pixels=pixels), self.run(None, pixels=pixels)
        cache, worst = self.model.prompt_cache, 0
        for index, query in enumerate(queries):
            try:
                with torch.inference_mode(False), torch.no_grad(), self.context():
                    encoded = encode_prompt(self.model, query.to(prompt_device(self.model)))
                self.model.prompt_cache = [(k.to(self.device), v.to(self.device)) for k, v in encoded]
                sample = pixels[index : index + 1]
                with self.mode(), self.context():
                    expected = self.model(
                        pixel_values=sample.to(self.dtype), input_ids=query, observation=sample
                    ).float().detach()
            finally:
                self.model.prompt_cache = cache
            share = rms(output[index] - expected[0]) / rms(expected[0] - plain[index])
            assert share < 0.5, f"global_seq differs from the plain path: {share:.3g} of its effect"
            worst = max(worst, share)
        return worst

    def oracle_cells(self):
        """The cells of scripts/oracle_text.py all give different outputs, for every kind of batch."""
        from scripts.oracle_text import CELLS, cell_instances

        for batch in ([ITEMS], [ITEMS, ITEMS[:2]], [ITEMS, [], ITEMS[:2]]):
            outputs = {}
            for cell, config in CELLS.items():
                texts = None
                if config["mode"] != "none":
                    self.configure(**config)
                    texts = [cell_instances(cell, items, 0, "fixed")[0] for items in batch]
                pixels = fixed_pixels(512, 512, len(batch)).to(self.device)
                outputs[cell] = self.run(texts, pixels=pixels)
                assert torch.isfinite(outputs[cell]).all(), f"{cell} is not finite"
            for first, second in itertools.combinations(outputs, 2):
                name = f"{first} and {second} are the same, {len(batch)} samples"
                check_differs(name, outputs[first], outputs[second], batch)

    def binding(self):
        """6. By perturbation, in the current mode: the visibilities differ in their regions only.

        Changing the keys and values of one instance, or of the padding, may only change the
        first-layer attention output of the tokens in its region, and has to change all of those.
        """
        batch = [ITEMS, ITEMS[:1]]
        length = self.ids.shape[1]
        maps = [polygon_cells(item["polygon"], GRID).ravel() for item in ITEMS]
        nowhere, everywhere = np.zeros(256, dtype=bool), np.ones(256, dtype=bool)
        for visibility in ("all", "focus", "bind"):
            layers, visible, _ = self.encode(batch, visibility=visibility)
            attention, hidden, indexes = self.layer_inputs(2)
            sizes = [len(self.model.conditioner.instance_tokens(item)) for item in ITEMS]
            assert visible[..., :length].all()

            def attend(prefix):
                with self.mode(), self.context():
                    return slr_module.window_attention(
                        attention, hidden, indexes, prefix, GRID, visible=visible
                    ).detach()

            before, cases = attend(layers[0]), []
            for sample, items in enumerate(batch):
                column = length
                union = np.any(maps[: len(items)], axis=0)
                for number in range(len(items)):
                    region = {"all": everywhere, "focus": union, "bind": maps[number]}[visibility]
                    cases.append((sample, column, column + sizes[number], region))
                    column += sizes[number]
                cases.append((sample, column, length + sum(sizes), nowhere))
            for sample, start, stop, region in cases:
                region = torch.from_numpy(region).to(self.device)
                shown = visible[sample, :, start:stop]
                assert torch.equal(shown, region[:, None].expand_as(shown)), f"{visibility} mask"
                changed = [tensor.clone() for tensor in layers[0]]
                for tensor in changed:
                    tensor[sample, :, start:stop] = 3 - 2 * tensor[sample, :, start:stop]
                moved = (attend(changed) != before).any(-1)
                expected = torch.zeros_like(moved)
                expected[sample] = region if stop > start else False
                assert torch.equal(moved, expected), f"{visibility}: wrong region at {start}"

    def regions(self):
        """6. By differentiation, in every layer: all, focus and bind reach their regions only."""
        batch = [ITEMS, ITEMS[:1], []]
        length, calls = self.ids.shape[1], []

        def before(module, args, options):
            calls.append((args, options))

        for visibility in ("all", "focus", "bind"):
            conditioner = self.configure(visibility=visibility)
            handle = self.model.slr.register_forward_pre_hook(before, with_kwargs=True)
            try:
                self.run(batch, pixels=fixed_pixels(512, 512, 3).to(self.device))
            finally:
                handle.remove()
            args, options = calls.pop()
            # Tensors made in inference mode cannot enter a graph.
            args = [[(k.clone(), v.clone()) for k, v in a] if a is args[3] else a for a in args]
            args[1], args[2] = args[1].clone(), args[2].clone()
            options = {k: None if v is None else v.clone() for k, v in options.items()}
            selected = [select_instances(items, conditioner.config, GRID) for items in batch]
            with torch.inference_mode(False), self.context():
                layers = reach(self.model, args, options, selected, length)
            assert len(layers) == len(args[3])
            for number, layer in enumerate(layers):
                assert layer["leak"] == 0 and layer["used"] > 0, f"{visibility}, layer {number}: {layer}"

    def moved_batch(self):
        """Instances with their expected anchors, and their keys and values without and with position.

        The batch has samples that differ in everything: HELLO starts in cell (1, 1), the others in
        rows and columns that differ, so that swapped axes, instances or samples cannot pass.
        """
        corners = {"HELLO": (1, 1), "a much longer string": (9, 6), "Cafe {x}": (3, 9)}
        # Rising text (G2A-R6-03): y starts at 40 and x at 70, so the anchor is row 1 and column 2,
        # a cell that the text does not touch: its topmost row is occupied further right only.
        rising = {"text": "RISING", "polygon": quad((70, 200), (300, 40), (310, 60), (80, 220))}
        cells = np.argwhere(polygon_cells(rising["polygon"], GRID)).tolist()
        assert min(row for row, _ in cells) == 1 and min(column for _, column in cells) == 2
        assert [1, 2] not in cells and cells[0][0] == 1 and cells[0][1] > 2
        corners["RISING"] = (1, 2)
        batch = [[*ITEMS[1:], rising], [], ITEMS[:1], ITEMS[::-1]]
        plain, moved = self.encode(batch)[0], self.encode(batch, position=True)[0]
        cases = []
        for sample, items in enumerate(batch):
            parts = zip(items, self.split(plain, items, sample), self.split(moved, items, sample))
            cases.extend((item, corners[item["text"]], old, new) for item, old, new in parts)
        assert len(cases) == 7
        return cases

    def position_alone(self):
        """7. In a batch, every instance has the keys and values of its standalone encoding."""
        worst = 0
        for item, _, _, after in self.moved_batch():
            alone = self.split(self.encode([[item]], position=True)[0], [item])[0]
            for pair, expected in zip(after, alone):
                for actual, value in zip(pair, expected):
                    error = close(actual, value, self.tolerance, f"{item['text']} alone")
                    worst = max(worst, error)
        return worst

    def position(self):
        """7. Anchor (0, 0) is a no-op; anchoring equals computing the key at that index."""
        attention = self.model.language_model.model.layers[0].self_attn
        size = attention.head_dim
        generator = torch.Generator().manual_seed(3)
        shape = (2, attention.config.num_key_value_heads, 5, size)
        raw = torch.randn(shape, generator=generator).to(self.device, self.dtype)
        rotation = attention.rotary_emb_hw

        def native_key(anchor):
            parts = [raw[..., : size // 2]]
            for part, index in zip(raw[..., size // 2 :].chunk(2, -1), anchor):
                positions = torch.full((1, 5), index, device=self.device)
                parts.append(qwen.apply_rotary_pos_emb(part, part, *rotation(raw, positions))[1])
            return torch.cat(parts, -1)

        cached = native_key((0, 0))
        for anchor in ((0, 0), (3, 0), (0, 11), (7, 14)):
            anchors = torch.tensor([anchor] * 2, device=self.device)
            assert torch.equal(anchor_keys(rotation, cached, anchors), native_key(anchor))
        corner = [{"text": "HELLO", "polygon": polygon(2, 2, 100, 20)}]
        plain, moved = self.encode([corner])[0], self.encode([corner], position=True)[0]
        assert all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(plain, moved))
        plain, moved = self.encode([ITEMS])[0], self.encode([ITEMS], position=True)[0]
        for (key, value), (moved_key, moved_value) in zip(plain, moved):
            assert torch.equal(value, moved_value)
            assert torch.equal(key[..., : size // 2], moved_key[..., : size // 2])
            assert not torch.equal(key[..., size // 2 :], moved_key[..., size // 2 :])
        # What reaches attention, exactly, whatever the precision: in a batch, and for one instance.
        cases = self.moved_batch()
        alone = next(item for item, *_ in cases if item["text"] == "RISING")
        plain, moved = self.encode([[alone]])[0], self.encode([[alone]], position=True)[0]
        cases.append((alone, (1, 2), self.split(plain, [alone])[0], self.split(moved, [alone])[0]))
        for item, corner, before, after in cases:
            for layer, (key, value), (moved_key, moved_value) in zip(
                self.model.language_model.model.layers, before, after
            ):
                assert torch.equal(moved_value, value), f"{item['text']} values"
                temporal = slice(0, size // 2)
                assert torch.equal(moved_key[..., temporal], key[..., temporal]), item["text"]
                for part, index in enumerate(corner):
                    band = slice(size // 2 + part * size // 4, size // 2 + (part + 1) * size // 4)
                    positions = torch.full((1, key.shape[1]), index, device=self.device)
                    angles = layer.self_attn.rotary_emb_hw(key, positions)
                    expected = qwen.apply_rotary_pos_emb(
                        key[None, ..., band], key[None, ..., band], *angles
                    )[1][0]
                    assert torch.equal(moved_key[..., band], expected), f"{item['text']} anchor"

    def finite(self):
        """8. No query is fully masked and every mode gives finite outputs that depend on the text."""
        plain = self.run(None)
        for text in (
            {},
            {"visibility": "focus"},
            {"visibility": "bind"},
            {"visibility": "bind", "position": True, "dilate": 1},
            {"visibility": "bind", "slot": "user"},
            {"mode": "global_seq", "slot": "user"},
            {"mode": "global_seq", "slot": "think"},
        ):
            _, visible, _ = self.encode([ITEMS, ITEMS[:1]], **text)
            assert visible.any(-1).all()
            output = self.run([ITEMS])
            assert torch.isfinite(output).all()
            assert not torch.equal(output, plain), f"no effect: {text}"

    def tokens(self):
        """9. Token ids decode back to the templated string; the attach points are prefixes."""
        for slot, end in (("think", "<think>\n\n"), ("user", "no semantic changes.")):
            conditioner = self.configure(slot=slot)
            for item in ITEMS:
                text = self.tokenizer.decode(conditioner.instance_tokens(item))
                assert text == f' "{item["text"]}"'
            prefix = self.tokenizer.decode(conditioner.base_ids[: conditioner.attach])
            assert prefix.endswith(end)
            assert conditioner.base_ids == self.ids[0].tolist()
        conditioner = self.configure(mode="global_seq", slot="user")
        text = self.tokenizer.decode(conditioner.global_tokens(ITEMS))
        order = '"HELLO", "Cafe {x}", "a much longer string"'
        assert f"no semantic changes. The image features the texts {order}.<|im_end|>" in text

    def batch_invariance(self):
        """10. A sample does not depend on the rest of the batch, in either mode, and has its text."""
        pixels = fixed_pixels(512, 512, 3).to(self.device)
        batch, worst = [ITEMS, [], ITEMS[:1]], 0
        plain = self.run(None, pixels=pixels)
        plain_alone = [self.run(None, pixels=pixels[i : i + 1]) for i in range(len(batch))]
        for text in ({"mode": "global_seq", "slot": "user"}, {"visibility": "bind"}):
            self.configure(**text)
            together = self.run(batch, pixels=pixels)
            check_differs(f"{text} in a batch", together, plain, batch)
            for index, items in enumerate(batch):
                alone = self.run([items], pixels=pixels[index : index + 1])
                check_differs(f"{text} alone", alone, plain_alone[index], [items])
                error = close_images(together[index], alone[0], self.cell_tolerance, f"{text} {index}")
                worst = max(worst, error)
        return worst

    def real_batches(self, pixels, instances, selected):
        """(name, alone, together, error): real images alone and in pairs, first without text.

        selected are the strings to use per image, written out: production selects exactly those.
        Every text is encoded correctly (error is the largest of encodings), reaches the attention
        (run) and changes the output."""

        def outputs(texts, size):
            parts = [
                self.run(texts and texts[i : i + size], pixels=pixels[i : i + size])
                for i in range(0, len(pixels), size)
            ]
            result = torch.cat(parts)
            assert torch.isfinite(result).all(), "an output is not finite"
            return result

        plain = [outputs(None, size) for size in (1, 2)]
        yield "without text", *plain, 0
        for name, text in (
            ("bind", {"visibility": "bind"}),
            ("global_seq", {"mode": "global_seq", "slot": "user"}),
        ):
            conditioner = self.configure(**text)
            used = [[item["text"] for item in conditioner.describe(items, GRID)[0]] for items in instances]
            assert used == selected, f"{name}: selected {used}, expected {selected}"
            starts = {size: range(0, len(instances), size) for size in (1, 2)}
            error = max(self.encodings([instances[i : i + n] for i in starts[n]]) for n in starts)
            results = [outputs(instances, size) for size in (1, 2)]
            for size, result, without in zip((1, 2), results, plain):
                check_differs(f"{name}, {size} at a time", result, without, selected)
            yield name, *results, error

    def batch_control(self, pixels, instances, selected, factor=2):
        """10. In bfloat16: batching real images costs no more with text than without, no cell changes
        beyond rounding, and every image keeps its own text: its tokens are visible, and where their
        effect can be told from rounding, the batched output shows it."""
        report = {}
        for name, alone, together, encodings in self.real_batches(pixels, instances, selected):
            errors = cell_errors(together, alone)
            largest = close_images(together, alone, CELL_LIMIT, name)
            if name == "without text":
                plain, plain_together, control = alone, together, errors
                report[name] = {"max": largest}
                continue
            report[name] = {"max": largest, "encodings": encodings}
            report[name].update(check_control(name, errors, control, factor))
            report[name]["shares"] = check_effects(name, plain, alone, together)
            report[name]["cells"] = check_cells(name, plain, alone, plain_together, together)
        return report

    def batch_exact(self, pixels, instances, selected):
        """10. In float32: every cell of every real image, with and without text."""
        return {
            name: close_images(together, alone, self.cell_tolerance, name)
            for name, alone, together, _ in self.real_batches(pixels, instances, selected)
        }

    def busy_prompts(self, repeats=30):
        """Prompts encoded on their own GPU while the generator's GPU, the current one, is busy.

        Bitwise against the same encodings with both GPUs idle and the prompt's GPU as the current
        one, and the masks against the definition. Before encode_prompt built its mask on the CPU,
        this failed 60 times out of 60 in float32.
        """
        device, forward = prompt_device(self.model), self.model._t2i_prefix_forward
        batch, pixels = [ITEMS, ITEMS[:1]], fixed_pixels(512, 512, 1).to(self.device)
        conditioner, masks = self.configure(mode="global_seq", slot="user"), []
        prompts = [conditioner.global_tokens(items) for items in batch]

        def watched(prompt_ids, indexes, attention_mask):
            masks.append(attention_mask["full_attention"])
            return forward(prompt_ids, indexes, attention_mask)

        def encode(ids):
            with self.mode(), self.context():
                return encode_prompt(self.model, torch.tensor([ids], device=device))

        def idle():
            for used in {self.device, device}:
                if used.type == "cuda":
                    torch.cuda.synchronize(used)

        reference = []
        for ids in prompts:
            idle()
            with current_device(device):
                reference.append([(k.cpu(), v.cpu()) for k, v in encode(ids)])
        if self.device.type == "cuda":
            assert torch.cuda.current_device() == self.device.index != device.index, "needs two GPUs"
        wrong = 0
        self.model._t2i_prefix_forward = watched
        try:
            for number in range(repeats * len(prompts)):
                kind = number % len(prompts)
                self.run([batch[kind]], pixels=pixels, watch=False)  # still queued when we go on
                masks.clear()
                encoded = encode(prompts[kind])
                length = len(prompts[kind])
                shown = torch.ones(length, length, dtype=torch.bool).tril()
                mask = masks[0][0, 0].cpu()
                same = torch.equal(mask == 0, shown) and torch.equal(mask == -torch.inf, ~shown)
                for pair, expected in zip(encoded, reference[kind]):
                    same &= all(torch.equal(a.cpu(), b) for a, b in zip(pair, expected))
                wrong += not same
        finally:
            del self.model._t2i_prefix_forward
        assert not wrong, f"{wrong} of {repeats * len(prompts)} prompts are wrong next to a busy GPU"

