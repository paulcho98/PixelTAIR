import contextlib
import functools
import gc
import json
import tempfile
import weakref
from pathlib import Path

import numpy as np
import torch
from checks import GRID, MODES, SEMANTICS, Checks, check_unmodified, close, close_images, reach
from forward import fixed_pixels
from safetensors.torch import load_file, save_file
from tiny import ITEMS, build, polygon, quad, training_config

from scalesr.instances import TEXT_DEFAULTS, eligible_text, polygon_cells, select_instances, self_intersects, text_config
from scalesr.models.attention import joint_attention, merge_partitions, text_partition, windowed_partition
from scalesr.models.full import GenerationModel, export_full
from scalesr.models import slr as slr_module
from scalesr.models import text as text_module
from scalesr.models.offload import LayerOffload
from scalesr.models.slr import SLR, FastSLR
from scalesr.models.text import TextConditioner
from scalesr.models.training import weight_config
from scalesr.models.weights import read_config
from scalesr.pipeline import ScaleSR

DIRECTORY = tempfile.TemporaryDirectory()


@functools.lru_cache(maxsize=1)
def files():
    return build(DIRECTORY.name)


def load(**text):
    base, weights = files()
    return ScaleSR.from_pretrained(weights, device="cpu", base_model=base, compile=False, text=text)


@functools.lru_cache(maxsize=1)
def checks():
    pipe = load(mode="branch")
    return Checks(pipe.model, pipe.input_ids, 1e-3, torch.float32)


@functools.lru_cache(maxsize=1)
def native_checks():
    """In bfloat16, as the released weights run."""
    pipe = load(mode="branch")
    return Checks(pipe.model, pipe.input_ids, 0.1)


@functools.lru_cache(maxsize=1)
def reference():
    return check_unmodified(*files(), "cpu", DIRECTORY.name, ["--miniature"])


def raises(function, text):
    try:
        function()
    except ValueError as error:
        assert text in str(error), error
    else:
        raise AssertionError(f"Expected ValueError: {text}")


def test_unmodified_and_zero_instances():
    native_checks().zero_instances(reference()[512])


def test_semantics_in_every_mode():
    """G2A-R4-02: with and without gradients, with the modules in eval and in training mode."""
    for mode in MODES:
        with checks().use(mode) as current:
            for name in SEMANTICS:
                getattr(current, name)()


def test_semantics_in_bfloat16():
    """The checks that gpu_conditioning.py runs, in its precision and modes."""
    for mode in ("inference", "training"):
        with native_checks().use(mode) as current:
            for name in SEMANTICS:
                getattr(current, name)()


def test_modes_are_real():
    """The gradient modes build a graph, through checkpointing in training mode."""
    c, attend, seen = checks(), slr_module.window_attention, []

    def watched(*args, **options):
        output = attend(*args, **options)
        seen.append((output.requires_grad, c.model.slr.training, torch.is_inference(output)))
        return output

    with patched(slr_module, "window_attention", watched):
        for mode, (gradients, training) in MODES.items():
            seen.clear()
            with c.use(mode):
                c.run([ITEMS])
            assert set(seen) == {(gradients, training, not gradients)}, mode
    assert not c.model.training and not any(p.requires_grad for p in c.model.parameters())


def test_plain_prompt_cache():
    plain = load()
    assert plain.model.conditioner is None
    for (k, v), (k0, v0) in zip(plain.model.prompt_cache, native_checks().cache):
        assert torch.equal(k, k0) and torch.equal(v, v0)


def fails(check):
    try:
        check()
    except AssertionError:
        return
    raise AssertionError("The check accepts this fault")


@contextlib.contextmanager
def patched(owner, name, value):
    original = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, original)


def test_checks_detect_faults():
    """G2A-09: the faults that the first version of the checks accepted, and some more."""
    c = checks()
    encode, sequence = text_module.encode_branches, TextConditioner.global_sequence
    anchor = text_module.anchor_keys

    def early(model, cache, attach, ids):
        return encode(model, cache, attach - 8, ids)

    def reordered(*args):
        layers = encode(*args)
        return [(k.flip(0), v.flip(0)) for k, v in layers]

    def untimed(*args):
        layers, visible, _ = sequence(*args)
        return layers, visible, None

    def swapped(rotation, key, anchors):
        return anchor(rotation, key, anchors.flip(-1))

    def shifted(rotation, key, anchors):
        return anchor(rotation, key, anchors + (anchors > 0))

    with patched(text_module, "encode_branches", early):
        fails(c.causal_reference)
    with patched(text_module, "encode_branches", reordered):
        fails(c.causal_reference)
    with patched(TextConditioner, "global_sequence", untimed):
        fails(c.global_reference)
    # The override is returned but not applied.
    attend = slr_module.window_attention

    def ignoring(*args, temporal=None, **options):
        return attend(*args, **options)

    with patched(slr_module, "window_attention", ignoring):
        fails(c.global_reference)
    for wrong in (swapped, shifted):
        with patched(text_module, "anchor_keys", wrong):
            fails(c.position)


def with_gradients_only(change):
    """window_attention with its text arguments changed, but only when gradients are enabled."""
    attend = slr_module.window_attention

    def faulty(attention, hidden, indexes, prefix, *args, visible=None, temporal=None, **options):
        if torch.is_grad_enabled():
            prefix, visible, temporal = change(attention, prefix, visible, temporal)
        options.update(visible=visible, temporal=temporal)
        return attend(attention, hidden, indexes, prefix, *args, **options)

    return faulty


def bind_becomes_all(attention, prefix, visible, temporal):
    """The reviewer's fault: every token sees every instance; padding stays hidden."""
    if visible is not None:
        visible = visible.any(1, keepdim=True).expand_as(visible)
    return prefix, visible, temporal


def test_checks_detect_faults_with_gradients():
    """G2A-R4-02: faults that exist only with gradients pass in inference and fail in training."""
    c = checks()

    def unanchored(attention, prefix, visible, temporal):
        key = prefix[0].clone()
        key[:, :, 374:, 16:] = key[:, :, 374:, 16:].roll(1, -1)
        return (key, prefix[1]), visible, temporal

    def padding(attention, prefix, visible, temporal):
        return prefix, None if visible is None else torch.ones_like(visible), temporal

    def timeless(attention, prefix, visible, temporal):
        return prefix, visible, None

    def last_layer(attention, prefix, visible, temporal):
        if attention.layer_idx == 0:
            return prefix, visible, temporal
        return bind_becomes_all(attention, prefix, visible, temporal)

    cases = (
        (bind_becomes_all, "binding"),
        (bind_becomes_all, "regions"),
        (last_layer, "regions"),
        (padding, "binding"),
        (padding, "regions"),
        (timeless, "global_reference"),
        (unanchored, "explicit_attention"),
        (bind_becomes_all, "explicit_attention"),
        (timeless, "explicit_attention"),
        (last_layer, "explicit_attention"),
    )
    for change, name in cases:
        # Not by watching the forward: each check has to see the fault itself.
        unwatched = patched(c, "watched", lambda *args: contextlib.nullcontext())
        with unwatched, patched(slr_module, "window_attention", with_gradients_only(change)):
            if name != "regions":  # it always differentiates
                getattr(c, name)()
            with c.use("training"):
                fails(getattr(c, name))


def test_user_attach_point():
    """G2A-R2-09: prompts that also occur in the fixed text around the user message."""
    c = checks()
    config = text_config({"mode": "branch", "slot": "user"})
    head = "<|im_start|>user\n"
    for prompt in ("assistant", "<img>", "user", "think", c.prompt):
        conditioner = TextConditioner(config, c.tokenizer, c.model, prompt)
        prefix = c.tokenizer.decode(conditioner.base_ids[: conditioner.attach])
        query = c.tokenizer.decode(conditioner.base_ids)
        assert prefix.endswith(head + prompt) and prefix.count(head) == 1
        assert query[len(prefix) :].startswith("<|im_end|>\n<|im_start|>assistant")


def test_cell_error_is_per_cell():
    """G2A-R7-01: the largest RGB error of one cell, for one image and for a batch."""
    generator = torch.Generator().manual_seed(8)
    image = torch.rand((3, 512, 512), generator=generator) * 2 - 1
    scale = image.square().mean().sqrt()
    uniform, column, shifted = image.clone(), image.clone(), image.clone()
    uniform[:, 384:416, 128:160] += 0.16 * scale  # one cell, all channels
    column[1, :, 128:160] += 0.06 * scale  # one channel of a whole column of cells
    shifted[:, 384:416, 128:160] = image[:, 384:416, 127:159]  # one cell moved by a pixel
    moved = (shifted - image)[:, 384:416, 128:160].square().mean().sqrt() / scale
    cases = ((uniform, 0.16), (column, 0.06 / 3**0.5), (shifted, moved.item()))
    for changed, wanted in cases:
        # In the batch the other image is brighter: each error is relative to its own image.
        batch = torch.stack([3 * image, changed]), torch.stack([3 * image, image])
        for actual, expected in ((changed, image), (changed[None], image[None]), batch):
            error = close_images(actual, expected, 1.01 * wanted, "cell")
            assert abs(error - wanted) < 1e-3 * wanted
            fails(lambda: close_images(actual, expected, 0.99 * wanted, "cell"))
    close_images(column, image, 0.05, "3.5 % is within 5 %")
    fails(lambda: close_images(uniform, image, 0.05, "16 % is not"))
    fails(lambda: close_images(shifted, image, 0.05, "neither is a shift"))


def test_mask_geometry():
    cells = polygon_cells(polygon(33, 70, 95, 95), GRID)
    assert np.argwhere(cells).tolist() == [[2, 1], [2, 2]]
    assert np.argwhere(polygon_cells(polygon(33, 70, 96, 95), GRID)).tolist() == [[2, 1], [2, 2], [2, 3]]
    # A coordinate lies in pixel floor(x): 31.6 and 95.9 are still inside cells 0 and 2.
    fractional = polygon_cells(polygon(10.2, 70.7, 31.6, 95.9), GRID)
    assert np.argwhere(fractional).tolist() == [[2, 0]]
    assert polygon_cells(polygon(33, 70, 95, 95), GRID, 1).sum() == 12
    assert polygon_cells(polygon(0, 0, 512, 512), GRID).all()
    diagonal = polygon_cells([[0, 0], [10, 0], [511, 500], [511, 511]], GRID)
    assert diagonal[0, 0] and diagonal[15, 15] and not diagonal[0, 15] and not diagonal[15, 0]
    assert not polygon_cells(polygon(600, 600, 700, 700), GRID).any()


def test_selection():
    assert eligible_text("15 ST") and eligible_text("x" * 25)
    assert not any(map(eligible_text, ("", "x" * 26, "Café", "a\n")))
    config = text_config({"mode": "branch", "max_instances": 2})
    items = [{"text": "é", "polygon": polygon(0, 0, 9, 9)}, *ITEMS]
    items.insert(1, {"text": "off", "polygon": polygon(600, 0, 700, 9)})
    assert [item["text"] for item, _ in select_instances(items, config, GRID)] == [
        ITEMS[0]["text"],
        ITEMS[1]["text"],
    ]
    # G2A-R14-03: numbers, the texts of the first real images.
    numbers = [{"text": text, "polygon": polygon(0, 0, 9, 9)} for text in ("3", "1-125")]
    assert [item["text"] for item, _ in select_instances(numbers, config, GRID)] == ["3", "1-125"]


def test_selection_dilates():
    for dilate in (0, 1, 2):
        config = text_config({"mode": "branch", "dilate": dilate})
        for item, cells in select_instances(ITEMS, config, GRID):
            assert np.array_equal(cells, polygon_cells(item["polygon"], GRID, dilate))
    assert len({polygon_cells(ITEMS[0]["polygon"], GRID, dilate).sum() for dilate in range(3)}) == 3


def test_conditioner_does_not_keep_the_model():
    """G2A-R3-01: whoever holds a conditioner does not hold 34 GB of weights with it."""
    pipe = load(mode="branch")
    conditioner, model = pipe.model.conditioner, weakref.ref(pipe.model)
    del pipe
    gc.collect()
    assert conditioner.attach == 371 and model() is None


def test_focus_is_union_of_cells():
    c = checks()
    length = c.ids.shape[1]
    _, focus, _ = c.encode([ITEMS, ITEMS[:1]], visibility="focus")
    union = sum(polygon_cells(item["polygon"], GRID).astype(int) for item in ITEMS) > 0
    expected = torch.from_numpy(union).flatten()
    assert torch.equal(focus[0, :, length:], expected[:, None].expand_as(focus[0, :, length:]))
    size = len(c.model.conditioner.instance_tokens(ITEMS[0]))
    assert not focus[1, :, length + size :].any() and focus[1, :, length : length + size].any()


def test_partition_with_mask_equals_joint_attention():
    generator = torch.Generator().manual_seed(0)
    query = torch.randn((2, 4, 256, 16), generator=generator)
    key, value = (torch.randn((2, 2, 256 + 30, 16), generator=generator) for _ in range(2))
    visible = torch.rand((2, 256, 30), generator=generator) > 0.5
    visible[..., :3] = True
    joint = joint_attention(query, key, value, visible, scale=0.25)
    for chunk in (4096, 100):
        with torch.no_grad():
            text = text_partition(
                query, key[:, :, :30], value[:, :, :30], scale=0.25, chunk_size=chunk, mask=visible[:, None]
            )
            local = windowed_partition(
                query, key[:, :, 30:], value[:, :, 30:], GRID, 16, scale=0.25
            )
        close(merge_partitions([local, text]), joint, 1e-4, "masked partitions")


def test_large_grid():
    c = native_checks()
    c.configure(visibility="bind")
    output, plain = c.run([ITEMS], size=640), c.run(None, size=640)
    assert torch.equal(plain.cpu(), reference()[640])
    assert torch.isfinite(output).all() and not torch.equal(output, plain)
    c.configure(position=True)
    raises(lambda: c.run([ITEMS], size=640), "at most 512x512")


def test_global_order_and_slots():
    """Reading order is top to bottom, then left to right; each slot has its place in the query."""
    c = checks()
    boxes = {"D": (10, 200, 60, 230), "B": (300, 20, 350, 50), "A": (90, 20, 140, 50), "C": (5, 90, 50, 120)}
    items = [{"text": text, "polygon": polygon(*box)} for text, box in boxes.items()]
    # G2A-R6-06: slanted boxes. A and B both reach up to y = 20, A further left; by their first points
    # B (95, 20) comes before A (120, 50), and D (300, 70) before C (10, 100).
    slanted = {
        "D": ((300, 70), (380, 90), (375, 120), (295, 100)),
        "B": ((95, 20), (160, 40), (155, 70), (100, 50)),
        "C": ((10, 100), (80, 64), (90, 90), (20, 126)),
        "A": ((120, 50), (200, 20), (210, 60), (90, 80)),
    }
    slanted = [{"text": text, "polygon": quad(*points)} for text, points in slanted.items()]
    texts = 'The image features the texts "A", "B", "C", "D".'
    for slot, before, after in (
        ("user", "no semantic changes. ", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<img>"),
        ("think", "<|im_start|>assistant\n<think>\n\n ", "\n</think>\n\n<img>"),
    ):
        conditioner = c.configure(mode="global_seq", slot=slot)
        for given in (items, slanted, slanted[::-1]):
            query = c.tokenizer.decode(conditioner.global_tokens(given))
            assert query.endswith(before + texts + after), query[-200:]


def test_large_grid_regions():
    """Above 512x512 the mask goes through the text partition: the same regions hold."""
    c = checks()
    grid, calls = (20, 20), []
    for visibility in ("all", "focus", "bind"):
        conditioner = c.configure(visibility=visibility)
        batch = [ITEMS, ITEMS[:1]]
        handle = c.model.slr.register_forward_pre_hook(
            lambda module, args, options: calls.append((args, options)), with_kwargs=True
        )
        try:
            with c.use("gradients"):
                c.run(batch, pixels=fixed_pixels(640, 640, 2))
        finally:
            handle.remove()
        args, options = calls.pop()
        selected = [select_instances(items, conditioner.config, grid) for items in batch]
        for layer in reach(c.model, args, options, selected, c.ids.shape[1]):
            assert layer["leak"] == 0 and layer["used"] > 0, f"{visibility}: {layer}"


def test_every_text_option_survives_saving():
    """Weights trained with any option are loaded with it, and options of the caller win."""
    base, weights = files()
    changed = {
        "mode": "branch",
        "visibility": "bind",
        "position": True,
        "slot": "user",
        "template": " <{text}>",
        "global_template": " Texts: {list}",
        "dilate": 1,
        "max_instances": 2,
        "instance_dropout": 1.0,
        "prompt_dropout": 1.0,
        "prompt_device": "meta",
    }
    assert changed.keys() == TEXT_DEFAULTS.keys()
    assert all(changed[name] != TEXT_DEFAULTS[name] for name in changed)
    config = training_config(base, **changed)
    metadata = weight_config(config, {"seed": 1})
    stored = Path(DIRECTORY.name) / "options.safetensors"
    save_file(
        load_file(weights), stored, metadata={key: json.dumps(v) for key, v in metadata.items()}
    )

    def loaded(text=None):
        return ScaleSR.from_pretrained(stored, "cpu", base_model=base, compile=False, text=text)

    pipe = loaded()
    wanted = {**changed, "prompt_device": None}  # where it was trained does not matter
    assert pipe.model.conditioner.config == wanted
    assert read_config(stored)["experiment"] == {"seed": 1}
    override = loaded({"slot": "think", "dilate": 0}).model.conditioner.config
    assert override == {**wanted, "slot": "think", "dilate": 0}
    assert loaded({"mode": "none"}).model.conditioner is None
    # Dropout belongs to training: with both at 1 the text still conditions the inference.
    pixels = fixed_pixels(512, 512)
    outputs = [pipe.predict(pixels, (512, 512), items) for items in (ITEMS, None)]
    assert not torch.equal(*outputs)


def test_unsupported_paths():
    c = checks()
    c.configure()
    slr = c.model.slr
    fast = FastSLR.__new__(FastSLR)
    torch.nn.Module.__init__(fast)
    try:
        c.model.slr = fast
        raises(lambda: c.encode([ITEMS]), "fast or offload")
        c.model.slr = SLR()
        c.model.slr.offload = object.__new__(LayerOffload)
        raises(lambda: c.encode([ITEMS]), "fast or offload")
    finally:
        c.model.slr = slr
    device = torch.device("cuda")
    slr.compile = True
    try:
        with torch.no_grad():
            c.configure().check_path(c.model, device, GRID)
            raises(lambda: c.configure().check_path(c.model, device, (20, 20)), "compile=False")
    finally:
        slr.compile = False
    raises(lambda: load().predict(torch.zeros(1, 3, 512, 512), (512, 512), ITEMS), "text.mode")
    raises(lambda: export_full(None, None, {"text": {"mode": "branch"}}, "unused"), "ScaleSR-Full")
    full = GenerationModel(c.model.config, {"hidden_size": 64, "hidden": 16, "bias_init": -2.0})
    assert not hasattr(full, "conditioner")


def test_config_validation():
    raises(lambda: text_config({"mode": "x"}), "text.mode")
    raises(lambda: text_config({"modes": "x"}), "Unknown")
    raises(lambda: text_config({"mode": "global_seq", "position": True}), "need text.mode: branch")


def test_self_intersection():
    simple = polygon(10, 10, 80, 30)
    assert not self_intersects(simple)
    crossed = simple[:8] + simple[8:][::-1]
    assert self_intersects(crossed)
    assert self_intersects(polygon(10, 10, 80, 10))
    assert not self_intersects([simple[0], *simple])
    # A vertex on another edge, and an edge that runs back over another one.
    assert self_intersects([[0, 0], [10, 0], [10, 10], [5, 0], [0, 10]])
    assert self_intersects([[0, 0], [10, 0], [10, 10], [7, 10], [7, 0], [3, 0], [0, 10]])
    concave = [[0, 0], [10, 0], [10, 10], [5, 3], [0, 10]]
    assert not self_intersects(concave)
