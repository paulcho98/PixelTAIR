"""The understanding branch on another GPU than the current one, without a GPU."""

import contextlib
import functools
import io
import itertools
import json
import sys
import tempfile
from pathlib import Path

import checks as checks_module
import forward
import gpu_conditioning
import numpy as np
import torch
from checks import GRID, check_cells, check_control, check_effects
from forward import fixed_pixels
from gpu_conditioning import real_images
from PIL import Image
from test_conditioning import checks, fails, native_checks, patched
from tiny import ITEMS
from torch.overrides import TorchFunctionMode

import scalesr.pipeline
from scalesr.models import text as text_module
from scalesr.models.slr import SLR
from scalesr.models.text import checked_mask, encode_branches, encode_prompt

PROMPT = torch.device("cuda:1")


def tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        yield from tensors(list(value.values()))
    elif isinstance(value, (list, tuple)):
        for part in value:
            yield from tensors(part)


class PretendGPU(TorchFunctionMode):
    """Marks CPU tensors as being on cuda:1 and applies PyTorch's rules for mixing devices.

    Results of marked tensors are marked, .to(cuda:1) and device=cuda:1 mark, .cpu() unmarks. Mixing a
    marked tensor with an unmarked one raises, except for 0-dim tensors: PyTorch accepts those, and
    this is where the garbage came from. mixed lists such calls, and seen the current device of all.
    """

    def __init__(self):
        super().__init__()
        self.current, self.mixed, self.seen = 0, [], set()

    def mark(self, value):
        for tensor in tensors(value):
            tensor.pretend = True
        return value

    @contextlib.contextmanager
    def device(self, device):
        before, self.current = self.current, torch.device(device).index
        try:
            yield
        finally:
            self.current = before

    def __torch_function__(self, function, types, args=(), kwargs=None):
        kwargs, name = dict(kwargs or {}), getattr(function, "__name__", "")
        inputs = list(tensors([*args, *kwargs.values()]))
        marked = [t for t in inputs if getattr(t, "pretend", False)]
        if function == torch.Tensor.device.__get__:
            return PROMPT if marked else torch.device("cpu")
        moved = [a for a in (*args[1:], kwargs.get("device")) if isinstance(a, (torch.device, str))]
        if name in ("to", "cpu"):
            target = torch.device(moved[0]) if moved else None
            args = [a for a in args if not isinstance(a, (torch.device, str))]
            kwargs.pop("device", None)
            result = function(*args, **kwargs) if name == "to" and len(args) + len(kwargs) > 1 else args[0]
            result = result.detach().clone() if name == "cpu" or moved else result
            on_gpu = bool(marked) if name == "to" and target is None else target == PROMPT
            return self.mark(result) if on_gpu else result
        if kwargs.get("device") is not None and torch.device(kwargs["device"]) == PROMPT:
            kwargs["device"], marked = "cpu", marked or [None]
        if marked:
            self.seen.add(self.current)
            others = [t for t in inputs if not getattr(t, "pretend", False)]
            if any(t.dim() for t in others):
                raise RuntimeError(f"Expected all tensors to be on the same device: {name}")
            if others:
                self.mixed.append((name, self.current))
        result = function(*args, **kwargs)
        return self.mark(result) if marked else result


@contextlib.contextmanager
def pretended(checks):
    """The understanding branch of the miniature on a pretended cuda:1; cuda:0 is current."""
    gpu = PretendGPU()
    stack = checks.model.language_model.model
    parameters = [
        p for name, p in stack.named_parameters() if "mot_gen" not in name
    ]
    gpu.mark(parameters)
    try:
        with patched(torch.cuda, "device", gpu.device), gpu, torch.no_grad():
            yield gpu
    finally:
        for parameter in parameters:
            del parameter.pretend


def real_encodings(c):
    conditioner = c.configure()
    ids = [conditioner.instance_tokens(item) for item in ITEMS]
    with torch.no_grad():
        return (
            encode_prompt(c.model, torch.tensor([conditioner.base_ids])),
            encode_branches(c.model, c.model.prompt_cache, conditioner.attach, ids),
        )


def test_encoding_on_another_device():
    """The whole understanding branch: own device current, no CPU scalar mixed in, same numbers."""
    c = checks()
    conditioner, expected = c.configure(), real_encodings(c)
    ids = [conditioner.instance_tokens(item) for item in ITEMS]
    given, create = [], text_module.native.create_block_causal_mask

    def helper(index):
        given.append(index.device)
        return create(index)

    with patched(text_module.native, "create_block_causal_mask", helper), pretended(c) as gpu:
        prompt = torch.tensor([conditioner.base_ids]).to(PROMPT)
        outcomes = (
            encode_prompt(c.model, prompt),
            encode_branches(c.model, c.model.prompt_cache, conditioner.attach, ids),
        )
        assert given == [torch.device("cpu")], "the upstream helper did not get a CPU index"
        assert gpu.current == 0, "the current device was not restored"
        for result in outcomes:
            assert all(tensor.device == PROMPT for tensor in tensors(result))
    assert not gpu.mixed, f"CPU scalars next to GPU tensors: {gpu.mixed}"
    for result, wanted in zip(outcomes, expected):
        for tensor, value in zip(tensors(result), tensors(wanted)):
            assert torch.equal(tensor, value)


def test_forwards_run_on_their_own_device():
    """Every layer of every understanding forward has its device as the current one."""
    c = checks()
    conditioner, current = c.configure(), []
    layer = c.model.language_model.model.layers[0]
    ids = [conditioner.instance_tokens(ITEMS[0])]
    with pretended(c) as gpu:
        handle = layer.register_forward_pre_hook(lambda *unused: current.append(gpu.current))
        try:
            prompt = torch.tensor([conditioner.base_ids]).to(PROMPT)
            encode_prompt(c.model, prompt)
            encode_branches(c.model, c.model.prompt_cache, conditioner.attach, ids)
            assert current == [1, 1] and gpu.current == 0
        finally:
            handle.remove()

        def broken(*unused):
            raise KeyError("stop")

        handle = layer.register_forward_pre_hook(broken)
        for encode in (
            lambda: encode_prompt(c.model, prompt),
            lambda: encode_branches(c.model, c.model.prompt_cache, conditioner.attach, ids),
        ):
            try:
                encode()
            except KeyError:
                assert gpu.current == 0, "the current device was not restored after an error"
            else:
                raise AssertionError("The hook did not run")
        handle.remove()


def test_the_pretended_gpu_shows_the_original_fault():
    """The upstream helper with an index on another GPU: two CPU scalars, cuda:0 current."""
    gpu = PretendGPU()
    with gpu:
        text_module.native.create_block_causal_mask(torch.arange(5).to(PROMPT))
    assert gpu.mixed == [("where", 0)]


def corrupted(mask):
    """What was seen: integers read as floats, stale values, exchanged scalars, no mask at all."""
    small, last = torch.tensor(394, dtype=torch.int32).view(torch.float32), mask.clone()
    last[..., -1, -1] = -torch.inf
    yield torch.where(mask == 0, small, small)
    yield torch.where(mask == 0, small, torch.tensor(3.1e-4))
    yield torch.where(mask == 0, -torch.inf, 0.0)
    yield torch.zeros_like(mask)
    yield torch.full_like(mask, torch.nan)
    yield torch.where(mask == 0, 0.0, -1e9)
    yield last


def test_corrupted_masks_are_refused():
    """In both kinds of masks, and by both encoders before anything is computed with them."""
    square = text_module.native.create_block_causal_mask(torch.arange(6))
    wide = torch.zeros(3, 1, 4, 10)
    wide[..., 6:] = torch.full((4, 4), -torch.inf).triu(1)
    for mask in (square, wide):
        assert checked_mask(mask) is mask
        for wrong in corrupted(mask):
            refused(lambda: checked_mask(wrong))
    c = checks()
    conditioner, forwards = c.configure(), []
    create = text_module.native.create_block_causal_mask
    ids = [conditioner.instance_tokens(ITEMS[0])]
    handle = c.model.language_model.model.register_forward_pre_hook(
        lambda *unused: forwards.append(1)
    )
    try:
        for number in range(7):
            wrong = lambda index: list(corrupted(create(index)))[number]  # noqa: B023, E731
            with patched(text_module.native, "create_block_causal_mask", wrong):
                refused(lambda: encode_prompt(c.model, torch.tensor([conditioner.base_ids])))
        with patched(torch, "full", lambda *args, **options: torch.zeros(args[0])):
            refused(lambda: encode_branches(c.model, c.model.prompt_cache, conditioner.attach, ids * 2))
    finally:
        handle.remove()
    assert not forwards


def refused(call):
    try:
        call()
    except RuntimeError as error:
        assert "mask of the prompt is corrupted" in str(error), error
        return
    raise AssertionError("Accepted a corrupted mask")


def test_busy_prompts_detects_a_wrong_encoding():
    """The two-GPU check of gpu_conditioning.py: passes here, and fails for the faults it is for."""
    c = checks()
    c.busy_prompts(repeats=1)
    create, calls = text_module.native.create_block_causal_mask, []

    def sometimes(index):
        calls.append(1)
        mask = create(index)
        return torch.zeros_like(mask) if len(calls) > 4 else mask

    with patched(text_module.native, "create_block_causal_mask", sometimes):
        with patched(text_module, "checked_mask", lambda mask: mask):
            fails(lambda: c.busy_prompts(repeats=2))
    assert "_t2i_prefix_forward" not in vars(c.model)


def test_busy_prompts_compares_keys_and_values():
    """G2A-R10-05, G2A-R11-05: wrong numbers with a correct mask; one key, or one value, is enough."""
    c, encode, calls = checks(), checks_module.encode_prompt, []

    def wrong_later(part):
        def encoder(model, ids):
            calls.append(1)
            layers = [(k.clone(), v.clone()) for k, v in encode(model, ids)]
            if len(calls) > 3:
                layers[-1][part][..., -1, -1] += 1e-3
            return layers

        return encoder

    for part in (0, 1):
        with patched(checks_module, "encode_prompt", wrong_later(part)):
            calls.clear()
            c.busy_prompts(repeats=0)
            calls.clear()
            fails(lambda: c.busy_prompts(repeats=1))


def test_working_precision_checks():
    """G2A-R10-03: exactly the bfloat16 checks of gpu_conditioning.py, with its limits."""
    # G2A-R11-06: written out, so that a check cannot disappear from both places at once.
    required = {"base_prefix", "binding", "regions", "position", "finite", "tokens"}
    required |= {"all_visible", "explicit_attention", "global_reference", "batch_invariance", "encodings"}
    required |= {"oracle_cells"}
    assert set(gpu_conditioning.WORKING) == required
    c, limits = native_checks(), (gpu_conditioning.VECTORS, gpu_conditioning.CELLS)
    assert (*limits, gpu_conditioning.ENCODINGS) == (0.05, 0.15, 0.3)
    for mode in ("inference", "training"):
        with c.use(mode), working_limits(c):
            for name in gpu_conditioning.WORKING:
                getattr(c, name)()


@contextlib.contextmanager
def working_limits(c):
    with (
        patched(c, "tolerance", gpu_conditioning.VECTORS),
        patched(c, "cell_tolerance", gpu_conditioning.CELLS),
        patched(c, "encoding_tolerance", gpu_conditioning.ENCODINGS),
    ):
        yield


@contextlib.contextmanager
def lost_text(c, kind, mode, when, gradients):
    """The text is silently lost: in one mode of the conditioning, for some batches, and only with
    or only without gradients. when(count, mixed) selects by batch size and samples without text.

    plain: the generator takes the path without text, so the output is exactly that without text.
    hidden: it takes the path with text but sees the released prompt, equal up to rounding.
    zeros: the keys and values of the text are zero.
    """
    forward, call = SLR.forward, text_module.TextConditioner.__call__

    def lose(texts):
        chosen = c.model.conditioner.config["mode"] == mode and torch.is_grad_enabled() == gradients
        return chosen and any(texts) and when(len(texts), not all(texts))

    def faulty(slr, model, hidden, indexes, cache, grid, visible=None, temporal=None):
        if visible is not None and lose((visible.any(1).sum(-1) != 374).tolist()):
            cache = [[t.expand(len(hidden), -1, -1, -1) for t in pair] for pair in c.cache]
            visible = visible.new_ones(len(hidden), 256, 374) if kind == "hidden" else None
            temporal = None
        return forward(slr, model, hidden, indexes, cache, grid, visible=visible, temporal=temporal)

    def without_values(conditioner, model, instances, *args):
        result = call(conditioner, model, instances, *args)
        texts = [bool(conditioner.describe(items, GRID)[1]) for items in instances]
        if result is None or not lose(texts):
            return result
        layers, start = [], 374 if mode == "branch" else 0
        for pair in result[0]:
            pair = [tensor.clone() for tensor in pair]
            for tensor in pair:
                tensor[torch.tensor(texts), :, start:] = 0
            layers.append(tuple(pair))
        return layers, *result[1:]

    owner, name, change = SLR, "forward", faulty
    if kind == "zeros":
        owner, name, change = text_module.TextConditioner, "__call__", without_values
    with patched(owner, name, change):
        yield


# When the text is lost, and the batches of real images in which that happens.
LOSSES = {
    "alone": lambda count, mixed: count == 1,
    "in mixed batches": lambda count, mixed: mixed,
    "in pairs": lambda count, mixed: count == 2 and not mixed,
    "in batches": lambda count, mixed: count > 1,
    "always": lambda count, mixed: True,
}


def strings(instances):
    return [[item["text"] for item in items] for items in instances]


def real_pairs(c):
    """The part of batch_control that is exact: every text encoded, attended to, and in the output."""
    pixels = torch.rand((4, 3, 512, 512), generator=torch.Generator().manual_seed(12))
    instances = [ITEMS, ITEMS[:1], [], ITEMS[1:]]
    for _ in c.real_batches(pixels, instances, strings(instances)):
        pass


def accepts(check):
    try:
        check()
    except AssertionError:
        return False
    return True


def test_lost_text_is_found():
    """G2A-R12-02 as a class: text lost in bfloat16 for one kind of batch, mode and gradient mode."""
    c = native_checks()

    def without(name):
        nothing = {"watched": lambda *args: contextlib.nullcontext(), "encodings": lambda *args: 0}
        return patched(c, name, nothing[name])

    for run_mode in ("inference", "training"):
        with c.use(run_mode), working_limits(c):
            real_pairs(c)
            losses = [name for name in LOSSES if name != "in batches"]  # the two kinds of batches
            for mode, loss in itertools.product(("branch", "global_seq"), losses):
                if loss == "always" and run_mode == "training":
                    continue
                when = LOSSES[loss]
                case = mode, when, run_mode == "training"
                named = f"{run_mode}, {mode}, {loss}"
                with lost_text(c, "zeros", *case):
                    assert not accepts(c.encodings), named
                    assert loss != "in pairs" or not accepts(lambda: real_pairs(c)), named
                with lost_text(c, "hidden", *case):
                    assert not accepts(lambda: real_pairs(c)), named
                    assert loss == "in pairs" or not accepts(c.batch_invariance), named
                # The outputs alone, should the forward not be watched.
                with lost_text(c, "plain", *case), without("watched"):
                    assert not accepts(lambda: real_pairs(c)), named
                    assert loss == "in pairs" or not accepts(c.batch_invariance), named


def unchanged(images, texts, pixels):
    return images


def stubbed(c, change=unchanged, alone=unchanged, strength=0.5):
    """A model whose text brightens a corner of the image, and a further cell as a global prompt.

    Batches add noise and then change; alone does the same to the result of a single image.
    """
    generator = torch.Generator().manual_seed(9)

    def run(texts=None, pixels=None, **unused):
        images = pixels.clone()
        for image, items in zip(images, texts or []):
            image[:, 64:128, 64:192] += strength * len(items) / 3
            if c.model.conditioner.config["mode"] == "global_seq":
                image[:, 256:288, 256:288] += strength / 2 * len(items) / 3
        if len(pixels) > 1:
            noise = torch.randn(pixels.shape, generator=generator)
            return change(images + 0.01 * noise, texts, pixels)
        return alone(images, texts, pixels)

    return patched(c, "run", run)


def test_forwards_are_watched():
    """Every forward with text fails by itself if the text does not reach the attention."""
    c, call, forward = native_checks(), text_module.TextConditioner.__call__, SLR.forward

    def invisible(*args):
        layers, visible, temporal = call(*args)
        return layers, visible & (torch.arange(visible.shape[-1]) < 374), temporal

    def rejected(message):
        try:
            c.run([ITEMS])
        except AssertionError as error:
            assert message in str(error), error
        else:
            raise AssertionError(f"Accepted: {message}")

    c.configure(visibility="bind")
    c.run([ITEMS])
    with patched(text_module.TextConditioner, "__call__", invisible):
        rejected("layer 0 sees other tokens")
    for kind, message in (("plain", "0 of 3 layers"), ("hidden", "layer 0 sees other tokens")):
        with lost_text(c, kind, "branch", LOSSES["always"], False):
            rejected(message)
    # G2A-R13-01, G2A-R13-05: changes in place inside the generator, to one tensor at a time.
    for part, name in enumerate(("keys", "values")):

        def changed(slr, model, hidden, indexes, cache, grid, **options):
            cache[-1][part][..., -1, -1] += 1
            return forward(slr, model, hidden, indexes, cache, grid, **options)

        with patched(SLR, "forward", changed):
            rejected(f"layer 2: other {name}")

    def seen_by_all(slr, *args, visible, temporal):
        return forward(slr, *args, visible=visible.fill_(True), temporal=temporal)

    def at_another_time(slr, *args, visible, temporal):
        return forward(slr, *args, visible=visible, temporal=None)

    def seen_a_little(slr, *args, visible, temporal):
        return forward(slr, *args, visible=visible.float(), temporal=temporal)

    def earlier(slr, model, hidden, indexes, *args, **options):
        indexes = torch.cat((indexes[:1] - 10, indexes[1:]))
        return forward(slr, model, hidden, indexes, *args, **options)

    c.configure(visibility="focus")
    # G2A-R14-04, G2A-R14-05: a mask of 0 and 1 is added to the scores; images after 364 tokens.
    for fault in (seen_by_all, seen_a_little):
        with patched(SLR, "forward", fault):
            rejected("layer 0 sees other tokens")
    with patched(SLR, "forward", earlier):
        rejected("the image is at another time")
    # G2A-R14-01: no generator call, two of them, and one with the cache of another layer too many.
    with patched(type(c.model), "forward", lambda model, observation, **unused: observation):
        rejected("the generator ran with []")
    entered = []

    def once_more(slr, *args, **options):
        entered.append(1)
        if len(entered) == 1:
            slr(*args, **options)
        return forward(slr, *args, **options)

    with patched(SLR, "forward", once_more):
        rejected("the generator ran with [3, 3]")

    def one_more_layer(*args):
        layers, visible, temporal = call(*args)
        return [*layers, layers[-1]], visible, temporal

    with patched(text_module.TextConditioner, "__call__", one_more_layer):
        rejected("the generator ran with [4]")
    # G2A-R14-08: smaller images, which have fewer queries.
    for height, width in ((256, 256), (256, 512)):
        c.run([ITEMS], pixels=fixed_pixels(height, width))
    c.configure(mode="global_seq", slot="user")
    c.run([ITEMS])
    with patched(SLR, "forward", at_another_time):
        rejected("another temporal index")


def test_oracle_cells_are_told_apart():
    """One cell that silently equals another, without watching the forwards: C3 = C2 and C4u = C4."""
    c, call, encode = native_checks(), text_module.TextConditioner.__call__, text_module.encode_branches

    def seen_by_all(conditioner, model, instances, *args):
        layers, visible, temporal = call(conditioner, model, instances, *args)
        if conditioner.config["visibility"] == "focus" and len(instances) == count:
            visible = visible.any(1, keepdim=True).expand_as(visible)
        return layers, visible, temporal

    def attached_late(model, cache, attach, ids):
        return encode(model, cache, 371, ids)

    with patched(c, "watched", lambda *args: contextlib.nullcontext()):
        for count in (1, 2, 3):
            with patched(text_module.TextConditioner, "__call__", seen_by_all):
                fails(c.oracle_cells)
        with patched(text_module, "encode_branches", attached_late):
            fails(c.oracle_cells)
        # G2A-R14-06: two equal outputs that are not finite differ from each other.
        run, broken = c.run, torch.full((3, 512, 512), torch.nan)

        def not_finite(texts=None, pixels=None):
            output = run(texts, pixels=pixels)
            if c.model.conditioner.config["position"]:
                return torch.cat((output[:-1], broken[None]))
            return output

        with patched(c, "run", not_finite):
            try:
                c.oracle_cells()
            except AssertionError as error:
                assert "C6 is not finite" in str(error), error
            else:
                raise AssertionError("Outputs that are not finite were accepted")
    with patched(text_module, "encode_branches", attached_late), working_limits(c):
        fails(c.encodings)

    # G2A-R14-02: the text after a sample without text is lost, for one visibility and slot only.
    def lost_after_empty(conditioner, model, instances, *args):
        layers, visible, temporal = call(conditioner, model, instances, *args)
        if [conditioner.config[name] for name in ("mode", "visibility", "slot")] == ["branch", *kind]:
            for sample in range(1, len(instances)):
                if not instances[sample - 1]:
                    layers = [(k.clone(), v.clone()) for k, v in layers]
                    for tensor in (t for pair in layers for t in pair):
                        tensor[sample, :, 374:] = 0
        return layers, visible, temporal

    with working_limits(c), patched(text_module.TextConditioner, "__call__", lost_after_empty):
        for kind in itertools.product(("all", "bind"), ("think", "user")):
            fails(c.encodings)


def test_selection_of_the_real_images():
    """G2A-R14-03: production that drops a text cannot exempt its image from the checks."""
    assert [len(items) for items in gpu_conditioning.SELECTED] == [2, 2, 3, 2, 4, 3, 2, 1]
    c, select = native_checks(), text_module.select_instances
    pixels = torch.rand((2, 3, 512, 512), generator=torch.Generator().manual_seed(13))
    items = [{**item, "text": text} for item, text in zip(ITEMS, ("3", "4"))]

    def without_numbers(instances, config, grid):
        return [pair for pair in select(instances, config, grid) if not pair[0]["text"][0].isdigit()]

    for mode, message in ((None, None), ("branch", "bind: selected"), ("global_seq", "global_seq: selected")):

        def wrong(instances, config, grid):
            return (without_numbers if config["mode"] == mode else select)(instances, config, grid)

        with patched(text_module, "select_instances", wrong):
            try:
                assert len(list(c.real_batches(pixels, [items, items], [["3", "4"]] * 2))) == 3
            except AssertionError as error:
                assert message and message in str(error), error
            else:
                assert mode is None, f"A text that is not used was accepted in {mode}"


def test_batch_control():
    """The bfloat16 check of real batches: noise passes; every way to lose the text fails."""
    c = native_checks()
    generator = torch.Generator().manual_seed(10)
    pixels, instances = torch.rand((8, 3, 512, 512), generator=generator), [ITEMS] * 8
    with stubbed(c):
        report = c.batch_control(pixels, instances, strings(instances))
        assert set(report) == {"without text", "bind", "global_seq"}
        assert len(report["bind"]["shares"]) == 8

    def broad(images, texts, pixels):
        return images + 0.05 * torch.randn(pixels.shape, generator=generator) if texts else images

    def first_as_without_text(images, texts, pixels):
        """The example of the review: one of eight images, the pooled statistics do not notice."""
        if texts and torch.equal(pixels[0], first):
            images[0] = pixels[0]
        return images

    def exchanged(images, texts, pixels):
        images[:, :, 64:128, 64:192] -= 0.5 if texts else 0
        images[:, :, 300:364, 64:192] += 0.5 if texts else 0
        return images

    def not_finite(value):
        def change(images, texts, pixels):
            if texts and not texts[1]:
                images[1, 0, 5, 5] = value
            return images

        return change

    def rejected(message):
        try:
            c.batch_control(pixels, instances, strings(instances))
        except AssertionError as error:
            assert message in str(error), error
        else:
            raise AssertionError(f"Accepted: {message}")

    first = pixels[0]
    for change in (broad, first_as_without_text, exchanged):
        with stubbed(c, change):
            fails(lambda: c.batch_control(pixels, instances, strings(instances)))
    # An effect of 17 %, below the limit for single cells: only its projection shows the loss.
    with stubbed(c, strength=0.1):
        assert len(c.batch_control(pixels, instances, strings(instances))["bind"]["shares"]) == 8
    with stubbed(c, first_as_without_text, strength=0.1):
        rejected("lose or change their text")
    # G2A-R12-01: the same if the result of the single image has lost it, in one mode or in both.
    for modes in (("branch",), ("global_seq",), ("branch", "global_seq")):

        def alone_without_text(images, texts, pixels, shift=1e-4):
            chosen = texts and c.model.conditioner.config["mode"] in modes
            return pixels + shift if chosen and torch.equal(pixels[0], first) else images

        with stubbed(c, alone=alone_without_text, strength=0.1):
            rejected("lose or change their text")
        # Exactly the output without text is refused however weak the effect of the text is.
        exactly = functools.partial(alone_without_text, shift=0)
        with stubbed(c, alone=exactly, strength=0.1):
            rejected("1 at a time: no text in sample 0")
    # One bad pixel in an image without text, named as what it is.
    instances = [ITEMS, [], *[ITEMS] * 6]
    with stubbed(c):
        assert len(c.batch_control(pixels, instances, strings(instances))["bind"]["shares"]) == 7
    for value in (np.inf, -np.inf, np.nan):
        with stubbed(c, not_finite(value)):
            rejected("an output is not finite")
    # In float32 a single wrong cell of a single image is enough.
    with stubbed(c), patched(c, "cell_tolerance", 0.1):
        assert set(c.batch_exact(pixels, instances, strings(instances))) == {"without text", "bind", "global_seq"}
    with stubbed(c, first_as_without_text), patched(c, "cell_tolerance", 0.1):
        fails(lambda: c.batch_exact(pixels, instances, strings(instances)))


def test_batch_control_checks_single_cells():
    """G2A-R11-01: wrong results of one image that the statistics and the projection let through."""
    c = native_checks()
    generator = torch.Generator().manual_seed(11)
    pixels, instances = torch.rand((8, 3, 512, 512), generator=generator), [ITEMS] * 8

    def here(images, pixels):
        """The first of the eight images, if it is in this batch."""
        return [n for n, image in enumerate(pixels) if torch.equal(image, first)]

    def as_without_text(images, texts, pixels):
        for n in here(images, pixels):
            images[n] = pixels[n] + 1e-4  # not exactly, which check_differs would see
        return images

    def one_cell(images, texts, pixels):
        for n in here(images, pixels):
            cell = (slice(None), slice(64, 96), slice(64, 96))
            images[n][cell] = pixels[n][cell] if texts else pixels[n][cell] + 0.3
        return images

    def other_mode(images, texts, pixels):
        """bind gives what global_seq would have given, and the other way round."""
        if texts:
            sign = -1 if c.model.conditioner.config["mode"] == "global_seq" else 1
            for n in here(images, pixels):
                images[n, :, 256:288, 256:288] += sign * 0.25
        return images

    def one_cell_of_global_seq(images, texts, pixels):
        """G2A-R12-03: 0.25 of the image in a cell without text, with bind correct."""
        if texts and c.model.conditioner.config["mode"] == "global_seq":
            for n in here(images, pixels):
                images[n, :, 384:416, 384:416] += 0.25 * first.square().mean().sqrt()
        return images

    def only(texts_wanted, change):
        return lambda images, texts, pixels: (
            change(images, texts, pixels) if bool(texts) == texts_wanted else images
        )

    first = pixels[0]
    faults = (
        {"alone": only(True, as_without_text)},
        {"change": only(True, one_cell)},
        {"change": other_mode},
        {"change": only(False, one_cell)},
        {"alone": only(False, one_cell)},
        {"change": one_cell_of_global_seq},
        {"alone": one_cell_of_global_seq},
    )
    assert checks_module.CELL_LIMIT == 0.2
    for fault in faults:
        with stubbed(c, **fault):
            try:
                c.batch_control(pixels, instances, strings(instances))
            except AssertionError as error:
                assert "of one cell" in str(error), error
            else:
                raise AssertionError("One wrong cell was accepted")
    # G2A-R13-03: one of eight cells with an effect of 17 % loses it: too little for the other limits.
    cell = (slice(None), slice(64, 96), slice(64, 96))

    def loses_a_cell(images, texts, pixels):
        for n in here(images, pixels):
            images[n][cell] -= 0.1 * len(texts[n]) / 3 if texts else 0
        return images

    for where in ("change", "alone"):
        with stubbed(c, strength=0.1, **{where: loses_a_cell}):
            try:
                c.batch_control(pixels, instances, strings(instances))
            except AssertionError as error:
                assert "a cell loses its text" in str(error), error
            else:
                raise AssertionError("One lost cell was accepted")


def scale_of(image):
    return image.square().mean().sqrt()


def test_control_statistics():
    """Few cells may be far off, but not one in fifty; and a small error everywhere counts too."""
    control = torch.full((1, 40, 40), 0.01)
    single, several, broad = control.clone(), control.clone(), control * 2.1
    single[0, 0, :10], several[0, :1] = 1.0, 1.0
    check_control("single cells", single, control, 2)
    for wrong in (several, broad):
        fails(lambda: check_control("wrong", wrong, control, 2))
    # Weak effects are left to float32, but some have to be clear.
    plain = torch.rand((3, 3, 512, 512), generator=torch.Generator().manual_seed(1))
    alone = plain.clone()
    alone[:2, :, :64, :128] += 0.5
    alone[2, :, :64, :128] += 0.01
    assert check_effects("clear", plain, alone, alone) == {0: 1.0, 1: 1.0}
    for part in (0.0, 0.5, 1.5):
        changed = torch.cat((alone[:1], plain[1:2] + part * (alone[1:2] - plain[1:2]), alone[2:]))
        fails(lambda: check_effects("lost", plain, alone, changed))
        fails(lambda: check_effects("lost", plain, changed, alone))
    fails(lambda: check_effects("one", plain[1:], alone[1:], alone[1:]))
    # G2A-R14-07: 14 % in a cell alone and 9.7 % in the batch, then nothing alone.
    single, batch = plain.clone(), plain.clone()
    for part, size in ((single, 0.14), (batch, 0.097)):
        part[0, :, :64, :64] += 0.3 * scale_of(plain[0])
        part[0, :, 96:128, 96:128] += size * scale_of(plain[0])
    low, high, ratio = check_cells("intact", plain, single, plain, batch)
    assert abs(ratio - 0.097 / 0.14) < 0.01
    single[0, :, 96:128, 96:128] = plain[0, :, 96:128, 96:128]
    try:
        check_cells("lost", plain, single, plain, batch)
    except AssertionError as error:
        assert "of its effect on one side" in str(error), error
    else:
        raise AssertionError("A lost cell was accepted")
    # G2A-R13-02: the second image with a clear effect has it (16 %) in the batch only.
    weak, scale = alone.clone(), plain[1].square().mean().sqrt()
    weak[1:] = plain[1:]
    paired = weak.clone()
    weak[1, :, :64, :128] += 0.14 * scale
    paired[1, :, :64, :128] += 0.16 * scale
    try:
        check_effects("in the batch only", plain, weak, paired)
    except AssertionError as error:
        assert "alone is visible in 1 images" in str(error), error
    else:
        raise AssertionError("A single clear effect was accepted")


def test_generator_gpu_is_selected_first():
    """G2A-R10-02: in the acceptance script and in the reference runs, before anything is loaded.

    G2A-R11-04: "cuda" without an index is the GPU that is current at the start.
    """
    order = []

    class Stop(Exception):
        pass

    def loading(*unused, **options):
        order.append("load")
        raise Stop

    class Pipeline:
        from_pretrained = loading

    for module, extra, current, selected in (
        (gpu_conditioning, ["--device", "cuda:1", "--prompt-device", "cuda:0"], 0, "cuda:1"),
        (gpu_conditioning, ["--device", "cuda", "--prompt-device", "cuda:1"], 0, "cuda:0"),
        (gpu_conditioning, ["--device", "cuda", "--prompt-device", "cuda:0"], 1, "cuda:1"),
        (gpu_conditioning, ["--device", "cuda:0", "--prompt-device", "cuda"], 1, "cuda:0"),
        (gpu_conditioning, ["--device", "cuda", "--prompt-device", "cuda:0"], 0, None),
        (gpu_conditioning, ["--device", "cuda:1", "--prompt-device", "cuda"], 1, None),
        (forward, ["--device", "cuda:1", "--output", "o"], 0, "cuda:1"),
        (forward, ["--device", "cuda", "--output", "o"], 1, "cuda:1"),
    ):
        order.clear()
        before, sys.argv = sys.argv, ["script", "--base-model", "b", "--weights", "w", *extra]
        try:
            with (
                contextlib.redirect_stderr(io.StringIO()),
                patched(torch.cuda, "current_device", lambda current=current: current),
                patched(torch.cuda, "set_device", lambda device: order.append(str(device))),
                patched(scalesr.pipeline, "ScaleSR", Pipeline),
                patched(gpu_conditioning, "real_images", loading),
            ):
                module.main()
        except Stop:
            assert order == [selected, "load"], (extra, order)
        except SystemExit:
            assert selected is None and not order, f"refused {extra}"
        else:
            raise AssertionError("The stub was not used")
        finally:
            sys.argv = before
    with patched(torch.cuda, "set_device", loading):
        forward.select_device("cpu")


def test_real_images():
    with tempfile.TemporaryDirectory() as directory:
        directory, rows = Path(directory), []
        for number, count in enumerate((1, 3, 2, 0, 2)):
            pixels = np.random.default_rng(number).integers(0, 256, (128, 128, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(directory / f"{number}.png")
            items = (ITEMS * 2)[:count]
            rows.append({"id": str(number), "lq": str(directory / f"{number}.png"), "instances": items})
        (directory / "m.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        pixels, instances = real_images(directory / "m.jsonl", "cpu", 2)
        assert pixels.shape == (2, 3, 512, 512) and [len(items) for items in instances] == [3, 2]
        fails(lambda: real_images(directory / "m.jsonl", "cpu", 8))
