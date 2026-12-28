import contextlib
import copy
import functools
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import weakref
from pathlib import Path
from types import SimpleNamespace

import gpu_ocr
import gpu_training
import numpy as np
import torch
from accelerate.state import GradientState
from checks import (
    check_options,
    compare_reload,
    in_float32,
    round_frequencies,
    share_left,
    snapshot,
)
from forward import fixed_pixels
from omegaconf import OmegaConf
from PIL import Image
from recording import check_interventions, check_progress, read_log
from safetensors.torch import load_file, save_file
from test_conditioning import bind_becomes_all, patched, raises, with_gradients_only
from test_data import write_dataset
from tiny import DENSE, ROOT, ITEMS, build, polygon, training_config
from tiny_training import run, small_networks, small_recognizer

import scalesr.trainer
from scalesr import experiment as experiment_module
from scalesr.config import load_config
from scalesr.data.satext import SATextDataset, ids_sha256
from scalesr.experiment import OPERATIONAL, check_resume, experiment, flatten, input_contents
from scalesr.fingerprint import file_sha256
from scalesr.losses.ocr import Gate, OCRLoss
from scalesr.models import slr as slr_module
from scalesr.models.backbone import load_base, load_model, prompt_modules, prompt_prefix_cache
from scalesr.models.training import initialise_weights, predict, training_model
from scalesr.models.weights import load_weights, read_config

DIRECTORY = tempfile.TemporaryDirectory()


@functools.lru_cache(maxsize=1)
def files():
    (Path(DIRECTORY.name) / "data").mkdir()
    write_dataset(Path(DIRECTORY.name) / "data")
    (Path(DIRECTORY.name) / "many").mkdir()
    write_dataset(Path(DIRECTORY.name) / "many", 17)
    for name in ("recognizer", "convnext", "dino"):
        (Path(DIRECTORY.name) / f"{name}.pt").write_bytes(name.encode())
    (Path(DIRECTORY.name) / "large").mkdir()
    for path in (Path(DIRECTORY.name) / "data/images").iterdir():
        with Image.open(path) as image:
            image.resize((900, 800)).save(Path(DIRECTORY.name) / "large" / path.name)
    return build(DIRECTORY.name)


def cell(name, ocr=0.0, kind="satext", steps=2, **text):
    base, weights = files()
    config = training_config(base, **text)
    data = Path(DIRECTORY.name) / "data"
    config.paths.train_data = str(data if kind == "satext" else data.parent / "large")
    config.paths.output_dir = str(Path(DIRECTORY.name) / name)
    config.data.kind = kind
    config.data.exclude_ids = str(data / "exclude.txt") if kind == "satext" else None
    config.data.batch_size = 2 if kind == "satext" else 1
    config.data.num_workers = 0
    config.data.pin_memory = False
    config.loss.ocr.ce = config.loss.ocr.feat = ocr
    config.loss.ocr.require_gt_readable = False
    config.loss.ocr.checkpoint = str(Path(DIRECTORY.name) / "recognizer.pt")
    config.paths.convnextv2_weights = str(Path(DIRECTORY.name) / "convnext.pt")
    config.paths.dinov3_weights = str(Path(DIRECTORY.name) / "dino.pt")
    config.train.init_weights = str(weights)
    config.train.max_steps = config.train.save_every = steps
    config.train.gradient_accumulation_steps = 2
    config.train.warmup_steps = 0
    return config


def saved(config, step=2):
    return Path(config.paths.output_dir) / f"weights/ema-step-{step:04d}.safetensors"


def check_cell(config):
    record = run(config)
    check_interventions(config, record)
    check_progress(config, record)
    model, steps = record.model, read_log(config)
    assert len(steps) == config.train.max_steps
    assert all(math.isfinite(value) for step in steps for value in step.values())
    start, state = load_file(files()[1]), load_file(saved(config))
    changed = [key for key in state if not torch.equal(start[key], state[key])]
    assert len(changed) > 0.95 * len(state), f"{len(changed)} of {len(state)} tensors trained"
    base = model.get_base_model()
    names = {id(p) for module in prompt_modules(base) for p in module.parameters()}
    fresh = dict(load_base(files()[0]).named_parameters())
    check_modes(model)
    for name, parameter in base.named_parameters():
        if id(parameter) in names:
            assert not parameter.requires_grad and parameter.grad is None
            if config.text.mode == "none":
                assert parameter.numel() == 0
            else:
                assert torch.equal(parameter, fresh[name])
    return steps


def check_modes(model):
    """G2A-04: the understanding branch is in eval, what is trained is in train mode."""
    base = model.get_base_model()
    assert not any(module.training for module in prompt_modules(base))
    assert not any(layer.self_attn.training for layer in base.language_model.model.layers)
    assert base.slr.training and base.ves.training
    trained = [name for name, p in model.named_parameters() if p.requires_grad and "lora_" in name]
    assert trained and all(
        model.get_submodule(name.split(".lora_")[0]).training for name in trained
    )


def test_modes_with_dropout():
    """Dropout of the frozen branch stays off and that of the LoRA stays on."""
    config = cell("modes", mode="branch")
    config.model.lora.dropout = 0.5
    model, _ = training_model(config)
    check_modes(model)
    dropouts = [m for name, m in model.named_modules() if name.endswith("lora_dropout.default")]
    assert dropouts and all(module.training for module in dropouts)


def test_cells_without_text():
    steps = check_cell(cell("a0l0"))
    assert all(step["ivpm"] == 0 and "ocr_count" not in step for step in steps)
    steps = check_cell(cell("a0l1", ocr=0.1))
    assert all(step["ocr_eligible"] >= step["ocr_count"] and "ocr_ce" in step for step in steps)
    assert any(step["ocr_count"] > 0 and step["ocr_feat"] > 0 for step in steps)


def test_cells_with_text():
    check_cell(cell("a1l0", mode="branch", visibility="bind", prompt_dropout=0.2))
    check_cell(cell("a1p", mode="branch", visibility="bind", position=True))
    check_cell(cell("seq", mode="global_seq", slot="user", instance_dropout=0.3))
    check_cell(cell("asl0", mode="global_seq", slot="user", prompt_dropout=0.2))
    config = cell("asl1", ocr=0.1, mode="global_seq", slot="user", prompt_dropout=0.2)
    steps = check_cell(config)
    assert any(step["ocr_count"] > 0 and step["ocr_ce"] > 0 and step["ocr_feat"] > 0 for step in steps)


def test_sentences_in_one_micro_batch():
    """asl0: prompts of different lengths train together, and a dropped one is the released prompt."""
    config = cell("sentences", mode="global_seq", slot="user", prompt_dropout=0.2, steps=4)
    record = run(config, keep=True)
    check_interventions(config, record)
    base = record.model.get_base_model()
    conditioner, ids = base.conditioner, torch.tensor([base.conditioner.base_ids])
    length, seen = ids.shape[1], set()
    for lq, hq, instances in record.batches:
        described = [conditioner.describe(items, (16, 16))[1] for items in instances]
        sizes = [len(tokens[0]) if tokens else length for tokens in described]
        if len(set(sizes)) == 1:
            continue
        seen.add("dropped" if length in sizes else "lengths")
        cache = prompt_prefix_cache(base, ids.expand(len(sizes), -1))
        layers, visible, temporal = conditioner(base, instances, cache, length, (16, 16))
        for n, size in enumerate(sizes):
            assert visible[n, :, :size].all() and not visible[n, :, size:].any()
            assert (temporal[n] == size).all()
            if size == length:
                for pair, released in zip(layers, cache):
                    for actual, value in zip(pair, released):
                        assert torch.equal(actual[n, :, :length], value[n])
    assert seen == {"dropped", "lengths"}, seen


def test_hfaid_still_trains():
    steps = check_cell(cell("hfaid", kind="hfaid"))
    assert any(step["ivpm"] > 0 for step in steps)


def test_hfaid_from_scratch():
    """G2A-R2-04: three steps from zero LoRA, as in the GPU smoke, count as trained."""
    config = cell("scratch", kind="hfaid", steps=3)
    config.train.init_weights = None
    config.train.warmup_steps = 1
    record = run(config)
    check_interventions(config, record)
    check_progress(config, record)
    weights = saved(config, 3)
    state = load_file(weights)
    save_file({k: v * 0 if "lora_B" in k else v for k, v in state.items()}, weights)
    fails(lambda: check_progress(config, record), "lora.* was not updated")


def test_satext_from_scratch():
    """G2A-R4-06: one view per image has no IVPM term, with or without initial weights."""
    config = cell("scratch_a1", ocr=0.1, mode="branch", visibility="bind")
    config.train.init_weights = None
    record = run(config)
    check_interventions(config, record)
    check_progress(config, record)


@contextlib.contextmanager
def faulty(**patches):
    original = {name: getattr(scalesr.trainer, name) for name in patches}
    try:
        for name, value in patches.items():
            setattr(scalesr.trainer, name, value)
        yield
    finally:
        for name, value in original.items():
            setattr(scalesr.trainer, name, value)


def fails(check, message):
    try:
        check()
    except AssertionError as error:
        assert message in str(error), error
        return
    raise AssertionError(f"Accepted: {message}")


def test_smoke_detects_missing_interventions():
    """G2A-R2-05: text dropped before the forward, OCR terms logged but not optimised."""
    losses, predict_step = scalesr.trainer.generator_losses, scalesr.trainer.predict

    def dropped(batch, *unused):
        return [[] for _ in batch]

    def unread(model, ids, lq, hq, instances=None):
        return predict_step(model, ids, lq, hq)

    def ignored(*args):
        _, items = losses(*args)
        return sum(value for name, value in items.items() if "ocr" not in name), items

    def detached(*args):
        total, items = losses(*args)
        ocr = sum(value for name, value in items.items() if "ocr" in name)
        return total - ocr + ocr.detach(), items

    class OneSided(scalesr.trainer.OCRLoss):
        """The reviewer's fault: both terms detached on micro-batches that do not synchronise."""

        def __call__(self, *args):
            items, counts = super().__call__(*args)
            if not GradientState().sync_gradients:
                items = {name: value.detach() for name, value in items.items()}
            return items, counts

    def without(name):
        def missing(*args):
            total, items = losses(*args)
            return total - items[name] + items[name].detach(), items

        return {"generator_losses": missing}

    cases = (
        (without("ocr_ce"), "total misses an OCR term"),
        (without("ocr_feat"), "total misses an OCR term"),
        ({"drop_instances": dropped, "generator_losses": ignored}, "no text key"),
        ({"drop_instances": dropped}, "no text key"),
        ({"predict": unread}, "no text key"),
        ({"generator_losses": ignored}, "misses a logged term"),
        ({"generator_losses": detached}, "total misses an OCR term"),
        ({"OCRLoss": OneSided}, "a supervised OCR term has no gradient"),
    )
    for number, (patches, message) in enumerate(cases):
        config = cell(f"fault{number}", ocr=0.1, steps=1, mode="branch", visibility="bind")
        with faulty(**patches):
            record = run(config)
        fails(lambda: check_interventions(config, record), message)

    # asl1: a sentence and the OCR loss in one cell, and the loss of either is noticed.
    for number, (patches, message) in enumerate(
        (
            ({"drop_instances": dropped}, "no text key"),
            ({"predict": unread}, "no text key"),
            (without("ocr_ce"), "total misses an OCR term"),
            (without("ocr_feat"), "total misses an OCR term"),
            ({"OCRLoss": OneSided}, "a supervised OCR term has no gradient"),
        )
    ):
        config = cell(f"sentence_fault{number}", ocr=0.1, steps=1, mode="global_seq", slot="user")
        with faulty(**patches):
            record = run(config)
        fails(lambda: check_interventions(config, record), message)

    # With the released recognizer one term gives a few percent of the OCR gradient.
    for name, small in (("ocr_feat", "feat"), ("ocr_ce", "ce")):
        config = cell(f"small_{small}", ocr=0.1, steps=1, mode="branch", visibility="bind")
        config.loss.ocr[small] = 0.002
        with faulty(**without(name)):
            record = run(config)
        fails(lambda: check_interventions(config, record), "total misses an OCR term")


def first_gradient(config):
    config.train.max_grad_norm = 1e9
    step = run(config, keep=True).steps[0]
    return torch.cat([step[name].flatten() for name in sorted(step)])


def test_each_ocr_term_reaches_the_optimizer():
    """G2A-R3-04: the same first step with no OCR term, with each alone and with both."""
    gradients = {}
    for ce, feat in ((0.0, 0.0), (0.1, 0.0), (0.0, 0.1), (0.1, 0.1)):
        config = cell(f"terms{ce}{feat}", steps=1, mode="branch", visibility="bind")
        config.loss.ocr.ce, config.loss.ocr.feat = ce, feat
        gradients[ce > 0, feat > 0] = first_gradient(config)
    none = gradients.pop((False, False))
    effect = {name: gradient - none for name, gradient in gradients.items()}
    ce, feat, both = effect[True, False], effect[False, True], effect[True, True]
    error = (both - ce - feat).norm()
    print(f"gradient of ce {ce.norm():.3g}, feat {feat.norm():.3g}, both {both.norm():.3g}, error {error:.3g}")
    assert error < 0.2 * min(ce.norm(), feat.norm())


def ignored_text(attention, prefix, visible, temporal):
    """The reviewer's fault: attention drops the instance columns."""
    if visible is not None:
        prefix, visible = [tensor[:, :, :374] for tensor in prefix], None
    return prefix, visible, temporal


def conditioning_effect():
    """Relative change of the first gradient when only the text is switched off."""
    gradients = []
    for number, dropout in enumerate((0.0, 1.0)):
        config = cell(f"paired{number}", ocr=0.1, steps=1, mode="branch", visibility="bind")
        config.text.prompt_dropout = dropout
        config.paths.output_dir = tempfile.mkdtemp(dir=DIRECTORY.name)
        gradients.append(first_gradient(config))
    return ((gradients[0] - gradients[1]).norm() / gradients[1].norm()).item()


def test_text_reaches_the_optimizer():
    """G2A-R3-03: paired steps, and the fault that the entrance of the backbone cannot show."""
    effect = conditioning_effect()
    print(f"relative effect of the text on the first gradient: {effect:.3g}")
    assert effect > 1e-3
    with patched(slr_module, "window_attention", with_gradients_only(ignored_text)):
        assert conditioning_effect() == 0
        config = cell("bypass", ocr=0.1, mode="branch", visibility="bind")
        record = run(config)
        assert any(entry["keys"] for entry in record.forwards)
        fails(lambda: check_interventions(config, record), "attention did not use the text keys")


def test_dropout_in_the_trainer():
    """Dropout thins out the conditioning only; it and the OCR cap are drawn anew at every step."""
    words = ("ONE", "two", "Three", "4")
    folder = Path(DIRECTORY.name) / "words"
    folder.mkdir()
    write_dataset(folder, 16, words)
    # G2T-ASL1-R1-03: with either form of the text.
    check_dropout(folder, words, mode="branch", visibility="bind")
    check_dropout(folder, words, mode="global_seq", slot="user")


def check_dropout(folder, words, **text):
    config = cell(f"dropout_{text['mode']}", ocr=0.1, steps=4, **text)
    config.paths.train_data = str(folder)
    config.data.exclude_ids = None
    config.text.prompt_dropout, config.text.instance_dropout = 0.2, 0.5
    config.loss.ocr.max_instances = 1
    drawn, limit = [], scalesr.trainer.OCRLoss.limit

    def spied(self, polygons, rng):
        drawn.append(limit(self, polygons, rng))
        return drawn[-1]

    with patched(scalesr.trainer.OCRLoss, "limit", spied):
        record = run(config, keep=True)
    check_interventions(config, record)
    assert len(record.batches) == len(record.supervised) == len(drawn) == 8
    given = [[[i["text"] for i in items] for items in batch[2]] for batch in record.batches]
    full = [[[i["text"] for i in items] for items in batch] for batch in record.supervised]
    assert all(items == list(words) for batch in full for items in batch)
    assert all(text in words for batch in given for items in batch for text in items)
    # An image without a prompt is supervised like any other: one instance each, by both terms.
    assert any(not items for batch in given for items in batch)
    for entry in record.micro:
        assert entry["ocr"][0]["ocr_count"] == 2 and entry["ocr"][0]["connected"] == ["ocr_ce", "ocr_feat"]
    kept = sum(len(items) for batch in given for items in batch)
    assert 0 < kept < 0.7 * 4 * 16, kept
    # The first instance of the first image: with the same draw at every step always the same fate.
    assert len({"ONE" in batch[0] for batch in given}) == 2
    assert len({numbers[0] for numbers in drawn}) > 1


def test_images_keep_their_annotations():
    """G2A-R6-04: what enters the backbone, and the OCR loss, against the annotation file by id."""
    folder = Path(DIRECTORY.name) / "unique"
    folder.mkdir()
    write_dataset(folder, 16)
    counts = (3, 0, 2, 4, 1, 3, 0, 2, 4, 1, 1, 4, 2, 0, 3, 4)
    records = {}
    for number, count in enumerate(counts):
        items = []
        for n in range(count):
            x, y = 10 + 20 * number, 20 + 110 * n + 2 * number
            items.append({"text": f"w{number}n{n}", "polygon": polygon(x, y, x + 100, y + 40 + n)})
        records[f"im_{number}"] = {"0": {"text_instances": items}}
    (folder / "restoration_dataset.json").write_text(json.dumps(records))
    config = cell("pairs", ocr=0.1, steps=4, mode="branch", visibility="bind")
    config.paths.train_data, config.data.exclude_ids = str(folder), None
    record = run(config, keep=True)
    check_interventions(config, record)
    images = {}
    for name in records:
        with Image.open(folder / f"images/{name}.jpg") as stored:
            pixels = np.array(stored.convert("RGB"), dtype=np.float32)
        images[name] = torch.from_numpy(pixels).permute(2, 0, 1) / 127.5 - 1

    def annotation(items):
        return [(i["text"], np.asarray(i["polygon"], dtype=np.float32).tolist()) for i in items]

    seen, uneven = [], 0
    assert len(record.given) == len(record.supervised) == 8
    for (target, instances), supervised in zip(record.given, record.supervised):
        assert len(target) == len(instances) == len(supervised) == 2
        for image, *lists in zip(target, instances, supervised):
            name = next(name for name, pixels in images.items() if torch.equal(pixels, image.float()))
            wanted = annotation(records[name]["0"]["text_instances"])
            assert [annotation(items) for items in lists] == [wanted, wanted], name
            seen.append(name)
        uneven += len(instances[0]) < len(instances[1])
    assert sorted(seen) == sorted(records) and uneven > 0


def test_trainer_verifies_the_split():
    """G2A-R5-02: data.exclude_ids_sha256 reaches the dataset; without it the log says so."""
    config = cell("verified", steps=1)
    run(config)
    log = (Path(config.paths.output_dir) / "train.log").read_text()
    assert log.count("the split was not verified") == 1
    ids = Path(config.data.exclude_ids).read_text().split()
    config = cell("verified2", steps=1)
    config.data.exclude_ids_sha256 = ids_sha256(ids)
    run(config)
    assert "not verified" not in (Path(config.paths.output_dir) / "train.log").read_text()
    config = cell("verified3", steps=1)
    config.data.exclude_ids_sha256 = ids_sha256([*ids, "im_1"])
    raises(lambda: run(config), "is not the list of data.exclude_ids_sha256")


def test_smoke_detects_lost_binding():
    """G2A-R4-02: bind trained as all, in every layer or in the last one only."""

    def last_layer(attention, prefix, visible, temporal):
        if attention.layer_idx == 0:
            return prefix, visible, temporal
        return bind_becomes_all(attention, prefix, visible, temporal)

    for number, change in enumerate((bind_becomes_all, last_layer)):
        config = cell(f"unbound{number}", ocr=0.1, steps=1, mode="branch", visibility="bind")
        with patched(slr_module, "window_attention", with_gradients_only(change)):
            record = run(config)
        fails(lambda: check_interventions(config, record), "outside its region")
    for visibility in ("all", "focus"):
        config = cell(f"visible_{visibility}", steps=1, mode="branch", visibility=visibility)
        check_interventions(config, run(config))


def test_updates_are_required():
    """G2A-R3-05: gradients without a learning rate are not training."""
    config = cell("frozen")

    def stopped(optimizer, *unused):
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.0)

    with faulty(scheduler=stopped):
        record = run(config)
    assert all(norm > 0 for norm in record.norms)
    fails(lambda: check_progress(config, record), "learning rate")

    # G2A-R4-05: VES neither loaded nor trained.
    config = cell("fresh_ves")
    config.train.ves_lr_scale = 1e-30
    load = scalesr.trainer.initialise_weights

    def without_ves(model, config):
        ves = model.get_base_model().ves
        fresh = {name: value.clone() for name, value in ves.state_dict().items()}
        load(model, config)
        ves.load_state_dict(fresh)

    with faulty(initialise_weights=without_ves):
        record = run(config)
    fails(lambda: check_progress(config, record), "training did not start from")
    config = cell("still_ves")
    config.train.ves_lr_scale = 1e-30
    config.train.weight_decay = 0.0
    record = run(config)
    fails(lambda: check_progress(config, record), "ves.* was not updated")


def test_smoke_keeps_one_model():
    """G2A-R3-01: the whole GPU smoke on the miniature; no earlier backbone survives a load."""
    small_networks()
    loaded, names = [], ("training_model", "load_model")
    original = {name: getattr(gpu_training, name) for name in names}
    trainer_model, split = scalesr.trainer.training_model, gpu_training.check_split

    def watched(load):
        def wrapper(*args):
            alive = sum(reference() is not None for reference in loaded)
            assert not alive, f"{alive} earlier models are still in memory"
            model, ids = load(*args)
            loaded.append(weakref.ref(getattr(model, "get_base_model", lambda: model)()))
            return model, ids

        return wrapper

    try:
        for name, load in original.items():
            setattr(gpu_training, name, watched(load))
        scalesr.trainer.training_model = watched(trainer_model)
        digests = []
        gpu_training.check_split = lambda dataset, digest: digests.append(digest)
        for name, text in (("smoke1", {"mode": "branch", "visibility": "bind"}), ("smoke0", {})):
            loaded.clear()
            gpu_training.smoke(cell(name, ocr=0.1, prompt_device="cpu", **text), "cpu")
            assert len(loaded) == 4
        # The smokes of phase 2 keep the weights, but not the states that only a resume needs.
        config = cell("smoke_partial", ocr=0.1, prompt_device="cpu", mode="branch", visibility="bind")
        config.loss.ocr.gate, config.text.instance_dropout = "hinted", 0.4
        config.data.exclude_ids_sha256 = ids_sha256(["im_0"])
        loaded.clear()
        gpu_training.smoke(config, "cpu", resumable=False)
        for folder, light in (("smoke1", False), ("smoke_partial", True)):
            state = Path(DIRECTORY.name) / folder / "state/step-0002"
            names = {"complete", "model.safetensors", "rank-0.pt"}
            names |= set() if light else {"training.pt", "discriminator.safetensors"}
            assert {path.name for path in state.iterdir()} == names
        assert digests == [None, None, config.data.exclude_ids_sha256]
    finally:
        for name, load in original.items():
            setattr(gpu_training, name, load)
        scalesr.trainer.training_model = trainer_model
        gpu_training.check_split = split


def outputs(call, text=True):
    result = {"plain": call(None)}
    if text:
        result["text"] = call([DENSE, DENSE[:6]])
    return result


def reloaded(config, weights):
    """The arguments of compare_reload for saved weights of the miniature model."""
    pixels = fixed_pixels(512, 512, 2)
    text = config.text.mode != "none"
    trained, ids = training_model(config)
    load_weights(weights, trained, trained.get_base_model().ves)

    def forward(instances):
        with torch.no_grad():
            return predict(trained, ids, pixels, pixels, instances)[0]

    genuine = outputs(forward, text)
    with trained.disable_adapter():
        untrained = {"plain": forward(None)}
    exact = [in_float32(trained, ids, pixels, [DENSE, DENSE[:6]])] if text else None
    # The cached prompt was encoded with the exact frequencies, so build the model again.
    trained, ids = training_model(config)
    load_weights(weights, trained, trained.get_base_model().ves)
    round_frequencies(trained.get_base_model())
    rounded = outputs(forward, text)
    model, ids = load_model(config.paths.base_model, weights, "cpu")
    def inference(instances):
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
            return model(
                pixel_values=pixels.to(torch.bfloat16),
                input_ids=ids.expand(2, -1),
                observation=pixels,
                instances=instances,
            ).float()

    result = outputs(inference, text)
    if text:
        exact.append(in_float32(model, ids, pixels, [DENSE, DENSE[:6]]))
        assert model.prompt_cache[0][0].dtype == torch.float32
    return genuine, result, rounded, untrained, exact


def test_resume_and_reload():
    config = cell("a1l1", ocr=0.1, mode="branch", visibility="bind", prompt_device="cpu")
    check_cell(config)
    config.train.max_steps = 3
    run(config, resume=True)
    assert [step["step"] for step in read_log(config)][-1] == 3
    weights = saved(config, 3)
    stored = read_config(weights)
    assert stored["text"]["visibility"] == "bind" and "prompt_device" not in stored["text"]
    assert stored["experiment"]["loss.ocr.ce"] == 0.1

    # G2A-R2-07: options changed at inference only, too small in effect for the comparison below.
    conditioner = snapshot(training_model(config)[0].get_base_model().conditioner)
    check_options(load_model(config.paths.base_model, weights, "cpu")[0], config, conditioner)
    for wrong in ({"slot": "user"}, {"position": True}, {"visibility": "focus"}, {"dilate": 1}):
        model, _ = load_model(config.paths.base_model, weights, "cpu", wrong)
        fails(lambda: check_options(model, config, conditioner), "options differ")

    genuine, inference, rounded, untrained, exact = reloaded(config, weights)
    compare_reload(genuine, inference, rounded, untrained, exact)
    # G2A-05: conditioning that is lost, or not that of the instances, has to fail.
    lost = {**inference, "text": inference["plain"]}
    config.text.slot = "user"
    config.text.visibility = "focus"
    altered = reloaded(config, weights)[4][0]
    none = {**exact[1], "text": exact[1]["plain"]}
    for wrong, precise in (
        (lost, exact),  # in bfloat16 only
        (inference, [exact[0], none]),  # in float32 only
        (inference, [exact[0], altered]),
        (untrained, exact),
    ):
        try:
            compare_reload(genuine, {"text": wrong["plain"], **wrong}, rounded, untrained, precise)
        except AssertionError:
            continue
        raise AssertionError("compare_reload accepts a wrong model")


def test_reload_share_and_rounding():
    """10 steps gave shares of 0.74 and 0.78 for correct models: rounding noise in the reference."""
    generator = torch.Generator().manual_seed(14)

    def noise(size):
        return size * torch.randn((3, 512, 512), generator=generator)

    def results(left, size):
        """Outputs without and with text, as on the released model: rounding 0.0066, effect 0.0224."""
        return {"plain": plain + noise(size), "text": plain + left * effect + noise(size)}

    def compare(left, exactly):
        genuine, inference, rounded = results(1, 0.0066), results(left, 0.0066), results(1, 0.0066)
        exact = results(1, 0), results(exactly, 1e-5)
        compare_reload(genuine, inference, rounded, {"plain": plain + noise(0.3)}, exact)
        return share_left(genuine, inference)

    plain, effect = noise(0.5), noise(0.0224)
    assert 0.8 < compare(1, 1) < 0.9  # not 1, although nothing is lost
    for left, exactly, message in (
        (1, 0.9, "lost or altered after reloading: 0.9"),
        (1, 1.1, "lost or altered after reloading: 1.1"),
        (0.4, 1, "lost in bfloat16"),
    ):
        fails(lambda: compare(left, exactly), message)


def test_smoke_loads_the_ema_weights():
    """G2T-ASL0-02: another checkpoint of the run, whose text acts alike, on either side."""
    small_networks()
    config = cell("identity", mode="global_seq", slot="user", prompt_dropout=0.2, prompt_device="cpu")
    run(config)
    gpu_training.compare(config, "cpu")
    trained = Path(config.paths.output_dir) / "state/step-0002/model.safetensors"
    model, weights = gpu_training.load_model, gpu_training.load_weights

    def of_trained(base, path, *args):
        return model(base, trained, *args)

    def without(base, path, *args):
        with patched(gpu_training.backbone, "load_weights", lambda *unused: None):
            return model(base, path, *args)

    # G2T-ASL0-R2-01: the loader that load_model would have used is the one that is checked.
    with patched(gpu_training.backbone, "load_weights", lambda *unused: None):
        fails(lambda: gpu_training.compare(config, "cpu"), "loaded tensors are not those of")

    for name, fault, message in (
        ("load_model", of_trained, "loaded tensors are not those of"),
        ("load_model", without, "loaded 2 times"),
        ("load_weights", lambda path, *args: weights(trained, *args), "loaded tensors are not those of"),
    ):
        with patched(gpu_training, name, fault):
            fails(lambda: gpu_training.compare(config, "cpu"), message)


def test_gradient_depends_on_the_words():
    """G2T-ASL0-03: another word of as many tokens in the sentence changes the LoRA gradient.

    Also that of the OCR loss alone, which is given the same word every time (G2T-ASL1-R1-04).
    """
    config = cell("words", ocr=0.1, mode="global_seq", slot="user")
    model, ids = training_model(config)
    ocr = OCRLoss(config.loss.ocr, small_recognizer(None, "cpu"))
    pixels = fixed_pixels(512, 512)
    conditioner = model.get_base_model().conditioner
    direction = torch.randn(pixels.shape, generator=torch.Generator().manual_seed(15))

    def gradient(text, supervised):
        items = [{**ITEMS[0], "text": text}]
        model.zero_grad()
        prediction = predict(model, ids, pixels, pixels, [items])[0]
        if supervised:
            sum(ocr(prediction, pixels, [ITEMS[:1]], None)[0].values()).backward()
        else:
            (prediction * direction).mean().backward()
        grads = [p.grad.float().flatten() for n, p in model.named_parameters() if "lora_" in n]
        return len(conditioner.global_tokens(items)), torch.cat(grads)

    for supervised in (False, True):
        results = [gradient(text, supervised) for text in ("3", "3", "4")]
        (length, first), (same, again), (other, second) = results
        assert length == same == other > ids.shape[1] and torch.equal(first, again)
        change = ((second - first).norm() / first.norm()).item()
        print(f"the words change the gradient by {change:.2g}, OCR loss alone: {supervised}")
        assert change > 1e-4, f"the words change the gradient by {change:.2g}"


def test_reload_without_text():
    config = cell("a0l0reload")
    compare_reload(*reloaded(config, files()[1]))


def refused(config, *names):
    """Whether --resume is refused, naming these keys, without touching the run."""
    folder = Path(config.paths.output_dir)
    before = {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    try:
        run(config, resume=True)
    except ValueError as error:
        assert "another configuration" in str(error), error
        assert all(f"{name}: " in str(error) for name in names), error
    else:
        return False
    assert before == {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    return True


def test_resume_refuses_another_experiment():
    """G2A-R4-01, G2A-R4-04 and earlier: the triggers of the reviews, through the trainer."""
    config = cell("experiment", steps=1, ocr=0.1, mode="branch", visibility="bind")
    config.train.init_weights = None
    OmegaConf.update(config, "loss.ocr.ce", "${loss.adversarial}")
    run(config)
    folder = Path(config.paths.output_dir)
    original = (folder / "config.yaml").read_text()
    assert read_config(saved(config, 1))["experiment"]["loss.ocr.ce"] == 0.575
    for name, value in (
        ("train.init_weights", str(files()[1])),
        ("train.seed", 124),
        ("loss.adversarial", 0.0),
        ("paths.convnextv2_weights", None),
    ):
        wrong = copy.deepcopy(config)
        OmegaConf.update(wrong, name, value)
        assert refused(wrong, name), f"Resumed with another {name}"

    # The same configuration with another objective: a tree in which one source file differs.
    tree = folder / "tree"
    shutil.copytree(ROOT / "scalesr", tree / "scalesr", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "train.py", tree)
    with patched(experiment_module, "ROOT", tree):
        assert experiment_module.code_sha256() == read_config(saved(config, 1))["experiment"]["code"]
        with open(tree / "scalesr/losses/ocr.py", "a") as handle:
            handle.write("\nIMAGES = 1\n")
        assert refused(config, "code"), "Resumed with other training code"

    # Everything operational at once, and inputs stored elsewhere.
    moved = folder / "moved"
    moved.mkdir()
    for name in ("paths.dinov3_weights", "loss.ocr.checkpoint", "data.degradation", "data.exclude_ids"):
        copied = shutil.copy(OmegaConf.select(config, name), moved)
        OmegaConf.update(config, name, str(copied))
    config.paths.base_model = str(shutil.copytree(config.paths.base_model, moved / "base"))
    config.paths.train_data = str(shutil.copytree(config.paths.train_data, moved / "data"))
    config.paths.output_dir = str(shutil.copytree(folder, Path(DIRECTORY.name) / "elsewhere"))
    config.loss.ocr.ce = 0.575
    config.text.prompt_device = "cpu"
    config.data.num_workers, config.data.pin_memory = 1, False
    config.data.persistent_workers = False
    config.train.max_steps, config.train.save_every = 2, 1
    config.train.distributed_timeout_seconds = 60
    run(config, resume=True)
    output = Path(config.paths.output_dir)
    assert (output / "config.yaml").read_text() == original
    assert OmegaConf.load(output / "config.resume-1.yaml").train.max_steps == 2
    assert [step["step"] for step in read_log(config)] == [1, 2]


def test_dotted_keys_cannot_hide_a_change():
    """G2A-R5-01: both triggers, through load_config and through the identity itself."""
    base = OmegaConf.to_container(cell("dotted", steps=1, mode="branch"), resolve=True)
    path = Path(DIRECTORY.name) / "dotted.yaml"
    OmegaConf.save(base, path)
    config = load_config(path, ["train.seed=124", "text.position=true"])
    dataset = scalesr.trainer.training_dataset(config)
    stored = {"experiment": experiment(config, dataset)}
    for name, value in (("train.seed", 124), ("text.position", True)):
        moved = {**base, name: value}
        path.write_text(json.dumps(moved))
        raises(lambda: load_config(path), "keys with a dot")
        raises(lambda: experiment(OmegaConf.create(moved), dataset), "two values")
        section, option = name.split(".")
        others = {"train.seed=124", "text.position=true"} - {f"{name}={json.dumps(value)}"}
        OmegaConf.save(base, path)
        wrong = load_config(path, sorted(others))
        assert wrong[section][option] != value
        raises(lambda: check_resume(path, stored, experiment(wrong, dataset)), name)
    raises(lambda: experiment(OmegaConf.create({**base, "code": "x"}), dataset), "two values")


def test_smoke_overrides_come_last():
    """G2A-R5-06: a node without the default files; only the final configuration is validated."""
    here = cell("relocated", kind="hfaid")
    paths = {name: here.paths[name] for name in ("base_model", "convnextv2_weights", "dinov3_weights")}
    given = [f"paths.{name}={value}" for name, value in paths.items()]
    given.append(f"data.degradation={ROOT}/configs/degradation.yaml")
    folder, read = Path(DIRECTORY.name) / "large", OmegaConf.load

    def absent(path):
        """The shipped configurations with default files that do not exist on this node."""
        loaded = read(path)
        for name in loaded.paths:
            loaded.paths[name] = f"/not/on/this/node/{name}"
        return loaded

    with patched(OmegaConf, "load", absent):
        for arguments in (
            {"hfaid_data": folder, "extra": given},
            {"extra": [*given, f"paths.train_data={folder}", "train.max_steps=4", "data.num_workers=7"]},
        ):
            config = gpu_training.smoke_config("hfaid", Path(DIRECTORY.name) / "smoke", **arguments)
            assert {name: config.paths[name] for name in paths} == paths
            assert config.paths.train_data == str(folder) and config.data.kind == "hfaid"
        assert (config.train.max_steps, config.data.num_workers) == (4, 7)
        raises(
            lambda: gpu_training.smoke_config(
                "hfaid", "x", hfaid_data=folder, extra=[*given, "train.max_steps=1"]
            ),
            "two steps",
        )


def test_smoke_overrides_keep_the_cell():
    """G2A-R7-02: a run that is not the named cell any more must not be reported as that cell."""
    here = cell("operational")
    given = [f"paths.{name}={here.paths[name]}" for name in here.paths if name != "output_dir"]
    given += [f"train.init_weights={files()[1]}", f"loss.ocr.checkpoint={here.loss.ocr.checkpoint}"]
    given += [f"data.exclude_ids={here.data.exclude_ids}"]
    given += [f"data.degradation={ROOT}/configs/degradation.yaml"]

    def configure(name, *extra, prompt_device=None):
        extra = [f"{ROOT}/{e}" if e.startswith("configs") else e for e in (*given, *extra)]
        return gpu_training.smoke_config(name, "smoke_out", 3, prompt_device, None, extra)

    # G2T-ASL0-01: the released weights, wherever they are stored; here the miniature stands for them.
    moved, other = (Path(DIRECTORY.name) / f"{name}.safetensors" for name in ("moved", "other"))
    shutil.copy(files()[1], moved)
    save_file({k: v + 1 for k, v in load_file(files()[1]).items()}, other)
    released = "f99dcd6323767eb1deecfab031f2f58a4428a863aa201fdde9c6d9e17ef7c154"
    assert gpu_training.RELEASED == released
    released = patched(gpu_training, "RELEASED", file_sha256(files()[1]))
    # G2T-ASL1-R1-02: the same for the recognizer of the cells with OCR loss.
    checkpoint = "bb5792a68e367476abca029cbf8699abc805f3d3dc7e57aae45c8ec4f7b7cd00"
    assert gpu_training.RECOGNIZER == checkpoint
    checkpoint = Path(here.loss.ocr.checkpoint)
    copied, changed = (Path(DIRECTORY.name) / f"{name}_recognizer.pt" for name in ("copied", "changed"))
    shutil.copy(checkpoint, copied)
    changed.write_bytes(checkpoint.read_bytes() + b"x")
    recognizer = patched(gpu_training, "RECOGNIZER", file_sha256(checkpoint))
    partial = ("partial_all_ocr", "partial_random_gate", "partial_cond_gate")
    with working_directory(ROOT), released, recognizer:
        for name in ("a0l1", "a1l1", "asl1", "a1position", *partial):
            configure(name, f"loss.ocr.checkpoint={copied}")
            raises(
                lambda: configure(name, f"loss.ocr.checkpoint={changed}"),
                f"{changed} is not the released recognizer",
            )
        for name in ("a0l0", "a1l0", "asl0"):  # it is not used there
            configure(name, f"loss.ocr.checkpoint={changed}")
        for name in ("a0l0", "a1l0", "a0l1", "a1l1", "asl0", "asl1", "a1position", *partial):
            configure(name, f"train.init_weights={moved}")
            raises(lambda: configure(name, f"train.init_weights={other}"), "is not the released LoRA")
        for name in ("a0l0", "a1l0", "a0l1", "a1l1", "asl0", "asl1", "a1position", *partial):
            config = configure(name, "data.batch_size=1", "data.num_workers=0", prompt_device="cuda:1")
            assert (config.data.batch_size, config.text.prompt_device) == (1, "cuda:1")
            assert config.train.max_steps == configure(name, "train.max_steps=5").train.max_steps - 2
        for name, *extra in (
            ("a1position", "text.position=false"),
            ("a1l1", "loss.ocr.ce=0.0", "loss.ocr.feat=0.0"),
            ("a1l1", "loss.ocr.feat=0.0"),
            ("a1l1", "text.position=true"),
            ("a1l1", "text.visibility=all"),
            ("a1l1", "text.slot=user"),
            ("a1l1", "text.mode=none"),
            ("a1l0", "loss.ocr.ce=0.1"),
            ("a0l0", "text.mode=branch"),
            ("a0l1", "loss.ocr.ce=0.0"),
            ("a1l0", "train.init_weights=null"),
            ("a1position", "text.dilate=16"),  # G2A-R8-01: these two passed
            ("a1l0", "text.prompt_dropout=0.0"),
            ("a1l1", "data.exclude_ids_sha256=null"),
            ("a1l1", "loss.ocr.max_instances=1"),
            ("asl0", "text.mode=none"),
            ("asl0", "text.mode=branch"),
            ("asl0", "text.slot=think"),
            ("asl0", "text.prompt_dropout=0.0"),
            ("asl0", "text.global_template=' {list}'"),
            ("asl0", "loss.ocr.ce=0.1"),
            ("asl1", "loss.ocr.ce=0.0", "loss.ocr.feat=0.0"),
            ("asl1", "loss.ocr.ce=0.0"),
            ("asl1", "loss.ocr.feat=0.0"),
            ("asl1", "loss.ocr.max_instances=1"),
            ("asl1", "text.mode=none"),
            ("asl1", "text.mode=branch"),
            ("asl1", "text.slot=think"),
            ("asl1", "text.prompt_dropout=0.0"),
            ("asl1", "text.global_template=' {list}'"),
            ("a1l1", "loss.ocr.gate=hinted"),
            ("a1l1", "text.instance_dropout=0.4"),
            ("partial_all_ocr", "loss.ocr.gate=hinted"),
            ("partial_random_gate", "loss.ocr.gate=hinted"),
            ("partial_cond_gate", "loss.ocr.gate=random_matched"),
            ("partial_cond_gate", "loss.ocr.gate=all"),
            ("partial_cond_gate", "text.instance_dropout=0.0"),
            ("partial_cond_gate", "train.gradient_accumulation_steps=4"),
        ):
            raises(lambda: configure(name, *extra), f"do not leave this the cell {name}")
        for name in ("a0l0", "a1l0", "a0l1", "a1l1", "asl0", "asl1", "a1position", *partial):
            check_every_setting(name, configure(name))


def check_every_setting(name, config):
    """G2A-R8-01: whatever is not on the short list of operational settings defines the cell."""
    allowed, movable = gpu_training.OPERATIONAL, gpu_training.RELOCATABLE
    # G2A-R9-01: written out here, so that the script cannot excuse itself from a setting.
    paths = ("base_model", "train_data", "convnextv2_weights", "dinov3_weights", "output_dir")
    expected = {f"paths.{path}" for path in paths} | {"text.prompt_device"}
    expected |= {"data.batch_size", "data.num_workers", "data.persistent_workers", "data.pin_memory"}
    expected |= {"train.max_steps", "train.save_every", "train.distributed_timeout_seconds"}
    expected |= {f"logging.{name}" for name in ("wandb", "project", "entity", "name", "offline")}
    expected |= {f"validation.{name}" for name in ("every", "images", "weights", "pictures", "inputs", "inputs_sha256")}
    assert set(allowed) == expected and len(allowed) == len(expected)
    files = {"data.degradation", "data.exclude_ids", "loss.ocr.checkpoint", "train.init_weights"}
    assert set(movable) == files and len(movable) == len(files)
    leaves = flatten(OmegaConf.to_container(config, resolve=True))
    sections = {leaf for leaf in leaves if leaf.startswith(("text.", "loss.ocr."))}
    assert len(sections) == 19 and expected | files <= leaves.keys()
    for leaf, value in leaves.items():
        changed = copy.deepcopy(config)
        OmegaConf.update(changed, leaf, None if leaf in movable else other_value(value))
        if leaf in allowed:
            gpu_training.check_definition(name, changed)
        else:
            raises(lambda: gpu_training.check_definition(name, changed), f"'{leaf}'")
        if leaf in movable:
            OmegaConf.update(changed, leaf, "/moved/file")
            gpu_training.check_definition(name, changed)
    unknown = OmegaConf.create(OmegaConf.to_container(config))
    unknown.text.future_option = 1
    raises(lambda: gpu_training.check_definition(name, unknown), "'text.future_option'")


def test_probe_reports_the_images_it_read():
    """G2A-R8-02: five images although 120 were asked for, in the printed summary."""
    folder = Path(DIRECTORY.name) / "probe"
    folder.mkdir()
    write_dataset(folder, 5)
    dataset = SATextDataset(folder, ROOT / "configs/degradation.yaml")
    recognizer, printed = small_recognizer(None, "cpu"), io.StringIO()
    arguments, sys.argv = sys.argv, ["gpu_ocr", "--images", "120", "--device", "cpu"]
    try:
        with (
            patched(gpu_ocr, "canonical_dataset", lambda *unused: dataset),
            patched(gpu_ocr, "load_recognizer", lambda *unused: recognizer),
            patched(gpu_ocr, "test_ocr", SimpleNamespace()),  # its tests run on their own
            contextlib.redirect_stdout(printed),
        ):
            gpu_ocr.main()
    finally:
        sys.argv = arguments
    summary = [line for line in printed.getvalue().splitlines() if line.startswith("12: ")]
    assert len(dataset) == 5 and summary[0].startswith("12: 5 images: "), printed.getvalue()
    assert "120" not in "".join(summary) and f"'instances': {len(dataset.texts)}" in summary[0]


@contextlib.contextmanager
def working_directory(path):
    before = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(before)


def frozen_copy(value):
    """A comparable copy of nested state: tensors become (type, shape, bytes)."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().contiguous()
        return str(value.dtype), tuple(value.shape), value.numpy().tobytes()
    if isinstance(value, dict):
        return {key: frozen_copy(part) for key, part in value.items()}
    if isinstance(value, (list, tuple)):
        return [frozen_copy(part) for part in value]
    return value


def test_resume_restores_the_training_state():
    """G2A-R7-04: compared after load_checkpoint, before anything else runs."""
    states, save, load = [], scalesr.trainer.save_checkpoint, scalesr.trainer.load_checkpoint

    def state(model, discriminator, optimizers, schedulers, ema):
        trained = [p for p in model.parameters() if p.requires_grad]
        return {
            "generator": frozen_copy(trained),
            "discriminator": frozen_copy(discriminator.state_dict()),
            "optimizers": [frozen_copy(optimizer.state_dict()) for optimizer in optimizers],
            "schedulers": [frozen_copy(schedule.state_dict()) for schedule in schedulers],
            "ema": frozen_copy(ema.shadow),
        }

    def saving(accelerator, model, discriminator, optimizers, schedulers, ema, *rest):
        states.append(state(model, discriminator, optimizers, schedulers, ema))
        return save(accelerator, model, discriminator, optimizers, schedulers, ema, *rest)

    def loading(directory, accelerator, *parts):
        states.append(state(*parts))
        result = load(directory, accelerator, *parts)
        states.append(state(*parts))
        return result

    config = cell("restored", steps=2)
    config.train.warmup_steps = 10
    with faulty(save_checkpoint=saving, load_checkpoint=loading):
        run(config)
        config.train.max_steps = 3
        run(config, resume=True)
    saved_state, fresh, restored, _ = states
    for name, value in saved_state.items():
        assert fresh[name] != value, f"{name} is the same in a new run: nothing to restore"
        assert restored[name] == value, f"{name} was not restored"
    for optimizer in saved_state["optimizers"]:
        moments = [entry for entry in optimizer["state"].values()]
        assert moments and all(any(entry["exp_avg_sq"][2]) for entry in moments)


def other_value(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value + 1
    if isinstance(value, list):
        return [*value, value[0]]
    return "other" if value is None else value + "x"


def test_every_other_key_is_part_of_the_experiment():
    """G2A-R4-01: deny by default. Changes each leaf of the configuration, and one yet unknown."""
    config = cell("leaves", ocr=0.1, mode="branch", visibility="bind")
    config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    config.train.future_option = 1
    config.future_section = {"option": None}
    folder = Path(DIRECTORY.name) / "leaves"
    folder.mkdir()
    dataset = scalesr.trainer.training_dataset(config)
    stored = {"experiment": json.loads(json.dumps(experiment(config, dataset)))}
    check_resume(folder, stored, experiment(config, dataset))

    def replaced(name, value):
        """Another content behind a path."""
        source, target = Path(value), folder / name
        if source.is_dir():
            shutil.copytree(source, target)
            changed = target / {"paths.base_model": "config.json"}.get(name, "restoration_dataset.json")
        else:
            changed = target
            shutil.copy(source, target)
        text = changed.read_bytes()
        if name == "data.exclude_ids":
            text = b"im_1"
        changed.write_bytes(text + b"\n")
        return str(target)

    leaves = flatten(OmegaConf.to_container(config, resolve=True))
    inputs = input_contents(config, dataset)
    assert set(OPERATIONAL) <= leaves.keys() and set(inputs) <= leaves.keys()
    assert not set(OPERATIONAL) & set(inputs)
    for name, value in leaves.items():
        wrong = copy.deepcopy(config)
        OmegaConf.update(wrong, name, replaced(name, value) if name in inputs else other_value(value))
        rebuilt = name in ("paths.train_data", "data.exclude_ids")
        wanted = experiment(wrong, scalesr.trainer.training_dataset(wrong) if rebuilt else dataset)
        try:
            check_resume(folder, stored, wanted)
        except ValueError as error:
            assert name not in OPERATIONAL, f"{name} is on the allowlist but was refused"
            assert f"{name}" in str(error), error
        else:
            assert name in OPERATIONAL, f"Resumed with another {name}"
    print(f"{len(leaves) - len(OPERATIONAL)} keys refused, {len(OPERATIONAL)} accepted")
    # A key that disappears, and image files replaced under the same names.
    missing = experiment(config, dataset)
    del missing["train.future_option"]
    raises(lambda: check_resume(folder, stored, missing), "future_option")
    data = Path(shutil.copytree(config.paths.train_data, folder / "images"))
    with open(data / "images/im_1.jpg", "ab") as handle:
        handle.write(b"x")
    config.paths.train_data = str(data)
    wanted = experiment(config, scalesr.trainer.training_dataset(config))
    raises(lambda: check_resume(folder, stored, wanted), "paths.train_data.images")


def test_checkpoints_without_identity_are_not_resumed():
    raises(lambda: check_resume("older", read_config(files()[1]), {}), "does not record its experiment")


def test_split_is_the_one_that_was_trained():
    """G2A-R2-03: the exclusion list or the annotations change while, or after, training."""
    config = cell("split", steps=1)
    data = Path(DIRECTORY.name) / "split_data"
    shutil.copytree(config.paths.train_data, data)
    config.paths.train_data, config.data.exclude_ids = str(data), str(data / "exclude.txt")
    seen, build = [], scalesr.trainer.training_dataset

    def edited(config):
        seen.append(build(config))
        (data / "exclude.txt").write_text("im_1\n")
        return seen[-1]

    with faulty(training_dataset=edited):
        run(config)
    assert seen[0].ids == ["im_1", "im_2", "im_3"]
    stored = read_config(saved(config, 1))["experiment"]
    ids = hashlib.sha256(b"im_1\nim_2\nim_3").hexdigest()
    assert stored["data.exclude_ids.retained_ids"] == seen[0].split["ids_sha256"] == ids
    config.train.max_steps = 2
    assert refused(config, "data.exclude_ids.retained_ids"), "resumed with the edited list"
    (data / "exclude.txt").write_text("im_0\n")  # selects the same images
    annotations = (data / "restoration_dataset.json").read_text()
    (data / "restoration_dataset.json").write_text(annotations.replace("HELLO", "HELP"))
    assert refused(config, "paths.train_data.annotations"), "resumed with other annotations"
    (data / "restoration_dataset.json").write_text(annotations)
    run(config, resume=True)


def test_initial_weights_have_to_match():
    config = cell("mismatch")
    model, _ = training_model(config)
    initialise_weights(model, config)
    config.model.lora.alpha = 8
    try:
        initialise_weights(model, config)
    except ValueError as error:
        assert "model.lora" in str(error)
    else:
        raise AssertionError("Accepted weights of another LoRA configuration")


def test_two_processes():
    """G2A-R2-08: two ranks, two micro-batches per step, against one batch of all eight images."""
    check_two_processes("ddp", prompt_dropout=0.2)


def test_two_processes_with_a_gate():
    """Phase 2: the same where ranks and micro-batches supervise different numbers of hinted words."""
    lines = check_two_processes("ddp_gate", "hinted", prompt_dropout=0.2, instance_dropout=0.4)
    supervised = [[sum(map(len, line["supervised"])) for line in rank[:2]] for rank in lines]
    assert len({count for rank in supervised for count in rank}) > 1, supervised
    assert any(line["supervised"] != line["common"] for rank in lines for line in rank[:2])


def check_two_processes(name, gate="all", **dropout):
    config = cell(name, ocr=0.1, mode="branch", visibility="bind", **dropout)
    config.loss.ocr.gate = gate
    config.paths.train_data = str(Path(DIRECTORY.name) / "many")
    config.train.max_grad_norm = 1e9
    # The discriminator changes with every call and the VES term is normalised per micro-batch.
    config.loss.adversarial = config.loss.ves = 0.0
    path = Path(DIRECTORY.name) / f"{name}.yaml"
    OmegaConf.save(config, path)
    script = Path(__file__).with_name("tiny_training.py")
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2"]
    environment = {**os.environ, "ACCELERATE_USE_CPU": "true", "OMP_NUM_THREADS": "4"}
    subprocess.run([*command, str(script), str(path)], check=True, env=environment)
    assert len(read_log(config)) == 2
    state = Path(config.paths.output_dir) / "state/step-0002"
    assert (state / "rank-1.pt").is_file() and (state / "complete").is_file()
    # Every process writes an audit of its own (its content: check_audit in recording.py).
    audits = sorted((Path(config.paths.output_dir) / "ocr_audit").iterdir())
    assert [audit.name for audit in audits] == ["rank-0.jsonl", "rank-1.jsonl"]
    lines = [[json.loads(line) for line in audit.read_text().splitlines()] for audit in audits]
    for rank, own in enumerate(lines):
        places = [(line["rank"], line["step"], line["micro_batch"]) for line in own]
        assert places == [(rank, 1, 0), (rank, 1, 1), (rank, 2, 2), (rank, 2, 3)]
    seen = [image for own in lines for line in own for image in line["ids"]]
    assert len(seen) == len(set(seen)) == 16

    ranks = [torch.load(f"{path}.{rank}.pt", weights_only=False) for rank in range(2)]
    for rank in ranks:
        assert rank["sync"] == [False, True, False, True] and len(rank["steps"]) == 2
    batches = [batch for rank in ranks for batch in rank["batches"][:2]]
    supervised = [items for rank in ranks for items in rank["supervised"][:2]]
    small_networks()
    model, ids = training_model(config)
    initialise_weights(model, config)
    perceptual = scalesr.trainer.HaarDISTS(None, 1.0, 16, 8)
    discriminator = scalesr.trainer.HaarDiscriminator(None)
    ocr = scalesr.trainer.OCRLoss(config.loss.ocr, small_recognizer(None, "cpu"))

    def reference(numbers):
        """The gradient of these micro-batches (0, 1 of rank 0, then 2, 3 of rank 1) as one batch."""
        lq, hq = (torch.cat([batches[n][part] for n in numbers]) for part in (0, 1))
        assert len(lq) == 2 * len(numbers)
        instances = [items for n in numbers for items in batches[n][2]]
        prediction, auxiliary = predict(model, ids, lq, hq, instances)
        annotations = [items for n in numbers for items in supervised[n]]
        hinted = scalesr.trainer.hinted_instances(instances, config.text, lq.shape[-2:])
        chosen = Gate(gate, scalesr.trainer.places(annotations, hinted), None)
        extra, _ = ocr(prediction, hq, annotations, None, chosen)
        total, _ = scalesr.trainer.generator_losses(
            prediction, hq, None, auxiliary, perceptual, discriminator, (0, 0), config.loss, extra
        )
        parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
        return dict(zip(parameters, torch.autograd.grad(total, list(parameters.values()))))

    def distance(actual, expected):
        actual = {name.removeprefix("module."): grad for name, grad in actual.items()}
        assert actual.keys() == expected.keys()
        difference = sum((actual[name] - expected[name]).square().sum() for name in expected)
        return (difference / sum(grad.square().sum() for grad in expected.values())).sqrt().item()

    assert any(any(batch[2]) for batch in batches)
    whole = [distance(rank["steps"][0], reference(range(4))) for rank in ranks]
    # Without accumulation, or without the other rank, the step would be one of these.
    partial = [distance(ranks[0]["steps"][0], reference(part)) for part in ((1, 3), (0, 1), (2, 3))]
    print(f"distance to the whole batch {whole}, to parts of it {partial}")
    assert max(whole) < 0.05 and min(partial) > 4 * max(whole)
    return lines
