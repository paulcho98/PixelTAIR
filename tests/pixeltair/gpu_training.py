"""Acceptance 14-15: a few real optimizer steps of one cell, then save, load and compare.

Run once per cell: a0l0, a1l0, a0l1, a1l1, asl0, asl1, a1position, hfaid, and for phase 2
partial_all_ocr, partial_random_gate, partial_cond_gate, whose audits compare_audits.py then compares.
"""

import argparse
import contextlib
import functools
import gc
import hashlib
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
sys.modules.setdefault("wandb", None)  # as scalesr/trainer.py does, before timm imports it

import torch  # noqa: E402
from checks import (  # noqa: E402
    check_options,
    compare_reload,
    in_float32,
    round_frequencies,
    snapshot,
)
from forward import fixed_pixels  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from recording import (  # noqa: E402
    check_interventions,
    check_progress,
    read_log,
    recorded,
)
from test_data import check_split  # noqa: E402
from tiny import DENSE, ROOT  # noqa: E402

import scalesr.trainer  # noqa: E402
from scalesr import checkpoint  # noqa: E402
from scalesr.config import DEFAULTS, load_config  # noqa: E402
from scalesr.experiment import flatten  # noqa: E402
from scalesr.fingerprint import file_sha256  # noqa: E402
from scalesr.models import backbone  # noqa: E402
from scalesr.models.backbone import load_model, prompt_modules  # noqa: E402
from scalesr.models.training import (  # noqa: E402
    place_model,
    predict,
    prompt_devices,
    training_model,
)
from scalesr.models.weights import load_weights, weight_state  # noqa: E402

LAUNCH = ["train.gradient_accumulation_steps=8"]  # as the runs of phase 2 are started
CELLS = {
    "a0l0": ("a0l0", []),
    "a1l0": ("a1l0", []),
    "a0l1": ("a0l1", []),
    "a1l1": ("a1l1", []),
    "asl0": ("asl0", []),
    "asl1": ("asl1", []),
    "a1position": ("a1l1", ["text.position=true"]),
    "hfaid": (None, []),
    "partial_all_ocr": ("partial_all_ocr", LAUNCH),
    "partial_random_gate": ("partial_random_gate", LAUNCH),
    "partial_cond_gate": ("partial_cond_gate", LAUNCH),
}
# What each name promises: text (mode, visibility, position, slot), OCR loss, data, initial weights.
BIND = ("branch", "bind", False, "think")
DEFINITIONS = {
    "a0l0": (("none",), False, "satext", True),
    "a1l0": (BIND, False, "satext", True),
    "a0l1": (("none",), True, "satext", True),
    "a1l1": (BIND, True, "satext", True),
    "asl0": (("global_seq", "all", False, "user"), False, "satext", True),
    "asl1": (("global_seq", "all", False, "user"), True, "satext", True),
    "a1position": (("branch", "bind", True, "think"), True, "satext", True),
    "hfaid": (("none",), False, "hfaid", False),
    "partial_all_ocr": (BIND, True, "satext", True),
    "partial_random_gate": (BIND, True, "satext", True),
    "partial_cond_gate": (BIND, True, "satext", True),
}
# The cells of phase 2: loss.ocr.gate (all others: all). They see some of the words, and their smokes
# leave out the optimizer states, 3.3 of the 4.9 GB of a checkpoint: resuming is not theirs to test.
GATES = {"partial_all_ocr": "all", "partial_random_gate": "random_matched", "partial_cond_gate": "hinted"}
# All that may differ from the committed configuration of a cell: where and how fast it runs.
OPERATIONAL = (
    "paths.base_model",
    "paths.train_data",
    "paths.convnextv2_weights",
    "paths.dinov3_weights",
    "paths.output_dir",
    "text.prompt_device",
    "data.batch_size",
    "data.num_workers",
    "data.persistent_workers",
    "data.pin_memory",
    "train.max_steps",
    "train.save_every",
    "train.distributed_timeout_seconds",
    "logging.wandb",
    "logging.project",
    "logging.entity",
    "logging.name",
    "logging.offline",
    "validation.every",
    "validation.images",
    "validation.weights",
    "validation.pictures",
    "validation.inputs",
    "validation.inputs_sha256",
)
# Files that may be stored elsewhere, but not be left out or added.
RELOCATABLE = ("data.degradation", "data.exclude_ids", "loss.ocr.checkpoint", "train.init_weights")
# SHA-256 of weights/ScaleSR-LoRA/scalesr_v1.safetensors, the start of every SA-Text cell.
RELEASED = "f99dcd6323767eb1deecfab031f2f58a4428a863aa201fdde9c6d9e17ef7c154"
# SHA-256 of weights/parseq-bb5792a6.pt, the recognizer of every OCR loss.
RECOGNIZER = "bb5792a68e367476abca029cbf8699abc805f3d3dc7e57aae45c8ec4f7b7cd00"
SMOKE = ["train.warmup_steps=1"]  # the only change of the experiment: no 200 steps of warmup


def source(cell):
    name = CELLS[cell][0]
    return ROOT / (f"configs/pixeltair/{name}.yaml" if name else "configs/scalesr_train.yaml")


def compared(config):
    """Every setting that has to be the committed one."""
    values = flatten(OmegaConf.to_container(config, resolve=True))
    values = {name: value for name, value in values.items() if name not in OPERATIONAL}
    return {n: v is not None if n in RELOCATABLE else v for n, v in values.items()}


def check_definition(cell, config):
    """Refuse overrides that turn the named cell into another experiment."""
    changes = OmegaConf.from_dotlist([*CELLS[cell][1], *SMOKE])
    committed = compared(OmegaConf.merge(DEFAULTS, OmegaConf.load(source(cell)), changes))
    given, absent = compared(config), "(absent)"
    different = {
        name: given.get(name, absent)
        for name in sorted(committed.keys() | given.keys())
        if repr(committed.get(name, absent)) != repr(given.get(name, absent))
    }
    if different:
        raise ValueError(f"The overrides do not leave this the cell {cell}: {different}")
    # The committed files themselves, against what the names mean.
    text, supervised, kind, initialised = DEFINITIONS[cell]
    options = dict(zip(("mode", "visibility", "position", "slot"), text))
    wanted = {f"text.{name}": value for name, value in options.items()}
    wanted |= {"loss.ocr.ce > 0": supervised, "loss.ocr.feat > 0": supervised}
    wanted |= {"data.kind": kind, "train.init_weights given": initialised}
    actual = {f"text.{name}": config.text[name] for name in options}
    actual |= {f"loss.ocr.{name} > 0": config.loss.ocr[name] > 0 for name in ("ce", "feat")}
    actual |= {"data.kind": config.data.kind}
    wanted |= {"loss.ocr.gate": GATES.get(cell, "all"), "some words hidden": cell in GATES}
    actual |= {"loss.ocr.gate": config.loss.ocr.gate, "some words hidden": config.text.instance_dropout > 0}
    actual |= {"train.init_weights given": config.train.init_weights is not None}
    wrong = {name: actual[name] for name in wanted if actual[name] != wanted[name]}
    if wrong:
        raise ValueError(f"The overrides do not leave this the cell {cell}: {wrong}")


def digest(modules):
    value = hashlib.sha1()
    for module in modules:
        for parameter in module.parameters():
            assert not parameter.requires_grad and parameter.grad is None
            value.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return value.hexdigest()


@contextlib.contextmanager
def without_optimizer_states():
    """Checkpoints with both weight files but without what only a resume reads (it then fails)."""
    save, save_file = torch.save, checkpoint.save_file

    def save_others(value, path, *args, **options):
        if Path(path).name != "training.pt":
            save(value, path, *args, **options)

    torch.save, checkpoint.save_file = save_others, lambda *unused: None  # the discriminator
    try:
        yield
    finally:
        torch.save, checkpoint.save_file = save, save_file


def report_cost(record):
    """Not the cost of a training: the recorder differentiates every layer once more."""
    rank, times = os.environ.get("RANK", "0"), record.times
    seconds = [f"{after - before:.1f}" for before, after in zip(times, times[1:])]
    memory = {
        f"cuda:{n}": f"{torch.cuda.max_memory_allocated(n) / 2**30:.1f}"
        for n in range(torch.cuda.device_count())
    }
    print(f"process {rank}, with the recorder: seconds per step {seconds}, peak GiB {memory}")


def train(config, resumable=True):
    """Run the trainer; check the interventions and that both frozen networks stay the same."""
    seen = {}
    names = ("training_model", "load_recognizer", "training_dataset")
    original = {name: getattr(scalesr.trainer, name) for name in names}

    def build(config):
        model, ids = original["training_model"](config)
        seen["prompt"] = digest(prompt_modules(model.get_base_model()))
        return model, ids

    def recognizer(*args):
        seen["recognizer"] = original["load_recognizer"](*args)
        seen["recognizer_digest"] = digest([seen["recognizer"].model])
        return seen["recognizer"]

    def dataset(config):
        seen["dataset"] = original["training_dataset"](config)
        return seen["dataset"]

    try:
        for name, value in zip(names, (build, recognizer, dataset)):
            setattr(scalesr.trainer, name, value)
        saving = contextlib.nullcontext() if resumable else without_optimizer_states()
        with recorded(config) as record, saving:
            scalesr.trainer.train(config)
        report_cost(record)
    finally:
        for name, value in original.items():
            setattr(scalesr.trainer, name, value)
    print(f"LoRA gradient norms {record.norms}")
    assert record.norms and all(math.isfinite(norm) and norm > 0 for norm in record.norms)
    assert all(math.isfinite(value) for step in read_log(config) for value in step.values())
    check_interventions(config, record)
    base = record.model.get_base_model()
    assert not any(module.training for module in prompt_modules(base))
    assert not any(layer.self_attn.training for layer in base.language_model.model.layers)
    if config.text.mode != "none":
        assert digest(prompt_modules(base)) == seen["prompt"]
    if "recognizer" in seen:
        assert digest([seen["recognizer"].model]) == seen["recognizer_digest"]
    if config.data.kind == "satext":
        check_split(seen["dataset"], config.data.exclude_ids_sha256)
    check_progress(config, record)


def compare(config, device):
    """Reload the saved weights with load_model and compare with the training forward (14)."""
    weights = Path(config.paths.output_dir) / f"weights/ema-step-{config.train.max_steps:04d}.safetensors"
    pixels, loaded = fixed_pixels(512, 512).to(device), []

    prompt = next(iter(prompt_devices(config)), None)

    def load_checked(path, model, ves, load=load_weights):
        """load, and every LoRA and VES tensor is then the one in the EMA file."""
        load(path, model, ves)
        wanted, state = load_file(weights), weight_state(model, ves)
        assert state.keys() == wanted.keys()
        wrong = [k for k, v in state.items() if not torch.equal(v.cpu(), wanted[k].to(v.dtype))]
        assert not wrong, f"{len(wrong)} loaded tensors are not those of {weights}: {wrong[:3]}"
        loaded.append(path)

    def outputs(call):
        result = {"plain": call(None)}
        if config.text.mode != "none":
            result["text"] = call([DENSE])
        return result

    model, ids = training_model(config)
    load_checked(weights, model, model.get_base_model().ves)
    place_model(model, device, prompt)

    def forward(instances):
        with torch.no_grad():
            return predict(model, ids, pixels, pixels, instances)[0].cpu()

    genuine = outputs(forward)
    conditioner = snapshot(model.get_base_model().conditioner)
    with model.disable_adapter():
        untrained = {"plain": forward(None)}
    exact = [in_float32(model, ids, pixels, [DENSE])] if config.text.mode != "none" else None
    # The cached prompt was encoded with the exact frequencies, so build the model again.
    del model
    gc.collect()
    torch.cuda.empty_cache()
    model, ids = training_model(config)
    load_checked(weights, model, model.get_base_model().ves)
    round_frequencies(model.get_base_model())
    place_model(model, device, prompt)
    rounded = outputs(forward)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    original = backbone.load_weights  # load_model calls it before it merges the LoRA
    backbone.load_weights = functools.partial(load_checked, load=original)
    try:
        model, ids = load_model(
            config.paths.base_model, weights, device, {"prompt_device": prompt and str(prompt)}
        )
    finally:
        backbone.load_weights = original
    assert len(loaded) == 3, f"weights were loaded {len(loaded)} times, not once per model"

    check_options(model, config, conditioner)

    def inference(instances):
        with torch.inference_mode(), torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
            return model(
                pixel_values=pixels.to(torch.bfloat16),
                input_ids=ids,
                observation=pixels,
                instances=instances,
            ).float().cpu()

    reloaded = outputs(inference)
    if exact:
        exact.append(in_float32(model, ids, pixels, [DENSE]))
    compare_reload(genuine, reloaded, rounded, untrained, exact)


def cards_are_free(output, seconds=600):
    """Called by every process when its models are gone; the first one waits here for the others.

    They may share a card with it, for the understanding weights, which compare needs in float32.
    """
    rank, others = int(os.environ.get("RANK", 0)), range(1, int(os.environ.get("WORLD_SIZE", 1)))
    notes = {number: Path(output) / f"smoke-rank-{number}-passed" for number in others}
    if rank:
        notes[rank].touch()
        return
    end = time.monotonic() + seconds
    while missing := [number for number, note in notes.items() if not note.exists()]:
        if time.monotonic() > end:
            raise TimeoutError(f"the processes {missing} have not finished their checks")
        time.sleep(1)


def smoke(config, device, resumable=True):
    """With several processes (torch.distributed.run) all train and check, and the first compares."""
    train(config, resumable)
    gc.collect()
    torch.cuda.empty_cache()
    cards_are_free(config.paths.output_dir)
    if int(os.environ.get("RANK", 0)):
        return
    if config.train.init_weights is not None:
        # From scratch a few steps leave the EMA too close to the base model to tell them apart.
        compare(config, device)


def enlarged_images(data, folder, count=16):
    """512x512 sources give two identical views and so no IVPM term: enlarge a few to 1024."""
    folder = Path(folder)
    folder.mkdir(parents=True)
    for path in list((Path(data) / "images").glob("*.jpg"))[:count]:
        with Image.open(path) as image:
            image.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS).save(folder / path.name)
    return folder


def smoke_config(cell, output, steps=3, prompt_device=None, hfaid_data=None, extra=()):
    """The configuration of a cell. The user's overrides come last; only the result is validated."""
    name, overrides = CELLS[cell]
    overrides = [
        *overrides,
        *SMOKE,
        f"paths.output_dir={output}",
        f"train.max_steps={steps}",
        f"train.save_every={steps}",
    ]
    if name and prompt_device:
        overrides.append(f"text.prompt_device={prompt_device}")
    if name is None:
        # Local files of the PixelTAIR runs as defaults, read without validation.
        paths = OmegaConf.load(ROOT / "configs/pixeltair/a0l0.yaml").paths
        given = OmegaConf.from_dotlist(list(extra))
        folder = hfaid_data or OmegaConf.select(given, "paths.train_data")
        folder = folder or enlarged_images(paths.train_data, f"{output}_images")
        overrides.append(f"paths.train_data={folder}")
        for key in ("convnextv2_weights", "dinov3_weights"):
            overrides.append(f"paths.{key}={paths[key]}")
    config = load_config(source(cell), [*overrides, *extra])
    check_definition(cell, config)
    if config.train.max_steps < 2:
        raise ValueError("The smoke needs two steps: the first one has learning rate 0")
    if DEFINITIONS[cell][3] and file_sha256(config.train.init_weights) != RELEASED:
        path = config.train.init_weights
        raise ValueError(f"The overrides do not leave this the cell {cell}: {path} is not the released LoRA")
    if DEFINITIONS[cell][1] and file_sha256(config.loss.ocr.checkpoint) != RECOGNIZER:
        path = config.loss.ocr.checkpoint
        raise ValueError(
            f"The overrides do not leave this the cell {cell}: {path} is not the released recognizer"
        )
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", required=True, choices=CELLS)
    parser.add_argument("--output", required=True, help="A new directory for the run")
    parser.add_argument("--prompt-device", help="GPU for the understanding branch, or [GPU,...]")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument(
        "--hfaid-data", help="Folder of images above 512 px; default: 16 enlarged SA-Text images"
    )
    parser.add_argument("overrides", nargs="*", help="key=value configuration overrides")
    args = parser.parse_args()
    config = smoke_config(
        args.cell, args.output, args.steps, args.prompt_device, args.hfaid_data, args.overrides
    )
    smoke(config, "cuda:0", resumable=args.cell not in GATES)
    print(f"ok     {args.cell}")


if __name__ == "__main__":
    main()
