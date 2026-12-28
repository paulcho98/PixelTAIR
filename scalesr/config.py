import math
from pathlib import Path

from omegaconf import OmegaConf

from scalesr.instances import TEXT_DEFAULTS, is_number, text_config

OCR_DEFAULTS = {
    "ce": 0.0,
    "feat": 0.0,
    "recognizer": "parseq",
    "checkpoint": "weights/parseq-bb5792a6.pt",
    "crop": [32, 128],
    "require_gt_readable": True,
    "max_instances": 16,
    "gate": "all",  # which of these the training supervises, see scalesr.losses.ocr.Gate
}
OCR_GATES = ("all", "hinted", "random_matched")
LOGGING_DEFAULTS = {
    "wandb": False,
    "project": None,  # WANDB_PROJECT
    "entity": None,  # WANDB_ENTITY
    "name": None,  # the name of the output folder
    "offline": False,
}
VALIDATION_DEFAULTS = {
    "every": 0,  # optimizer steps, 0: never
    "images": None,  # all
    "weights": "both",  # both, ema or trained
    "pictures": 8,
    # The same inputs for every run, made once by scripts/build_validation_inputs.py.
    "inputs": "weights/pixeltair_validation_inputs.safetensors",
    "inputs_sha256": "adbde87f10d4f5d863ccbb0bbdcb2291217d6e5706fae6b6223f8278100c1a1e",
}
DEFAULTS = {
    "text": TEXT_DEFAULTS,
    "loss": {"ocr": OCR_DEFAULTS},
    "data": {"kind": "hfaid", "exclude_ids": None, "exclude_ids_sha256": None},
    "train": {"init_weights": None},
    "logging": LOGGING_DEFAULTS,
    "validation": VALIDATION_DEFAULTS,
}


def check_text_options(config):
    if config.data.kind not in ("hfaid", "satext"):
        raise ValueError(f"data.kind must be hfaid or satext: {config.data.kind}")
    text = text_config(OmegaConf.to_container(config.text, resolve=True))
    ocr = config.loss.ocr
    unknown = sorted(set(ocr) - set(OCR_DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown loss.ocr options: {unknown}")
    if any(isinstance(size, bool) or not isinstance(size, int) for size in ocr.crop):
        raise ValueError("loss.ocr.crop must contain two integers")
    if ocr.recognizer != "parseq" or list(ocr.crop) != [32, 128]:
        raise ValueError("loss.ocr supports recognizer parseq with crop [32, 128]")
    for name in ("ce", "feat"):
        if not is_number(ocr[name]) or ocr[name] < 0:
            raise ValueError(f"loss.ocr.{name} must be a non-negative finite number")
    if not isinstance(ocr.require_gt_readable, bool):
        raise ValueError("loss.ocr.require_gt_readable must be true or false")
    limit = ocr.max_instances
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("loss.ocr.max_instances must be a positive integer")
    if ocr.gate not in OCR_GATES:
        raise ValueError(f"loss.ocr.gate must be one of {OCR_GATES}: {ocr.gate}")
    if ocr.gate != "all" and text["mode"] == "none":
        raise ValueError(f"loss.ocr.gate: {ocr.gate} needs text instances in the model, see text.mode")
    supervised = ocr.ce > 0 or ocr.feat > 0
    if config.data.kind == "hfaid":
        if text["mode"] != "none" or supervised:
            raise ValueError("text.mode and loss.ocr need text instances: use data.kind: satext")
        if config.data.exclude_ids is not None or config.data.exclude_ids_sha256 is not None:
            raise ValueError("data.exclude_ids applies to data.kind: satext")
    elif not (Path(config.paths.train_data) / "restoration_dataset.json").is_file():
        raise ValueError(f"No restoration_dataset.json in {config.paths.train_data}")
    for name, value in (
        ("data.exclude_ids", config.data.exclude_ids),
        ("train.init_weights", config.train.init_weights),
    ):
        if value is not None and not Path(value).is_file():
            raise ValueError(f"{name} must be an existing file: {value}")
    if supervised and (not ocr.checkpoint or not Path(ocr.checkpoint).is_file()):
        raise ValueError(f"loss.ocr.checkpoint must be an existing file: {ocr.checkpoint}")


def check_report_options(config):
    """logging and validation, which report on the training without being part of it."""
    for name, defaults in (("logging", LOGGING_DEFAULTS), ("validation", VALIDATION_DEFAULTS)):
        unknown = sorted(set(config[name]) - set(defaults))
        if unknown:
            raise ValueError(f"Unknown {name} options: {unknown}")
    for name in ("wandb", "offline"):
        if not isinstance(config.logging[name], bool):
            raise ValueError(f"logging.{name} must be true or false")
    validation = config.validation
    for name, minimum in (("every", 0), ("pictures", 0), ("images", 1)):
        value = validation[name]
        if name == "images" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"validation.{name} must be an integer of at least {minimum}")
    if validation.weights not in ("both", "ema", "trained"):
        raise ValueError(f"validation.weights must be both, ema or trained: {validation.weights}")
    if validation.every:
        if config.data.kind != "satext" or config.data.exclude_ids is None:
            raise ValueError("validation needs data.kind: satext and data.exclude_ids")
        checkpoint = config.loss.ocr.checkpoint
        if not checkpoint or not Path(checkpoint).is_file():
            raise ValueError(f"validation reads text with loss.ocr.checkpoint: {checkpoint}")
        if not validation.inputs or not Path(validation.inputs).is_file():
            raise ValueError(
                f"validation.inputs does not exist: {validation.inputs}. "
                "scripts/build_validation_inputs.py makes it"
            )


def dotted_keys(value, name=""):
    """Mapping keys with a literal dot: they look like nested options but do not set them."""
    if isinstance(value, dict):
        for key, child in value.items():
            if "." in str(key):
                yield f"{name}{key}"
            yield from dotted_keys(child, f"{name}{key}: ")
    elif isinstance(value, list):
        for child in value:
            yield from dotted_keys(child, name)


def load_config(path, overrides=()):
    given = OmegaConf.load(path)
    wrong = list(dotted_keys(OmegaConf.to_container(given)))
    if wrong:
        raise ValueError(f"{path} has keys with a dot, nest them instead: {wrong}")
    config = OmegaConf.merge(DEFAULTS, given)
    OmegaConf.set_struct(config, True)
    config = OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides)))
    wrong = list(dotted_keys(OmegaConf.to_container(config)))
    if wrong:
        raise ValueError(f"Keys with a dot in an override: {wrong}")
    for name in ("max_steps", "save_every", "gradient_accumulation_steps"):
        if not math.isfinite(config.train[name]) or config.train[name] < 1:
            raise ValueError(f"train.{name} must be positive and finite")
    if not 0 < config.data.min_scale <= 1:
        raise ValueError("data.min_scale must be in (0, 1]")
    if not 0 <= config.data.ivpm.max_view_offset < 512:
        raise ValueError("data.ivpm.max_view_offset must be in [0, 511]")
    if config.data.ivpm.min_region_size < 512:
        raise ValueError("data.ivpm.min_region_size must be at least 512")
    if config.data.num_workers < 0 or config.data.batch_size < 1:
        raise ValueError("Invalid data worker count or batch size")
    if config.train.warmup_steps < 0 or not math.isfinite(config.train.warmup_steps):
        raise ValueError("train.warmup_steps must be non-negative and finite")
    if not 0 <= config.train.ema_decay < 1:
        raise ValueError("train.ema_decay must be in [0, 1)")
    for name in ("learning_rate", "discriminator_lr", "ves_lr_scale", "max_grad_norm", "epsilon"):
        value = config.train[name]
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"train.{name} must be positive and finite")
    if not math.isfinite(config.train.weight_decay) or config.train.weight_decay < 0:
        raise ValueError("train.weight_decay must be non-negative and finite")
    if len(config.train.betas) != 2 or any(not 0 <= value < 1 for value in config.train.betas):
        raise ValueError("train.betas must contain two values in [0, 1)")
    for name in ("base_model", "train_data"):
        if not config.paths[name] or not Path(config.paths[name]).is_dir():
            raise ValueError(f"paths.{name} must be an existing directory: {config.paths[name]}")
    for name in ("dinov3_weights", "convnextv2_weights"):
        value = config.paths[name]
        if name == "convnextv2_weights" and value is None:
            continue
        if not value or not Path(value).is_file():
            raise ValueError(f"paths.{name} must be an existing file: {value}")
    output = Path(config.paths.output_dir)
    if output.exists() and not output.is_dir():
        raise ValueError(f"paths.output_dir must be a directory: {output}")
    if not Path(config.data.degradation).is_file():
        raise FileNotFoundError(config.data.degradation)
    check_text_options(config)
    check_report_options(config)
    return config
