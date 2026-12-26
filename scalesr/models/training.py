import torch
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from transformers import Qwen2TokenizerFast

from scalesr.instances import text_config
from scalesr.models.backbone import load_base, prompt_modules
from scalesr.models.text import TextConditioner, build_query
from scalesr.models.ves import VES
from scalesr.models.weights import add_lora, load_weights, read_config


def training_model(config):
    model = load_base(config.paths.base_model)
    tokenizer = Qwen2TokenizerFast.from_pretrained(config.paths.base_model, local_files_only=True)
    ids = tokenizer(build_query(model, config.model.prompt), return_tensors="pt")["input_ids"]
    text = text_config(resolved(config.text))
    if text["mode"] != "none":
        model.conditioner = TextConditioner(text, tokenizer, model, config.model.prompt)
    model = add_lora(model, config.model.lora)
    base = model.get_base_model()
    base.ves = VES(
        config.model.ves.hidden_size, config.model.ves.hidden, config.model.ves.bias_init
    )
    base.slr.gradient_checkpointing = config.train.gradient_checkpointing
    training_mode(model)
    return model, ids


def training_mode(model, base=None):
    """Train the generation modules; the frozen understanding branch, sharing layers, stays in eval."""
    model.train()
    base = base or model.get_base_model()
    base.vision_model.eval()
    base.language_model.eval()
    for name, module in base.language_model.named_modules():
        if name.endswith("_mot_gen"):
            module.train()


def prompt_devices(config):
    """text.prompt_device as one device per process; empty if the branch stays with the generator."""
    given = config.text.prompt_device
    if config.text.mode == "none" or given is None:
        return []
    return [torch.device(name) for name in ([given] if isinstance(given, str) else given)]


def own_prompt_device(config, process, processes, generator):
    """The card for the understanding branch of this process, or None. Refuses what cannot work.

    Every process has its own copy of the branch. Processes may share a card for their copies, but not
    use one that holds the generator of another process: card r belongs to process r.
    """
    if config.text.mode == "none" or config.text.prompt_device is None:
        return None
    devices = prompt_devices(config)
    if len(devices) != processes:
        raise ValueError(
            f"text.prompt_device names {len(devices)} devices for {processes} processes; give one per "
            "process, for example text.prompt_device=[cuda:2,cuda:3], or [cuda:2,cuda:2] to share a card"
        )
    if generator.type == "cuda":
        for rank, device in enumerate(devices):
            card = rank if device.index is None else device.index
            if device.type == "cuda" and card >= torch.cuda.device_count():
                raise ValueError(
                    f"text.prompt_device: process {rank} gets {device}, but only "
                    f"{torch.cuda.device_count()} cards are visible"
                )
            if device.type == "cuda" and card != rank and card < processes:
                raise ValueError(
                    f"text.prompt_device: process {rank} gets {device}, which holds the generator of "
                    f"process {card}; use cards from cuda:{processes} on"
                )
    return devices[process]


def place_model(model, device, prompt_device=None):
    """Move the model to device and, if given, the understanding branch to prompt_device."""
    model.to(device)
    if prompt_device is None:
        return
    modules = prompt_modules(model.get_base_model())
    for module in modules:
        module.to(prompt_device)
    # Frozen and the same in every process: DDP neither synchronises it nor sees its device.
    apart = {id(t) for module in modules for t in (*module.parameters(), *module.buffers())}
    named = [*model.named_parameters(), *model.named_buffers()]
    DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(
        model, {name for name, tensor in named if id(tensor) in apart}
    )


def initialise_weights(model, config):
    """Start LoRA and VES from train.init_weights; the architecture and prompt have to match."""
    path = config.train.init_weights
    stored = read_config(path)
    expected = resolved(config.model)
    for name in ("prompt", "lora", "ves"):
        if stored[name] != expected[name]:
            raise ValueError(f"train.init_weights was trained with another model.{name}: {path}")
    load_weights(path, model, model.get_base_model().ves)


def predict(model, input_ids, lq, hq, instances=None):
    extra = {} if instances is None else {"instances": instances}
    with torch.autocast(lq.device.type, dtype=torch.bfloat16):
        prediction, auxiliary = model(
            pixel_values=lq.to(torch.bfloat16),
            input_ids=input_ids.to(lq.device).expand(lq.shape[0], -1),
            observation=lq.float(),
            target=hq,
            **extra,
        )
    return prediction.float(), auxiliary.float()


def resolved(section):
    return OmegaConf.to_container(section, resolve=True)


def weight_config(config, identity):
    """What loading needs, and the identity of the experiment (scalesr.experiment)."""
    text = resolved(config.text)
    del text["prompt_device"]
    return {
        "format": "scalesr",
        "version": 1,
        **{name: resolved(config.model)[name] for name in ("prompt", "lora", "ves")},
        "text": text,
        "experiment": identity,
        "base_model": "sensenova/SenseNova-U1.5-8B-MoT",
    }
