"""LoRA on the understanding stream: an explicit list of linear layers, changed in place, switched on and off.

A target nn.Linear is exchanged for a LoraLinear that holds the same weight parameter under the same name, so the names of
all base parameters stay. output = base(x) + (alpha / rank) * B(A(x)), with x, A and B in float32 and the sum cast back
to the type of base(x). Not peft: peft.inject_adapter_in_model makes the adapters in the type of the base layer
(bfloat16), shortens a list of more than 20 target names to suffixes, and its switch also changes requires_grad.
tests/phase2/reader/test_trainer.py compares this layer with peft's.

Initialization: that of peft's default, A uniform as nn.Linear's (kaiming_uniform_, a = sqrt(5)), B zero: the adapter
starts as the identity. It is drawn on the CPU from its own generator.

LAYERS TRAINED IN FULL (inject(..., full=[patterns]), none by default): linear and convolution layers of the understanding
model outside the list above, chosen by shell patterns of their full names, for example "vision_model.*" (its two
convolutions). Such a layer gets a trainable float32 copy of its weights, which starts equal to them and is rounded to the
layer's own type for every forward, so that the start is the identity here too. The layer's own weights stay, frozen,
under their names: "adapters OFF" is always the model before, and the frozen hashes cover the whole base model.
"""

import contextlib
import fnmatch
import hashlib
import json
import math
import re

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional

ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
RANK = ALPHA = 32
FORMAT = "native_reader_lora"
INITIALIZATION = "A: kaiming_uniform(a=sqrt(5)) from a CPU generator with the run's seed; B: zero"


class LoraLinear(nn.Module):
    parts = ("lora_A", "lora_B")

    def __init__(self, base, rank, alpha, generator):
        super().__init__()
        self.weight, self.bias = base.weight, base.bias
        self.in_features, self.out_features = base.in_features, base.out_features
        self.scale, self.enabled = alpha / rank, True
        a = torch.empty(rank, base.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
        self.lora_A = nn.Parameter(a.to(base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        self.train(base.training)

    def forward(self, x):
        output = functional.linear(x, self.weight, self.bias)
        if not self.enabled:
            return output
        change = functional.linear(functional.linear(x.float(), self.lora_A), self.lora_B)
        return (output.float() + self.scale * change).to(output.dtype)


def plain_convolution(base):
    return type(base) is nn.Conv2d and base.groups == 1 and base.padding_mode == "zeros"


def convolve(base, x, weight, bias):
    return functional.conv2d(x, weight, bias, base.stride, base.padding, base.dilation)


class FullCopy(nn.Module):
    """A linear or convolution layer that computes with trainable float32 copies of its weight and bias."""

    def __init__(self, base):
        super().__init__()
        self.weight, self.bias, self.enabled = base.weight, base.bias, True
        self.full_weight = nn.Parameter(base.weight.detach().float().clone())
        self.parts = ("full_weight",)
        if base.bias is not None:
            self.full_bias = nn.Parameter(base.bias.detach().float().clone())
            self.parts = ("full_bias", "full_weight")
        self.convolution = isinstance(base, nn.Conv2d)
        if self.convolution:
            self.stride, self.padding, self.dilation = base.stride, base.padding, base.dilation
        self.train(base.training)

    def forward(self, x):
        weight, bias = self.weight, self.bias
        if self.enabled:
            weight = self.full_weight.to(self.weight.dtype)
            bias = None if self.bias is None else self.full_bias.to(self.bias.dtype)
        return convolve(self, x, weight, bias) if self.convolution else functional.linear(x, weight, bias)


ADAPTED = (LoraLinear, FullCopy)


def target_names(model):
    """The full names of the adapted layers, found in the model and compared with the explicit list."""
    layers = model.language_model.model.layers
    prefix = "language_model.model.layers"
    names = [f"{prefix}.{i}.self_attn.{part}" for i in range(len(layers)) for part in ATTENTION]
    names += [f"{prefix}.{i}.mlp.{part}" for i in range(len(layers)) for part in MLP]
    pattern = re.compile(
        rf"{re.escape(prefix)}\.\d+\.(self_attn\.({'|'.join(ATTENTION)})|mlp\.({'|'.join(MLP)}))"
    )
    found = {
        name
        for name, module in model.named_modules()
        if pattern.fullmatch(name) and isinstance(module, (nn.Linear, LoraLinear))
    }
    if found != set(names) or not names:
        raise ValueError(f"The model's layers are not the target list: {sorted(found ^ set(names))[:5]}")
    if any("_mot_gen" in name or "vision" in name or name.startswith("fm_modules") for name in names):
        raise ValueError("A generation or vision layer is among the targets")
    return sorted(names)


def adapted(model):
    """{name: adapted layer}, sorted by name (the order of target_names)."""
    return dict(sorted((n, m) for n, m in model.named_modules() if isinstance(m, ADAPTED)))


def full_names(model, patterns):
    """The names of the layers that the patterns choose. Refuses what cannot be trained in full."""
    targets, chosen = set(target_names(model)), set()
    for pattern in patterns:
        found = [name for name, module in model.named_modules()
                 if fnmatch.fnmatchcase(name, pattern) and next(module.children(), None) is None
                 and next(module.parameters(recurse=False), None) is not None]  # fmt: skip
        if not found:
            raise ValueError(f"No layer with weights has a name like {pattern!r}")
        chosen.update(found)
    for name in chosen:
        module = model.get_submodule(name)
        if name in targets:
            raise ValueError(f"{name} has an adapter already")
        if type(module) is not nn.Linear and not plain_convolution(module):
            raise ValueError(f"{name} is a {type(module).__name__}: only linear and plain convolution layers")
        if "_mot_gen" in name or name.startswith("fm_modules") or module.weight.is_meta or not module.weight.numel():
            raise ValueError(f"{name} is no layer of the understanding model")
    return sorted(chosen)


def inject(model, seed, rank=RANK, alpha=ALPHA, full=()):
    """Freeze the model, exchange the target layers and return their names. The model object stays the same.

    full: patterns of the layers trained in full, see the top. The adapters are the same with and without them.
    """
    if adapted(model):
        raise ValueError("The model has adapters already")
    names = target_names(model)
    more = full_names(model, full)
    model.requires_grad_(False)
    generator = torch.Generator().manual_seed(seed)
    for name in names:
        parent, _, child = name.rpartition(".")
        base = model.get_submodule(name)
        if base.weight.is_meta or not base.weight.numel():
            raise ValueError(f"{name} has no weight")
        setattr(model.get_submodule(parent), child, LoraLinear(base, rank, alpha, generator))
    for name in more:
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, FullCopy(model.get_submodule(name)))
    names = sorted(names + more)
    if list(adapted(model)) != names:
        raise RuntimeError("The adapted layers are not the target list")
    trainable = {name for name, value in model.named_parameters() if value.requires_grad}
    if trainable != set(adapter_state(model)):
        raise RuntimeError("Something else than the adapters is trainable")
    return names


def adapter_state(model):
    """{full name: parameter} of the adapters."""
    return {
        f"{name}.{part}": getattr(module, part)
        for name, module in adapted(model).items()
        for part in module.parts
    }


def optimizer_groups(model, multiplier=1.0):
    """What the optimizer takes: the adapters, and as a second group the full copies with their factor of the rate."""
    state = adapter_state(model)
    full = [value for name, value in state.items() if ".full_" in name]
    if not full:
        return list(state.values())
    return [{"params": [value for name, value in state.items() if ".full_" not in name]},
            {"params": full, "lr_multiplier": multiplier}]  # fmt: skip


def trains_vision(model):
    """Whether the image features themselves need gradients."""
    return any(name.startswith("vision_model.") for name in adapted(model))


def switch(model, enabled):
    modules = adapted(model)
    if not modules:
        raise ValueError("The model has no adapters")
    for module in modules.values():
        module.enabled = enabled


@contextlib.contextmanager
def disabled(model):
    before = {name: module.enabled for name, module in adapted(model).items()}
    switch(model, False)
    try:
        yield
    finally:
        for name, module in adapted(model).items():
            module.enabled = before[name]


# ---------------------------------------------------------------- files


def description(model):
    modules, main = adapted(model), set(target_names(model))
    with_rank = [module for module in modules.values() if not isinstance(module, FullCopy)]
    (rank,) = {module.lora_A.shape[0] for module in with_rank}
    (scale,) = {module.scale for module in with_rank}
    more = sorted(modules.keys() - main)
    return {
        "format": FORMAT,
        "version": 1,
        "rank": rank,
        "alpha": rank * scale,
        "dropout": 0.0,
        "initialization": INITIALIZATION,
        "targets": [name for name in modules if name in main],
        **({"trained_in_full": more} if more else {}),
    }


def save(path, model, **more):
    """A safetensors file with the description, and what else is given, as JSON in its metadata."""
    state = {name: value.detach().cpu().contiguous() for name, value in adapter_state(model).items()}
    metadata = {**description(model), **more}
    save_file(state, str(path), metadata={key: json.dumps(value) for key, value in metadata.items()})


def read_description(path):
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = {key: json.loads(value) for key, value in (handle.metadata() or {}).items()}
    if metadata.get("format") != FORMAT or metadata.get("version") != 1:
        raise ValueError(f"{path} is no adapter of the native reader")
    return metadata


def load(path, model):
    """Read an adapter into a model that has adapters or none. Refuses other targets, rank, scale, names or shapes."""
    metadata = read_description(path)
    if metadata["targets"] != target_names(model):
        raise ValueError(f"{path} was made for another list of target layers")
    if not adapted(model):
        inject(model, 0, metadata["rank"], metadata["alpha"], metadata.get("trained_in_full", ()))
    own = description(model)
    if own.get("trained_in_full") != metadata.get("trained_in_full"):
        raise ValueError(f"{path} was made with other layers trained in full: {metadata.get('trained_in_full')}")
    if any(own[key] != metadata[key] for key in ("rank", "alpha", "dropout")):
        raise ValueError(f"{path} has another rank or alpha than the model's adapters")
    state = adapter_state(model)
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        if set(handle.keys()) != set(state):
            raise ValueError(f"{path} does not hold exactly the adapter tensors")
        values = {name: handle.get_tensor(name) for name in state}
    for name, value in values.items():
        if value.shape != state[name].shape or value.dtype != state[name].dtype:
            raise ValueError(f"{path}: {name} is {value.dtype} {tuple(value.shape)}")
    with torch.no_grad():
        for name, value in values.items():
            state[name].copy_(value)
    return metadata


# ---------------------------------------------------------------- records


def tensor_sha256(value):
    data = value.detach().contiguous().reshape(-1)
    return hashlib.sha256(data.view(torch.uint8).cpu().numpy()).hexdigest() if data.numel() else "empty"


def frozen_hashes(model):
    """{name: sha256} of every byte of every base parameter that is loaded (not on the meta device).

    One CPU thread, about 18 GB through sha256: the run logs the seconds.
    """
    own = set(adapter_state(model))
    return {
        name: tensor_sha256(value)
        for name, value in model.named_parameters()
        if name not in own and not value.is_meta
    }


def combined(hashes):
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def trainable_parameters(model, optimizer, base_sha256):
    """The content of reader_trainable_parameters.json."""
    state, groups = adapter_state(model), {}
    trainable = {name for name, value in model.named_parameters() if value.requires_grad}
    in_optimizer = [id(p) for group in optimizer.param_groups for p in group["params"]]
    if trainable != set(state) or sorted(in_optimizer) != sorted(id(p) for p in state.values()):
        raise RuntimeError("The trainable parameters, the adapters and the optimizer's parameters are not the same set")
    for name, value in model.named_parameters():
        if name in state:
            continue
        if name.startswith("language_model.") and "_mot_gen" not in name:
            place = name.split(".")
            group = "understanding layers" if "layers" in place else ".".join(place[:-1])
        elif name.startswith("vision_model."):
            group = "understanding vision tower"
        else:
            group = "generation only"
        entry = groups.setdefault(group, {"tensors": 0, "parameters": 0, "not_loaded_tensors": 0, "devices": []})
        entry["tensors"] += 1
        entry["parameters"] += value.numel()
        entry["not_loaded_tensors"] += value.is_meta or not value.numel()
        entry["devices"] = sorted({*entry["devices"], str(value.device)})
    names = {id(value): name for name, value in state.items()}
    return {
        "base_model_sha256": base_sha256,
        **description(model),
        "adapter_tensors": len(state),
        "adapter_parameters": sum(value.numel() for value in state.values()),
        "adapter_storages": len({value.untyped_storage().data_ptr() for value in state.values()}),
        "adapter_dtypes": sorted({str(value.dtype) for value in state.values()}),
        "adapter_shapes": {name: list(value.shape) for name, value in state.items()},
        "frozen_groups": groups,
        "optimizer_groups": [
            {
                **{key: value for key, value in group.items() if key != "params"},
                "tensors": [names[id(value)] for value in group["params"]],
            }
            for group in optimizer.param_groups
        ],
    }
