"""A randomly initialised miniature ScaleSR on disk, so that the real loaders run on a CPU."""

import json
import shutil
from pathlib import Path

import torch
import yaml
from forward import narrow_decoder
from omegaconf import OmegaConf

from scalesr.config import DEFAULTS
from scalesr.models.backbone import ScaleSR as Backbone
from scalesr.models.ves import VES
from scalesr.models.weights import add_lora, save_weights
from scalesr.third_party.sensenova_u1.configuration_neo_chat import NEOChatConfig

ROOT = Path(__file__).resolve().parents[2]
TOKENIZER = ROOT / "weights/SenseNova-U1.5-8B-MoT"
HIDDEN = 64


def polygon(x0, y0, x1, y1):
    top = [[x0 + (x1 - x0) * i / 7, y0] for i in range(8)]
    return top + [[x, y1] for x, _ in reversed(top)]


def quad(top_left, top_right, bottom_right, bottom_left):
    """Sixteen points of a slanted box: along the top in reading order, then back along the bottom."""

    def edge(start, stop):
        return [[a + (b - a) * i / 7 for a, b in zip(start, stop)] for i in range(8)]

    return edge(top_left, top_right) + edge(bottom_right, bottom_left)


ITEMS = [
    {"text": "HELLO", "polygon": polygon(40, 40, 120, 60)},
    {"text": "a much longer string", "polygon": polygon(200, 300, 400, 340)},
    {"text": "Cafe {x}", "polygon": polygon(300, 100, 380, 130)},
]


# Text over most of the image, so that its effect stands out from rounding noise.
DENSE = [
    {"text": f"{word} {row}", "polygon": polygon(20 + 250 * column, y, 240 + 250 * column, y + 60)}
    for row, y in enumerate(range(20, 480, 80))
    for column, word in enumerate(("LEFT", "right"))
]


def training_config(directory, **text):
    config = OmegaConf.merge(DEFAULTS, OmegaConf.load(ROOT / "configs/scalesr_train.yaml"))
    config.paths.base_model = str(directory)
    config.model.ves.hidden_size = HIDDEN
    config.model.ves.hidden = 16
    config.model.lora.rank = config.model.lora.alpha = 4
    config.text = {**config.text, **text}
    return config


def build(directory):
    """Write base/ and weights.safetensors (LoRA and VES, both non-trivial) to directory.

    A process that loads the result has to call narrow_decoder() first.
    """
    narrow_decoder()
    base, weights = Path(directory) / "base", Path(directory) / "weights.safetensors"
    torch.manual_seed(0)
    settings = json.loads((TOKENIZER / "config.json").read_text())
    settings["llm_config"].update(
        hidden_size=HIDDEN,
        intermediate_size=96,
        num_hidden_layers=3,
        max_window_layers=3,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=32,
    )
    settings["vision_config"].update(hidden_size=32, llm_hidden_size=HIDDEN)
    model = Backbone(NEOChatConfig(**settings))
    # At the default initialisation attention hardly changes the output: let the text matter.
    for layer in model.language_model.model.layers:
        layer.self_attn.v_proj.weight.data *= 10
        layer.self_attn.o_proj_mot_gen.weight.data *= 10
    model.fm_modules["fm_head"].conv2.weight.data *= 30
    model.to(torch.bfloat16).save_pretrained(base)
    (base / "config.json").write_text(json.dumps(settings))
    for name in ("vocab", "tokenizer_config", "added_tokens", "special_tokens_map"):
        shutil.copy(TOKENIZER / f"{name}.json", base)
    shutil.copy(TOKENIZER / "merges.txt", base)
    config = yaml.safe_load((ROOT / "configs/scalesr_train.yaml").read_text())["model"]
    config["lora"].update(rank=4, alpha=4)
    config["ves"].update(hidden_size=HIDDEN, hidden=16)
    model.requires_grad_(False)
    model = add_lora(model, config["lora"])
    ves = VES(HIDDEN, 16)
    with torch.no_grad():
        for name, value in model.named_parameters():
            if "lora_B" in name:
                value.normal_(std=0.05)
        ves.mlp[-1].weight.normal_(std=0.1)
    save_weights(weights, model, ves, {"format": "scalesr", "version": 1, **config})
    return base, weights
