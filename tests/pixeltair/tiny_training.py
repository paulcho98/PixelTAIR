"""The real trainer on the miniature model, with small random loss networks. Also run by accelerate."""

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path[:0] = [str(Path(__file__).resolve().parents[2])]
sys.modules.setdefault("wandb", None)  # as scalesr/trainer.py does, before timm imports it

import torch
from forward import narrow_decoder
from omegaconf import OmegaConf
from recording import check_interventions, recorded
from torch import nn

import scalesr.losses.discriminator
import scalesr.losses.perceptual
import scalesr.trainer
from scalesr.losses.features import FeatureNetwork
from scalesr.losses.ocr import Recognizer, parseq


class SmallFeatures(FeatureNetwork):
    def __init__(self, path=None):
        torch.manual_seed(0)
        sizes = (3, 4, 8, 8)
        layers = [nn.Conv2d(a, b, 4, 4 if a == 3 else 2, 1) for a, b in zip(sizes, sizes[1:])]
        super().__init__(nn.ModuleList(layers), [4, 8, 8, 8])

    def extract(self, hidden):
        output = []
        for layer in self.model:
            hidden = layer(hidden).tanh()
            output.append(hidden)
        return output


def small_recognizer(checkpoint, device):
    torch.manual_seed(0)
    return Recognizer(parseq().to(device))


def small_networks():
    narrow_decoder()
    scalesr.losses.discriminator.DINOFeatures = SmallFeatures
    scalesr.losses.perceptual.ConvNeXtV2Features = SmallFeatures
    scalesr.trainer.load_recognizer = small_recognizer


def run(config, resume=False, keep=False):
    """Train the miniature model and return what recorded() saw."""
    small_networks()
    with recorded(config, keep) as record:
        scalesr.trainer.train(config, resume)
    return record


if __name__ == "__main__":
    settings = OmegaConf.load(sys.argv[1])
    result = run(settings, keep=True)
    check_interventions(settings, result)
    values = {name: getattr(result, name) for name in ("batches", "supervised", "steps")}
    values["sync"] = [entry["sync"] for entry in result.micro]
    torch.save(values, f"{sys.argv[1]}.{os.environ['RANK']}.pt")
