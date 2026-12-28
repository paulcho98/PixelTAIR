"""The real trainer on the miniature model, with small random loss networks. Also run by accelerate.

    torch.distributed.run ... tiny_training.py CONFIG [smoke | other_instances]

smoke: the whole GPU smoke of a phase 2 cell. other_instances: a fault, the model is given the
instances in reverse order, which the recorder has to notice.
"""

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
from torch.nn.parallel import DistributedDataParallel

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


class CopyingDDP(DistributedDataParallel):
    """Inputs are treated as on a card: DDP then rebuilds the lists and dictionaries among them."""

    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        self.device_ids = [0]  # of the device type of the model, here the CPU


def in_one_of_several_processes(settings, mode=None):
    """What a process of torch.distributed.run does."""
    torch.nn.parallel.DistributedDataParallel = CopyingDDP  # where accelerate looks it up
    if mode == "smoke":
        import gpu_training

        small_networks()
        gpu_training.check_split = lambda dataset, digest: None
        gpu_training.smoke(settings, "cpu", resumable=False)
        return
    if mode == "other_instances":
        predict = scalesr.trainer.predict

        def reversed_instances(model, ids, lq, hq, instances):
            return predict(model, ids, lq, hq, [items[::-1] for items in instances])

        scalesr.trainer.predict = reversed_instances
    result = run(settings, keep=True)
    assert result.copied, "the instances were not copied: this is not the layout of the cards"
    check_interventions(settings, result)
    values = {name: getattr(result, name) for name in ("batches", "supervised", "steps")}
    values["sync"] = [entry["sync"] for entry in result.micro]
    torch.save(values, f"{sys.argv[1]}.{os.environ['RANK']}.pt")


if __name__ == "__main__":
    in_one_of_several_processes(OmegaConf.load(sys.argv[1]), *sys.argv[2:])
