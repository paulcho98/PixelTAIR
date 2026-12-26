"""Restores held-out images during training and measures the text in them. Trains nothing.

The images are the crops that training leaves out because a test image is another crop of the same
photo, without the test images themselves. Their low-quality inputs are made once and read from a file:
the degradation rounds differently with another number of CPU threads.
"""

import hashlib
import logging
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from scalesr.checkpoint import random_state, restore_random_state
from scalesr.data.satext import degraded, read_image
from scalesr.logbook import peak_memory
from scalesr.losses.objectives import lowpass
from scalesr.losses.ocr import OCRLoss, rectified_crops
from scalesr.models.training import predict

SEED = 20251224  # of the low-quality inputs


def inputs_sha256(images):
    digest = hashlib.sha256()
    for name in sorted(images):
        digest.update(images[name].numpy().tobytes())
    return digest.hexdigest()


def build_inputs(dataset, path):
    """Degrade the held-out images of dataset, as the training does, into a new file; its hash."""
    if torch.get_num_threads() != 1:
        raise ValueError("The inputs have to be made with a single CPU thread")
    path, images = Path(path), {}
    if path.exists():
        raise ValueError(f"{path} exists")
    for name in sorted(dataset.held_out):
        target = read_image(dataset.directory / f"{name}.jpg")
        seed = int.from_bytes(hashlib.sha256(f"{SEED}:{name}".encode()).digest()[:4], "big") >> 1
        images[name] = degraded(dataset.degradation, target, seed)
    levels = {name: image.add(1).mul(127.5).round().byte().contiguous() for name, image in images.items()}
    assert all(torch.equal(from_levels(levels[name]), images[name]) for name in images)
    partial = path.with_name(f"{path.name}.partial")
    save_file(levels, partial)
    os.replace(partial, path)
    return inputs_sha256(images)


def from_levels(image):
    """Bytes as the degradation returns them, in [-1, 1]."""
    return (image.float() / 255.0).mul(2).sub(1)


def load_inputs(path, sha256):
    """{image id: low-quality input}, refused unless they are the ones with this hash."""
    images = {name: from_levels(image) for name, image in load_file(path).items()}
    found = inputs_sha256(images)
    if found != sha256:
        raise ValueError(f"{path} has other validation inputs than validation.inputs_sha256: {found}")
    return images


@contextmanager
def untouched_random_state():
    """Whatever is drawn inside, training continues with the numbers it would have had."""
    state = random_state()
    try:
        yield
    finally:
        restore_random_state(state)


@contextmanager
def evaluation(model):
    """Everything in eval mode, and afterwards every module as it was.

    That includes the buffers: the vision encoder creates some in its first forward, and DDP, which
    broadcasts them, needs the same ones in every process while only one of them validates.
    """
    before = [(module, module.training, dict(module._buffers)) for module in model.modules()]
    try:
        model.eval()
        yield
    finally:
        for module, training, buffers in before:
            module.training = training
            module._buffers.clear()
            module._buffers.update(buffers)


@contextmanager
def weights_of(parameters, values):
    """The model with other values. The tensors are exchanged, not copied, and put back as they were."""
    own = [parameter.data for parameter in parameters]
    try:
        for parameter, value in zip(parameters, values, strict=True):
            parameter.data = value.to(device=parameter.device, dtype=parameter.dtype)
        yield
    finally:
        for parameter, value in zip(parameters, own):
            parameter.data = value


def edit_distance(first, second):
    row = list(range(len(second) + 1))
    for i, a in enumerate(first, 1):
        above, row[0] = row[0], i
        for j, b in enumerate(second, 1):
            above, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, above + (a != b))
    return row[-1]


def text_scores(read, texts):
    """Share of words read exactly, with case, and wrong characters per character."""
    errors = sum(edit_distance(a, b) for a, b in zip(read, texts, strict=True))
    return {
        "word_accuracy": sum(a == b for a, b in zip(read, texts)) / len(texts),
        "character_error_rate": errors / sum(map(len, texts)),
    }


def psnr(output, target, mask=None):
    """Of images in [-1, 1], in dB for a peak of 1; with a mask of its pixels only."""
    error = (output.clamp(-1, 1) - target).square().mean(0) / 4
    error = error.mean() if mask is None else error[mask].mean()
    return -10 * error.clamp_min(1e-10).log10().item()


def box_mask(polygons, size):
    canvas = np.zeros(size, dtype=np.uint8)
    for polygon in polygons:
        cv2.fillPoly(canvas, [np.floor(polygon).astype(np.int32)], 1)
    return torch.from_numpy(canvas.astype(bool))


def pixels(image):
    """[3, H, W] in [-1, 1] as [H, W, 3] bytes."""
    return image.clamp(-1, 1).add(1).mul(127.5).round().byte().permute(1, 2, 0).cpu().numpy()


class Validation:
    def __init__(self, config, dataset, inputs, recognizer, perceptual, cards, output):
        self.config, self.device, self.output = config, cards[0], output / "validation"
        self.recognizer, self.perceptual = recognizer, perceptual
        self.ocr = OCRLoss(config.loss.ocr, recognizer)
        self.devices = [card for card in cards if card.type == "cuda"]
        if not inputs or inputs.keys() != dataset.held_out.keys():
            raise ValueError("validation.inputs is not made from the held-out images of this data set")
        self.ids = sorted(inputs)[: config.validation.images]
        self.instances = [dataset.held_out[name] for name in self.ids]
        self.usable = [[i for i in items if self.ocr.usable(i)] for items in self.instances]
        self.texts = [item["text"] for items in self.usable for item in items]
        if not self.texts:
            raise ValueError("The validation images have no text that the recognizer can read")
        self.targets = [read_image(dataset.directory / f"{name}.jpg") for name in self.ids]
        self.inputs = [inputs[name] for name in self.ids]
        with_text = [n for n, items in enumerate(self.usable) if items]
        count = min(config.validation.pictures, len(with_text))
        self.pictures = [with_text[len(with_text) * n // count] for n in range(count)]
        self.references = {}
        for name, images in (("input", self.inputs), ("ground_truth", self.targets)):
            for key, value in text_scores(self.read(images), self.texts).items():
                self.references[f"validation/{name}/{key}"] = value
        for key, value in self.fidelity(self.inputs).items():
            self.references[f"validation/input/{key}"] = value

    def subject(self, parameters):
        """What a validation is of: the weights, the images and what is measured."""
        digest = hashlib.sha256()
        for parameter in parameters:
            digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy())
        options = self.config.validation
        settings = {"images": len(self.ids), "weights": options.weights}
        return {**settings, "inputs": options.inputs_sha256, "model": digest.hexdigest()}

    def crops(self, number, image):
        polygons = [(0, item["polygon"]) for item in self.usable[number]]
        return rectified_crops(image[None].to(self.device), polygons)

    def read(self, images):
        return self.recognizer.read(torch.cat([self.crops(n, image) for n, image in enumerate(images)]))

    def fidelity(self, images):
        whole, boxes = [], []
        for image, target, items in zip(images, self.targets, self.usable):
            whole.append(psnr(image.cpu(), target))
            if items:
                mask = box_mask([item["polygon"] for item in items], target.shape[-2:])
                boxes.append(psnr(image.cpu(), target, mask))
        return {"psnr": sum(whole) / len(whole), "psnr_text_boxes": sum(boxes) / len(boxes)}

    def terms(self, number, prediction, auxiliary, target):
        """The terms of generator_losses that need no discriminator, weighted as there."""
        loss = self.config.loss
        low = F.l1_loss(lowpass(prediction, loss.lowpass), lowpass(target, loss.lowpass))
        values = {
            "perceptual": self.perceptual(prediction, target) * loss.perceptual,
            "low_l1": low * loss.low_l1,
            "ves": auxiliary * loss.ves,
        }
        if loss.ocr.ce > 0 or loss.ocr.feat > 0:
            items = [self.instances[number]]
            values.update(self.ocr(prediction, target, items, random.Random(number))[0])
        return {name: value.item() for name, value in values.items()}

    def measure(self, model, input_ids, with_text):
        outputs, sums = [], {}
        for number, (low, target) in enumerate(zip(self.inputs, self.targets)):
            low, target = low[None].to(self.device), target[None].to(self.device)
            instances = [self.instances[number]] if with_text else None
            prediction, auxiliary = predict(model, input_ids, low, target, instances)
            for name, value in self.terms(number, prediction, auxiliary, target).items():
                sums[name] = sums.get(name, 0) + value
            outputs.append(prediction[0].cpu())
        scores = {**text_scores(self.read(outputs), self.texts), **self.fidelity(outputs)}
        return outputs, {**scores, **{f"loss_{n}": v / len(outputs) for n, v in sums.items()}}

    def strips(self, step, columns):
        """One picture per chosen image: input, every output, ground truth, from left to right.

        In a folder of their own, also if this step was validated before: the record refers to those.
        """
        if not self.pictures:
            return {}
        result, number = {}, 1
        folder = first = self.output / f"step-{step:04d}"
        while folder.exists():
            number += 1
            folder = first.with_name(f"{first.name}.{number}")
        folder.mkdir(parents=True)
        caption = " | ".join(columns)
        for number in self.pictures:
            strip = np.concatenate([pixels(images[number]) for images in columns.values()], 1)
            path = folder / f"{self.ids[number]}.jpg"
            Image.fromarray(strip).save(path, quality=92)
            result[f"validation_images/{self.ids[number]}"] = (path, caption)
        return result

    @torch.no_grad()
    def __call__(self, model, input_ids, parameters, ema, step):
        """Values and pictures of this step. Model, weights and random numbers are as before."""
        start, chosen = time.perf_counter(), self.config.validation.weights
        for device in self.devices:
            torch.cuda.reset_peak_memory_stats(device)
        values, columns = dict(self.references), {"input": self.inputs}
        with untouched_random_state(), evaluation(model):
            for name, tensors in (("ema", ema.shadow), ("trained", [p.data for p in parameters])):
                if chosen not in ("both", name):
                    continue
                with weights_of(parameters, tensors):
                    for with_text in (False, True) if self.config.text.mode != "none" else (False,):
                        condition = "with_text" if with_text else "no_text"
                        outputs, scores = self.measure(model, input_ids, with_text)
                        columns[f"{name} weights, {condition.replace('_', ' ')}"] = outputs
                        values.update(
                            {f"validation/{name}_weights/{condition}/{k}": v for k, v in scores.items()}
                        )
        try:
            pictures = self.strips(step, {**columns, "ground truth": self.targets})
        except OSError as problem:
            self.pictures, pictures = [], {}
            logging.getLogger("scalesr").warning(
                "Validation pictures are switched off, training goes on: %s", problem
            )
        values["validation/seconds"] = time.perf_counter() - start
        return {**values, **peak_memory(self.devices, "validation/memory")}, pictures
