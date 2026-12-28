from contextlib import contextmanager

import numpy as np
import torch
from torch.nn import functional as F

from scalesr.instances import eligible_text, polygon_points, self_intersects
from scalesr.third_party.parseq.model import PARSeq
from scalesr.third_party.parseq.tokenizer import Tokenizer

CROP = (32, 128)
MAX_LENGTH = 25
CHARSET = (
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
)


def inset(fractions, length):
    """Distances along length, kept half a pixel off both ends: resizing repeats edge pixels."""
    margin = np.minimum(0.5, length / 2)
    return np.clip(fractions * length, margin, length - margin)


def along(polyline, fractions):
    """Points at the given fractions of the arc length of a polyline, half a pixel off its ends."""
    lengths = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
    distance = np.concatenate(([0.0], lengths.cumsum()))
    if distance[-1] == 0:
        return np.repeat(polyline[:1], len(fractions), 0)
    keep = np.concatenate(([True], lengths > 0))
    return np.stack(
        [np.interp(inset(fractions, distance[-1]), distance[keep], axis[keep]) for axis in polyline.T],
        -1,
    )


def crop_points(polygon, size=CROP):
    """[rows, columns, xy] sampling points of a polygon in continuous pixel coordinates."""
    points = polygon_points(polygon)
    if len(points) < 4 or len(points) % 2:
        raise ValueError("A crop polygon needs as many points along the top as along the bottom")
    half = len(points) // 2
    u, v = ((np.arange(count) + 0.5) / count for count in (size[1], size[0]))
    top, bottom = along(points[:half], u), along(points[half:][::-1], u)
    height = np.linalg.norm(bottom - top, axis=1)
    v = inset(v[:, None], height) / np.maximum(height, np.finfo(np.float64).tiny)
    return top[None] + v[..., None] * (bottom - top)[None]


def rectified_crops(images, polygons, size=CROP):
    """Differentiable rectified crops, [N, C, *size] in float32, in the order of polygons.

    images: [B, C, H, W], values are only interpolated (the recognizer expects [-1, 1]).
    polygons: list of (batch_index, points); points is [2m, 2] (x, y) in pixels of images, m points
    along the top edge in reading order, then m along the bottom edge in reverse (SA-Text: m = 8).
    A coordinate x lies in pixel floor(x), so a box [x0, y0, x1, y1] reads columns x0..x1-1 only and
    equals the bilinear resize of that box: samples stay on the pixel centres inside the edges.
    """
    height, width = images.shape[-2:]
    if not polygons:
        return images.new_zeros((0, images.shape[1], *size), dtype=torch.float32)
    scale = np.array([2 / width, 2 / height])
    order, crops = [], []
    with torch.autocast(images.device.type, enabled=False):
        for index in sorted({int(batch) for batch, _ in polygons}):
            numbers = [n for n, (batch, _) in enumerate(polygons) if int(batch) == index]
            grid = np.concatenate([crop_points(polygons[n][1], size) for n in numbers]) * scale - 1
            grid = torch.from_numpy(grid).to(device=images.device, dtype=torch.float32)
            sampled = F.grid_sample(
                images[index : index + 1].float(),
                grid[None],
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )[0]
            crops.append(sampled.unflatten(1, (len(numbers), size[0])).transpose(0, 1))
            order.extend(numbers)
    return torch.cat(crops)[torch.tensor(order).argsort().to(images.device)]


@contextmanager
def strict_float32():
    """No TF32 for the recognizer, whatever the training or evaluation around it allows."""
    matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
    precision, allowed = torch.get_float32_matmul_precision(), (matmul.allow_tf32, cudnn.allow_tf32)
    try:
        if allowed[0]:
            matmul.allow_tf32 = False
        cudnn.allow_tf32 = False
        yield
    finally:
        cudnn.allow_tf32 = allowed[1]
        if allowed[0]:
            matmul.allow_tf32 = True
            if precision == "medium":
                torch.set_float32_matmul_precision(precision)


class Recognizer:
    """Frozen PARSeq in float32; crops are [N, 3, 32, 128] in [-1, 1], as PARSeq was trained."""

    def __init__(self, model):
        self.model = model.float().requires_grad_(False).eval()
        self.tokenizer = Tokenizer(CHARSET)

    def can_encode(self, text):
        return 0 < len(text) <= MAX_LENGTH and all(char in CHARSET for char in text)

    @strict_float32()
    def features(self, crops):
        with torch.autocast(crops.device.type, enabled=False):
            return self.model.encode(crops.float())

    @strict_float32()
    def ce_from_features(self, memory, texts):
        """Teacher-forced left-to-right cross-entropy, averaged over characters and end token."""
        tokenizer = self.tokenizer
        tokens = tokenizer.encode(texts, memory.device)
        source, target = tokens[:, :-1], tokens[:, 1:]
        steps = source.shape[1]
        ahead = torch.ones(steps, steps, dtype=torch.bool, device=memory.device).triu(1)
        padding = (source == tokenizer.pad_id) | (source == tokenizer.eos_id)
        with torch.autocast(memory.device.type, enabled=False):
            hidden = self.model.decode(
                source, memory.float(), ahead, padding, tgt_query_mask=ahead
            )
            logits = self.model.head(hidden)
            losses = F.cross_entropy(
                logits.transpose(1, 2), target, ignore_index=tokenizer.pad_id, reduction="none"
            )
        return losses.sum(1) / (target != tokenizer.pad_id).sum(1)

    def ce(self, crops, texts):
        """Cross-entropy per crop, [N]."""
        if len(crops) != len(texts):
            raise ValueError("Expected one text per crop")
        if not all(self.can_encode(text) for text in texts):
            raise ValueError("A text has characters or a length that PARSeq cannot encode")
        if not len(texts):
            return crops.new_zeros(0, dtype=torch.float32)
        return self.ce_from_features(self.features(crops), texts)

    @torch.no_grad()
    @strict_float32()
    def read(self, crops, chunk=256):
        texts = []
        for part in crops.split(chunk) if len(crops) else ():
            with torch.autocast(part.device.type, enabled=False):
                logits = self.model(self.tokenizer, part.float())
            texts.extend(self.tokenizer.decode(logits.softmax(-1))[0])
        return texts


def parseq():
    return PARSeq(
        num_tokens=len(CHARSET) + 3,
        max_label_length=MAX_LENGTH,
        img_size=CROP,
        patch_size=(4, 8),
        embed_dim=384,
        enc_num_heads=6,
        enc_mlp_ratio=4,
        enc_depth=12,
        dec_num_heads=12,
        dec_mlp_ratio=4,
        dec_depth=1,
        decode_ar=True,
        refine_iters=1,
        dropout=0.1,
    )


def load_recognizer(checkpoint, device):
    model = parseq()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return Recognizer(model.to(device))


class Gate:
    """Chooses, per image, the supervised instances out of the common OCR set, and keeps the record.

    The common set E is what OCRLoss supervises without a gate. It does not depend on the gate.
        all: E
        hinted: the instances of E that the model is conditioned on
        random_matched: as many instances of E, drawn with rng whichever of them are hinted
    hinted holds, per image, the positions in its list of annotations of the instances that the model
    is conditioned on; common and supervised are given in the same way, eligible is the number of
    instances before the cap.
    """

    def __init__(self, name, hinted, rng):
        self.name, self.hinted, self.rng = name, hinted, rng

    def __call__(self, eligible, common):
        """The supervised ones of common; both are lists of (image, position)."""
        images = range(len(self.hinted))
        self.eligible = [sum(image == n for image, _ in eligible) for n in images]
        self.common = [[place for image, place in common if image == n] for n in images]
        self.guided = [
            [place for place in places if place in hinted]
            for places, hinted in zip(self.common, self.hinted)
        ]
        if self.name == "all":
            self.supervised = self.common
        elif self.name == "hinted":
            self.supervised = self.guided
        elif self.name == "random_matched":
            self.supervised = [
                sorted(self.rng.sample(places, len(guided)))
                for places, guided in zip(self.common, self.guided)
            ]
        else:
            raise ValueError(f"Unknown loss.ocr.gate: {self.name}")
        return {(n, place) for n in images for place in self.supervised[n]}


class OCRLoss:
    def __init__(self, config, recognizer):
        self.config = config
        self.recognizer = recognizer

    def usable(self, instance):
        return (
            eligible_text(instance["text"])
            and self.recognizer.can_encode(instance["text"])
            and not self_intersects(instance["polygon"])
        )

    def limit(self, polygons, rng):
        """Indexes of at most max_instances polygons per image, a random subset where needed."""
        kept = []
        for image in sorted({index for index, _ in polygons}):
            numbers = [n for n, (index, _) in enumerate(polygons) if index == image]
            if len(numbers) > self.config["max_instances"]:
                numbers = sorted(rng.sample(numbers, self.config["max_instances"]))
            kept.extend(numbers)
        return kept

    def __call__(self, prediction, target, instances, rng, gate=None):
        """Weighted loss terms, and the instance counts: eligible, after the cap, hinted, supervised.

        A term is the sum over the supervised instances divided by the number of images, so that an
        instance weighs the same whatever else is in its micro-batch, on its rank or in the step.
        Without a gate every instance after the cap is supervised, whatever loss.ocr.gate says.
        """
        if len(instances) != len(prediction):
            raise ValueError("Expected one list of instances per image")
        polygons, texts, places = [], [], []
        for index, items in enumerate(instances):
            for place, item in enumerate(items):
                if self.usable(item):
                    polygons.append((index, item["polygon"]))
                    texts.append(item["text"])
                    places.append((index, place))
        size = tuple(self.config["crop"])
        with torch.no_grad():
            real = rectified_crops(target, polygons, size)
            keep = range(len(texts))
            if self.config["require_gt_readable"] and texts:
                read = self.recognizer.read(real)
                keep = [n for n in keep if read[n] == texts[n]]
            eligible = [places[n] for n in keep]
            keep = [keep[n] for n in self.limit([polygons[n] for n in keep], rng)]
            common = [places[n] for n in keep]
            if gate is not None:
                supervised = gate(eligible, common)
                keep = [n for n in keep if places[n] in supervised]
            real = real[torch.tensor(keep, dtype=torch.long, device=real.device)]
            polygons, texts = [polygons[n] for n in keep], [texts[n] for n in keep]
        items = {
            f"ocr_{name}": prediction.new_zeros((), dtype=torch.float32) for name in ("ce", "feat")
        }
        counts = {
            "ocr_eligible": torch.tensor(float(len(eligible))),
            "ocr_set": torch.tensor(float(len(common))),
            "ocr_count": torch.tensor(float(len(texts))),
        }
        if gate is not None:
            counts["ocr_hinted"] = torch.tensor(float(sum(map(len, gate.guided))))
        if not texts:
            return items, counts
        images = len(prediction)
        features = self.recognizer.features(rectified_crops(prediction, polygons, size))
        if self.config["ce"] > 0:
            loss = self.recognizer.ce_from_features(features, texts).sum() / images
            items["ocr_ce"] = loss * self.config["ce"]
        if self.config["feat"] > 0:
            with torch.no_grad():
                reference = self.recognizer.features(real)
            loss = (features - reference).abs().flatten(1).mean(1).sum() / images
            items["ocr_feat"] = loss * self.config["feat"]
        return items, counts
