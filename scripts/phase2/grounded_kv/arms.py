"""The four arms: which keys and values the candidate words of an image get, and the restoration with them."""

import hashlib

import frozen
import injection
import numpy as np
import reading
import torch
from PIL import Image
from rotary import Rotations
from spans import RULES

TEXT_ONLY, BLANK, CORRECT, WRONG = ARMS = (
    "text_only_kv",
    "matched_context_blank_image_kv",
    "correct_image_grounded_kv",
    "wrong_image_grounded_kv",
)
GROUNDED = ARMS[1:]
# reindexed: attach, attach + 1, ... in span order, as the stock path places a word (primary). native_index: the
# temporal index of the reading, with the rotary modules of the restoration path (secondary, needs a ruling).
POSITIONS = ("reindexed", "native_index")
SUFFIXES = {"quoted": "", "word": "__word_span", "reindexed": "", "native_index": "__native_index"}


def folder_name(arm, rule, position):
    """text_only_kv has neither a span nor a moved key: it exists once."""
    if arm not in ARMS or rule not in RULES or position not in POSITIONS:
        raise ValueError(f"Unknown: {arm}, {rule}, {position}")
    suffix = SUFFIXES[rule] + SUFFIXES[position]
    if arm == TEXT_ONLY and suffix:
        raise ValueError(f"{TEXT_ONLY} exists once, in the primary run")
    return arm + suffix


def pixels_sha256(image):
    """As in Phase-1's read_realtext.py: of the image before the reader enlarges it."""
    return hashlib.sha256(np.asarray(image.convert("RGB")).tobytes()).hexdigest()


def reference(name):
    """Phase-1's restoration of an image from the same candidates."""
    return frozen.HARD_STRINGS / "restored" / frozen.CELL / f"{name}.png"


def same_pixels(image, path):
    with Image.open(path) as other:
        return np.array_equal(np.asarray(image.convert("RGB")), np.asarray(other.convert("RGB")))


def load_pipeline(weights, device, base_model):
    """Phase-1's reading-capable pipeline, whose conditioner must have the settings of cell C4."""
    from scalesr.instances import text_config

    pipe, reader = frozen.phase1()["loader"].load_reading_pipeline(weights, device, "bind", base_model)
    wanted, found = text_config(frozen.load_oracle().CELLS[frozen.CELL]), pipe.model.conditioner.config
    if any(found[name] != wanted[name] for name in injection.SETTINGS):
        raise ValueError(f"The conditioner has other settings than cell {frozen.CELL}: {found}")
    if not pipe.model.lm_head.weight.numel():
        raise RuntimeError("The language-model head was emptied")
    return pipe, reader


class Prober:
    """rows, records, candidates and donors are dictionaries by image id."""

    def __init__(self, pipe, reader, rows, records, candidates, donors, images=None):
        """images: {id: PIL image given to the reader} for ids whose reading image is not low_quality(row["lq"])."""
        modules = frozen.phase1()
        self.pipe, self.reader, self.protocol = pipe, reader, modules["protocol"]
        self.rows, self.records, self.candidates, self.donors = rows, records, candidates, donors
        self.images, self.low_quality = images or {}, modules["low_quality_inputs"].low_quality
        self.rotations = Rotations(reader, modules["loader"].native_rotary)
        self.stock = pipe.model.conditioner
        self.injecting = injection.InjectingConditioner(self.stock)

    def recorded_image(self, name):
        """The image that the reader was given for an id; it must have the recorded hash."""
        image = self.images[name] if name in self.images else self.low_quality(self.rows[name]["lq"])
        if pixels_sha256(image) != self.records[name]["image_sha256"]:
            raise ValueError(f"{name}: the low-quality image is not the one that was read")
        return image

    def read(self, arm, name, **options):
        """The recorded answer of `name`, teacher-forced on the image of a grounded arm."""
        record = self.records[name]
        if arm not in GROUNDED or not record["finished"]:
            raise ValueError(f"{name}: nothing to force for {arm}")
        if arm == BLANK:
            image = reading.grey_image()
        else:
            image = self.recorded_image(name if arm == CORRECT else self.donors[name])
        forced = reading.teacher_forced(self.reader, image, record["token_ids"], self.protocol, **options)
        different = reading.prompt_differences(forced.record, record)
        if different:  # the images have one size, so every arm has the recorded prompt but for the pixels
            raise ValueError(f"{name}: not the recorded prompt (recorded, now): {different}")
        return forced

    def places(self, forced, name, rule, position="reindexed"):
        """(tokens, temporal index in the reading, temporal index in the restoration) of all span tokens, in order."""
        spans, device = [word["spans"][rule] for word in self.candidates[name]], forced.keys[0].device
        tokens = torch.tensor([index for span in spans for index in span], device=device)
        source = forced.first_index + tokens
        if position == "native_index":
            return tokens, source, source
        if position != "reindexed":
            raise ValueError(f"position must be one of {POSITIONS}")
        steps = torch.tensor([step for span in spans for step in range(len(span))], device=device)
        return tokens, source, self.stock.attach + steps

    def words(self, forced, name, rule, position="reindexed"):
        """GivenWords of the candidates of `name` from a forced reading."""
        tokens, source, target = self.places(forced, name, rule, position)
        words, ids = self.candidates[name], self.records[name]["token_ids"]
        with torch.inference_mode(), torch.autocast(tokens.device.type, enabled=False):
            keys = self.rotations.move([key[:, tokens] for key in forced.keys], source, target)
            values = [value[:, tokens] for value in forced.values]
        return injection.GivenWords(
            items=[{"text": word["text"], "polygon": word["polygon"]} for word in words],
            token_ids=[[ids[index] for index in word["spans"][rule]] for word in words],
            layers=[(key[None], value[None]) for key, value in zip(keys, values)],
        )

    def restore(self, row, given=None):
        """(image, record) of scripts/oracle_text.py's own run_row, with the stock conditioner or prepared words."""
        self.injecting.provider = given
        try:
            with injection.installed(self.pipe.model, self.stock if given is None else self.injecting):
                return frozen.load_oracle().run_row(self.pipe, frozen.CELL, row, 0)
        finally:
            self.injecting.provider = None

    def run(self, arm, row, rule="quoted", position="reindexed"):
        """One image of one arm: (image, record). Without candidates every arm takes the plain path without text."""
        folder_name(arm, rule, position)
        name, given, more = row["id"], None, {}
        if arm != TEXT_ONLY and row["instances"]:
            forced = self.read(arm, name)
            given = self.words(forced, name, rule, position)
            more = {
                "reading": {
                    **forced.agreement(),
                    "first_index": forced.first_index,
                    "seconds": forced.record["seconds"],
                    "donor": self.donors[name] if arm == WRONG else None,
                },
                "spans": [word["spans"][rule] for word in self.candidates[name]],
            }
        image, record = self.restore(row, given)
        return image, {**record, "arm": arm, **more}
