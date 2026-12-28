"""The training stream and the validation panel of reader version 2: stored inputs, one of three target rules. CPU only.

    data = v2_data.StoredData("preview", "abstain_unreadable", seed=123)         in place of data.ReaderData(...)
    panel = v2_data.DevelopmentPanel("preview", "abstain_unreadable")            in place of train.Panel(panel_rows())

StoredData is a data.ReaderData: presentation k is a function of (set, input, rule, seed, k) alone, epochs are the same
permutations (PCG64([seed, epoch]) over the crops in ascending id order, whatever the order of the manifest), and data.Presentations works on it. For equal set and seed, presentation k shows the
same crop, with the same stored degradation, for both inputs and all rules. Unlike the first run, a crop has the SAME
input in every epoch, enlarged with Lanczos. Everything a presentation reads is checked against its recorded hash.
"""

from pathlib import Path

import paths  # first: it puts this tree on the path

import numpy as np
from PIL import Image

import data as stream_data
import v2_common as common
import v2_targets
from scalesr.data.satext import ids_sha256


def instances_of(row):
    """The form of SATextDataset.instances, which labels.target takes."""
    return [{"text": word["text"], "polygon": np.asarray(word["polygon"], dtype=np.float32)} for word in row["instances"]]


def readability(images, image_input, rule, standard="recognizers", only_unseen=False):
    """(hash of the readings, {id: [bool per word]}); (None, None) for all_words, which needs no labels.

    standard: "recognizers", or "recognizers_or_trained_reader" (v2_reader_readable_rule.py), where only_unseen leaves the
    trained reader's labels off for crops that it was trained on; then the first value is a dictionary for the run's identity."""
    if standard != "recognizers":
        import v2_reader_readable_rule

        if standard not in v2_reader_readable_rule.STANDARDS or rule == v2_targets.ALL:
            raise ValueError(f"Not a standard for {rule}: {standard!r}")
        return v2_reader_readable_rule.union(images, image_input, only_unseen)
    if only_unseen:
        raise ValueError("only_unseen belongs to the standard recognizers_or_trained_reader")
    if rule == v2_targets.ALL:
        return None, None
    record, rows = images.product(f"readings_{image_input}")
    return record["sha256"], {name: [word["readable"] for word in row["words"]] for name, row in rows.items()}


class Crops:
    """What the trainer uses of data.ReaderData.dataset. It has no degradation: the inputs are stored."""

    def __init__(self, rows):
        self.rows, self.ids, self.excluded = rows, [row["id"] for row in rows], 0

    def __len__(self):
        return len(self.rows)

    def instances(self, index):
        return instances_of(self.rows[index])


class StoredData(stream_data.ReaderData):
    def __init__(self, image_input, targets, seed, folder=None, standard="recognizers", only_unseen=False):
        if image_input not in common.INPUTS or targets not in v2_targets.RULES:
            raise ValueError(f"Input {image_input!r}, targets {targets!r}: not of {common.INPUTS}, {v2_targets.RULES}")
        images = common.ImageSet(folder or common.FOLDER / common.TRAINING)
        self.images, self.image_input, self.targets, self.seed = images, image_input, targets, seed
        record, self.previews = images.product("previews") if image_input == "preview" else (None, None)
        readings_sha256, self.readable = readability(images, image_input, targets, standard, only_unseen)
        more = {"readability": readings_sha256} if standard != "recognizers" else {}  # the default leaves split as it was
        readings_sha256 = more["readability"]["readings_sha256"] if more else readings_sha256
        self.dataset, self.quarantined = Crops(images.rows), {}
        self.kept = sorted(range(len(images.ids)), key=images.ids.__getitem__)  # indexes into dataset.ids
        self.kept_ids = [images.ids[index] for index in self.kept]
        self.split = {
            "set": str(images.folder), "manifest_sha256": images.manifest_sha256, "input": image_input, "targets": targets,
            "previews_sha256": record and record["sha256"], "readings_sha256": readings_sha256,
            "enlargement": "Lanczos, scalesr.infer.resize_input", "kept": len(self.kept),
            "kept_ids_sha256": ids_sha256(self.kept_ids), "order": v2_targets.labels.VERSION, **more,
        }  # fmt: skip
        self._permutation = (None, None)
        for index in self.kept:
            if self.target(index).answer is None:
                raise ValueError(f"{self.dataset.ids[index]} is quarantined and does not belong into a training set")

    def target(self, index):
        readable = self.readable and self.readable[self.dataset.ids[index]]
        return v2_targets.target(self.dataset.instances(index), self.targets, readable)

    def presentation(self, k):
        if k < 0:
            raise IndexError(k)
        epoch, place = divmod(k, len(self.kept))
        index = self.kept[self.permutation(epoch)[place]]
        row, wanted = self.dataset.rows[index], self.target(index)
        with stream_data.one_thread():
            image = Image.fromarray(common.input_image(self.images, row, self.image_input, self.previews))
        return {"k": k, "epoch": epoch, "id": row["id"], "seed": row["seed"], "image": image,
                "answer": wanted.answer, "records": wanted.records}  # fmt: skip


class DevelopmentPanel:
    """train.Panel (rows, images, targets) for one input and rule: the 64 panel images in panel order, the same true words
    (rows) for every input and rule. The low-quality images are those of the first run's validation, pixel by pixel.
    limit: the first N images. readable: {id: [bool per word]} in this input, for v2_targets.by_readability; None if there
    are no readings of it. standard: as in readability; also for `readable`, so for the numbers by readability.
    The 5 images with a phrase annotation have a target without answer, as in train.Panel."""

    def __init__(self, image_input, targets, limit=None, folder=None, rows=None, standard="recognizers"):
        import panel

        images = common.ImageSet(folder or common.FOLDER / common.DEVELOPMENT)
        self.rows = (panel.panel_rows() if rows is None else rows)[:limit]
        own = {row["id"]: row for row in images.rows}
        previews = images.product("previews")[1] if image_input == "preview" else None
        needed = targets != v2_targets.ALL or Path(images.folder / f"readings_{image_input}.json").is_file()
        self.readable = readability(images, image_input, v2_targets.ABSTAIN, standard)[1] if needed else None
        self.images, self.targets = [], []
        for row in self.rows:
            mine = own[row["id"]]
            if [w["text"] for w in mine["instances"]] != [w["text"] for w in row["instances"]]:
                raise ValueError(f"{row['id']}: the set has other words than the manifest")
            self.images.append(Image.fromarray(common.input_image(images, mine, image_input, previews)))
            self.targets.append(v2_targets.target(instances_of(mine), targets, self.readable and self.readable[row["id"]]))
