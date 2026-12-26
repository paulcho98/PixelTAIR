import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, default_collate

from scalesr.data.dataset import isolated_cpu_rng
from scalesr.data.degradation import Degradation


def read_ids(path):
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def ids_sha256(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def source_image(name):
    """SA-Text ids are SOURCE_crop_N; crops of one source image can show the same text."""
    return name.rpartition("_crop_")[0] or name


def text_instances(record):
    return record["0"]["text_instances"]


def read_image(path):
    """[3, 512, 512] in [-1, 1]."""
    with Image.open(path) as source:
        image = source.convert("RGB")
    if image.size != (512, 512):
        raise ValueError(f"Expected a 512x512 image: {path} is {image.size}")
    return torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1) / 127.5 - 1


def degraded(degradation, hq, seed):
    """The low-quality version of an image that belongs to seed; global random numbers are kept."""
    array = hq.add(1).mul(0.5).clamp(0, 1).permute(1, 2, 0).contiguous().numpy()
    with isolated_cpu_rng(seed):
        return degradation.degrade_process(array)[0].mul(2).sub(1)


class SATextDataset(Dataset):
    """One 512x512 view per image of an SA-Text folder (restoration_dataset.json and images/).

    exclude_ids lists image ids; every crop of their source images is left out. exclude_ids_sha256,
    the hash of the sorted list, makes sure that it is the intended one. held_out maps the crops that
    are left out without being listed themselves to their instances, for validation.
    """

    def __init__(self, directory, degradation, exclude_ids=None, exclude_ids_sha256=None):
        self.directory = Path(directory) / "images"
        data = (Path(directory) / "restoration_dataset.json").read_bytes()
        annotations = hashlib.sha256(data).hexdigest()
        records = json.loads(data)
        del data
        listed = read_ids(exclude_ids) if exclude_ids else []
        if exclude_ids_sha256 is not None and ids_sha256(listed) != exclude_ids_sha256:
            raise ValueError(
                f"{exclude_ids} is not the list of data.exclude_ids_sha256: "
                f"{len(listed)} ids, hash {ids_sha256(listed)}"
            )
        excluded = set(listed)
        missing = sorted(excluded - records.keys())
        if missing:
            raise ValueError(f"{len(missing)} ids of {exclude_ids} are not in {directory}: {missing[:3]}")
        sources = {source_image(name) for name in excluded}
        self.ids = sorted(name for name in records if source_image(name) not in sources)
        if not self.ids:
            raise ValueError(f"No training images in {directory}")
        if excluded & set(self.ids) or sources & {source_image(name) for name in self.ids}:
            raise ValueError("An excluded image, or a crop of its source, is still in the training set")
        self.excluded = len(records) - len(self.ids)
        self.split = {
            "kind": "satext",
            "images": len(self.ids),
            "ids_sha256": ids_sha256(self.ids),
            "annotations_sha256": annotations,
        }
        self.held_out = {
            name: [
                {
                    "text": item["text"],
                    "polygon": np.asarray(item["polygon"], dtype=np.float32).reshape(16, 2),
                }
                for item in text_instances(records[name])
            ]
            for name in records.keys() - excluded - set(self.ids)
        }
        # Flat arrays instead of the parsed JSON: far smaller, and shared by the forked workers.
        self.texts, polygons, stops = [], [], [0]
        for name in self.ids:
            for item in text_instances(records[name]):
                self.texts.append(item["text"])
                polygons.append(np.asarray(item["polygon"], dtype=np.float32).reshape(16, 2))
            stops.append(len(self.texts))
        self.polygons = np.stack(polygons) if polygons else np.zeros((0, 16, 2), dtype=np.float32)
        self.stops = np.asarray(stops)
        self.degradation = Degradation(degradation)

    @property
    def paths(self):
        return [self.directory / f"{name}.jpg" for name in self.ids]

    def __len__(self):
        return len(self.ids)

    def instances(self, index):
        return [
            {"text": self.texts[i], "polygon": self.polygons[i]}
            for i in range(self.stops[index], self.stops[index + 1])
        ]

    def __getitem__(self, index):
        path = self.directory / f"{self.ids[index]}.jpg"
        hq = read_image(path)
        lq = degraded(self.degradation, hq, int(torch.randint(0, 2**31 - 1, ()).item()))
        return {
            "hq": hq[None],
            "lq": lq[None],
            "instances": self.instances(index),
            "id": self.ids[index],
        }


def collate_instances(samples):
    batch = default_collate([{"hq": sample["hq"], "lq": sample["lq"]} for sample in samples])
    batch["instances"] = [sample["instances"] for sample in samples]
    batch["id"] = [sample["id"] for sample in samples]
    return batch
