"""The training stream of the native reader: presentation k is a function of (data, seed, k) alone. CPU only."""

import hashlib
import sys
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for folder in (ROOT, HERE):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import labels  # noqa: E402
from scalesr.data.satext import SATextDataset, degraded, ids_sha256, read_image  # noqa: E402

SALT = "native_reader_lq_lora"
# What the Phase-2 exclusion list must leave of the published annotation file, by the hash of the list.
EXPECTED = {
    "aa93c3020056944c77a8dfecb4a2e0d7d2ee72341b5ba18293462726817eedde": {
        "images": 117784,
        "excluded": 1711,
        "annotations_sha256": "56be3ad74759ff7b533edd2e2eac6be65a44485e2b757e766b2239b4e8465a0c",
    }
}


@contextmanager
def one_thread():
    """The degradation rounds differently with another number of CPU threads (scalesr/validation.py)."""
    threads, cv_threads = torch.get_num_threads(), cv2.getNumThreads()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        cv2.setNumThreads(cv_threads)


def low_quality(degradation, path, seed):
    """The 512x512 RGB image of 8-bit levels that build_dev_split.py stores as lq/ID.png for a seed."""
    with one_thread():
        full = degraded(degradation, read_image(path), seed)
        levels = full.add(1).mul(127.5).round().byte()
    return Image.fromarray(levels.permute(1, 2, 0).numpy())


def lq_seed(seed, epoch, name):
    text = f"{SALT}:{seed}:lq:{epoch}:{name}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big") >> 1


class ReaderData:
    """The crops that are trained on, and the k-th presentation of the endless stream over them."""

    def __init__(self, train_data, degradation, exclude_ids, exclude_ids_sha256, seed):
        if not exclude_ids or not exclude_ids_sha256:
            raise ValueError("The reader trains only with an exclusion list and its hash")
        self.dataset = SATextDataset(train_data, degradation, exclude_ids, exclude_ids_sha256)
        found = {
            "images": len(self.dataset),
            "excluded": self.dataset.excluded,
            "annotations_sha256": self.dataset.split["annotations_sha256"],
        }
        expected = EXPECTED.get(exclude_ids_sha256, found)
        if found != expected:
            raise ValueError(f"The split is {found}, not {expected}")
        self.seed = seed
        self.kept, self.quarantined = [], {}  # indexes into dataset.ids, which is sorted
        for index, name in enumerate(self.dataset.ids):
            reason = labels.target(self.dataset.instances(index)).quarantine
            if reason is None:
                self.kept.append(index)
            else:
                self.quarantined[name] = reason
        if not self.kept:
            raise ValueError("Every crop is quarantined")
        self.kept_ids = [self.dataset.ids[index] for index in self.kept]
        self.split = {
            "records": len(self.dataset) + self.dataset.excluded,
            "excluded": self.dataset.excluded,
            "before_quarantine": len(self.dataset),
            "quarantined": len(self.quarantined),
            "kept": len(self.kept),
            "annotations_sha256": self.dataset.split["annotations_sha256"],
            "exclude_ids_sha256": exclude_ids_sha256,
            "before_quarantine_ids_sha256": self.dataset.split["ids_sha256"],
            "quarantined_ids_sha256": ids_sha256(self.quarantined),
            "kept_ids_sha256": ids_sha256(self.kept_ids),
            "order": labels.VERSION,
        }
        self._permutation = (None, None)

    def permutation(self, epoch):
        if self._permutation[0] != epoch:
            generator = np.random.Generator(np.random.PCG64([self.seed, epoch]))
            self._permutation = (epoch, generator.permutation(len(self.kept)))
        return self._permutation[1]

    def presentation(self, k):
        if k < 0:
            raise IndexError(k)
        epoch, place = divmod(k, len(self.kept))
        index = self.kept[self.permutation(epoch)[place]]
        name = self.dataset.ids[index]
        seed = lq_seed(self.seed, epoch, name)
        wanted = labels.target(self.dataset.instances(index))
        return {
            "k": k,
            "epoch": epoch,
            "id": name,
            "seed": seed,
            "image": low_quality(self.dataset.degradation, self.dataset.directory / f"{name}.jpg", seed),
            "answer": wanted.answer,
            "records": wanted.records,
        }


class Presentations(torch.utils.data.Dataset):
    """Presentations start to stop - 1 in order, for DataLoader(..., batch_size=None, shuffle=False, num_workers=n)."""

    def __init__(self, data, start, stop):
        if not 0 <= start <= stop:
            raise ValueError(f"Not a range of presentations: {start} to {stop}")
        self.data, self.start, self.stop = data, start, stop

    def __len__(self):
        return self.stop - self.start

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self.data.presentation(self.start + index)
