"""Two gloo processes, two accumulation steps each: the averaged OCR gradient against one batch."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from test_ocr import loss, split_batch  # noqa: E402
from torch.nn.parallel import DistributedDataParallel  # noqa: E402


def generator():
    torch.manual_seed(6)
    return torch.nn.Conv2d(3, 3, 3, padding=1)


def main():
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    source, target, instances = split_batch()
    reference = generator()
    terms, _ = loss()(reference(source), target, instances)
    sum(terms.values()).backward()
    # Rank 0 sees the images with 0 and 1 instances, rank 1 those with 7 and 3.
    model = DistributedDataParallel(generator())
    for step in range(2):
        part = slice(2 * rank + step, 2 * rank + step + 1)
        prediction = model(source[part])
        terms, _ = loss()(prediction, target[part], instances[part])
        # The other generator losses always reach the prediction; keep the graph the same here.
        ((sum(terms.values()) + 0 * prediction.sum()) / 2).backward()
    for actual, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-3, atol=1e-6)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
