"""The processes of a training run on several cards (torchrun, one process per card), and what they exchange.

Every rank holds the whole model. An update's examples are those of the one-card run; rank r computes the ones with
index % world == r and adds up the gradient of (loss / all examples of the update). sum_gradients then adds the ranks'
sums, which is the one-card gradient, and clipping, AdamW and the schedule go on as on one card, on every rank alike.

Not DistributedDataParallel: its reducer wants one forward through the wrapped module per backward, while the training
forward enters the model in several places (NativeReader.read, language_model, replaced layer forwards); and with
accumulation it would average means, where the plain sum of the shares is the quantity itself.

Gradients go through NCCL (gloo on the CPU). Everything else (records, decisions, waiting for a long validation of rank 0)
goes through a second group on the CPU with a long timeout, so that no card operation is pending meanwhile. If a process
dies, torchrun ends the others.
"""

import datetime
import os

import torch

GRADIENTS_TIMEOUT = datetime.timedelta(minutes=30)
WAITING_TIMEOUT = datetime.timedelta(hours=4)  # longer than any validation: reading stops after one hour
BUCKET = 2**25  # elements of one summation, 128 MiB


class Alone:
    """One process: nothing is exchanged."""

    rank, world = 0, 1

    def gather(self, value):
        """The list of every rank's value, on every rank."""
        return [value]

    def share(self, value):
        """Rank 0's value, on every rank."""
        return value

    def wait(self):
        """Until every rank is here."""

    def sum_gradients(self, parameters):
        """.grad becomes the sum of all ranks' .grad, the same bits on every rank."""

    def close(self):
        pass


class Together(Alone):
    def __init__(self, device):
        import torch.distributed as distributed

        self.distributed, cuda = distributed, torch.device(device).type == "cuda"
        if cuda:
            torch.cuda.set_device(device)
        distributed.init_process_group("nccl" if cuda else "gloo", timeout=GRADIENTS_TIMEOUT)
        self.rank, self.world = distributed.get_rank(), distributed.get_world_size()
        self.cpu = distributed.new_group(backend="gloo", timeout=WAITING_TIMEOUT)

    def gather(self, value):
        values = [None] * self.world
        self.distributed.all_gather_object(values, value, group=self.cpu)
        return values

    def share(self, value):
        values = [value]
        self.distributed.broadcast_object_list(values, src=0, group=self.cpu)
        return values[0]

    def wait(self):
        self.gather(None)

    def sum_gradients(self, parameters):
        gradients = [value.grad for value in parameters]
        if any(value is None for value in gradients):
            raise RuntimeError("A trained parameter has no gradient")
        while gradients:
            part = [gradients.pop(0)]
            while gradients and sum(map(torch.numel, part)) + gradients[0].numel() <= BUCKET:
                part.append(gradients.pop(0))
            flat = torch.cat([value.reshape(-1) for value in part])
            self.distributed.all_reduce(flat)
            for value, summed in zip(part, flat.split([value.numel() for value in part])):
                value.copy_(summed.view_as(value))

    def close(self):
        self.distributed.destroy_process_group()


ALONE = Alone()


def start(device):
    """(group, device of this process). Under torchrun device names no index: "cuda" or "cpu"."""
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world == 1:
        return ALONE, "cuda:0" if device == "cuda" else device
    if device not in ("cuda", "cpu"):
        raise SystemExit(f"With {world} processes --device is cuda (one card per process), not {device}")
    if device == "cuda":
        device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
    return Together(device), device
