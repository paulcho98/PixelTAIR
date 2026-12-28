"""Reading with the frozen protocol, and what one reading needs: memory of its two phases, its first logits."""

import contextlib

import paths
import torch


def read_image(reader, image, **overrides):
    """Phase-1's raw record (answer, token_ids, finished, counts, times) of a PIL image.

    overrides replace parts of the frozen protocol: max_new_tokens, question, reader_scale, ...
    """
    protocol = paths.phase1("protocol")
    settings = {**protocol.PROMPT, "reader_scale": protocol.reader_scale(), **overrides}
    return reader.native.read(image, **settings)


def prediction(image_id, record):
    """{"id", "status", "words"} by Phase-1's parser."""
    return paths.phase1("protocol").prediction(image_id, record)


@contextlib.contextmanager
def observed(reader):
    """Watches one reading through hooks that change nothing. Yields a dictionary that afterwards holds
    first_logits (of the first generated position, on the CPU) and, on a card, peaks of prefill and decoding."""
    cuda = reader.device.type == "cuda"
    found, passes = {}, []

    def peaks():
        value = {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(reader.device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(reader.device),
        }
        torch.cuda.reset_peak_memory_stats(reader.device)
        return value

    def after(module, inputs, output):
        passes.append(None)
        if len(passes) == 1:
            found["first_logits"] = output.logits[0, -1].detach().to("cpu", copy=True)
            if cuda:
                found["prefill"] = peaks()

    if cuda:
        torch.cuda.reset_peak_memory_stats(reader.device)
    handle = reader.model.language_model.register_forward_hook(after)
    try:
        yield found
    finally:
        handle.remove()
    found["forward_passes"] = len(passes)
    if cuda:
        found["decoding"] = peaks()
