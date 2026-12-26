"""Where the time of a restoration goes with text: reading the text, and generating the image.

Run from a frozen copy: python <this file> <manifest>. Released weights, bfloat16, one GPU, eight real
images. Every number is the fastest of 15 repetitions, so other people's load does not enter.
"""

import statistics
import sys
import time
from pathlib import Path

sys.path[:0] = ["tests/pixeltair", "."]

import torch  # noqa: E402
from checks import GRID, Checks, prompt_prefix_cache  # noqa: E402
from gpu_conditioning import real_images  # noqa: E402

from scalesr.pipeline import ScaleSR  # noqa: E402

device = "cuda:0"
base, weights = Path("weights/SenseNova-U1.5-8B-MoT").resolve(), Path("weights/ScaleSR-LoRA/scalesr_v1.safetensors").resolve()
pipe = ScaleSR.from_pretrained(weights, device=device, base_model=base, compile=False, text={"mode": "branch"})
c = Checks(pipe.model, pipe.input_ids, 0.05)
pixels, instances = real_images(Path(sys.argv[1]), device)


def fastest(function, repeats=15):
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        function()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return 1000 * min(times)


KINDS = {
    "C0 no text": None,
    "C1 sentence": {"mode": "global_seq", "slot": "user"},
    "C2 per instance, all": {"visibility": "all"},
    "C4 bind": {"visibility": "bind"},
}
print(f"{'':24}{'text tokens':>12}{'read text':>12}{'whole image':>13}{'rest':>9}   | batch of 8: read text, whole")
for name, text in KINDS.items():
    conditioner = c.configure(**(text or {}))
    read, whole, tokens = [], [], []
    for i in range(len(pixels)):
        items = [instances[i]]
        if text is None:
            read.append(0.0)
            tokens.append(0)
            whole.append(fastest(lambda: c.run(None, pixels=pixels[i : i + 1])))
            continue

        def encode(batch=items):
            with c.mode(), c.context():
                cache = prompt_prefix_cache(c.model, c.ids.expand(len(batch), -1))
                return conditioner(c.model, batch, cache, c.ids.shape[1], GRID)

        described = conditioner.describe(instances[i], GRID)[1]
        tokens.append(sum(map(len, described)))
        read.append(fastest(encode))
        whole.append(fastest(lambda: c.run(items, pixels=pixels[i : i + 1])))
    if text is None:
        batch_read, batch_whole = 0.0, fastest(lambda: c.run(None, pixels=pixels), 8)
    else:
        batch_read = fastest(lambda: encode(instances), 8)
        batch_whole = fastest(lambda: c.run(instances, pixels=pixels), 8)
    r, w = statistics.mean(read), statistics.mean(whole)
    print(f"{name:24}{statistics.mean(tokens):12.1f}{r:10.1f} ms{w:10.1f} ms{w - r:6.1f} ms   | {batch_read:7.1f} ms, {batch_whole:7.1f} ms")
print("peak memory:", round(torch.cuda.max_memory_allocated() / 2**30, 1), "GiB")
