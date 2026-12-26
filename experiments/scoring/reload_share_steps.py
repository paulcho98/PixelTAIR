"""Is text conditioning lost after reloading, or is the share of compare_reload pulled down by rounding?

Arguments: tree, output.pt, run folders. Per run: the training forward (exact and rounded frequencies)
and load_model, in bfloat16 (as they run) and float32 (hardly any rounding), on four inputs, each also
with invisible noise added (another draw of the rounding), without text and with DENSE.
"""
import gc, sys
from pathlib import Path
tree = sys.argv[1]
sys.path[:0] = [tree + "/tests/pixeltair", tree]
import torch
from omegaconf import OmegaConf
from checks import round_frequencies
from forward import select_device
from tiny import DENSE
from scalesr.models.backbone import load_model
from scalesr.models.training import place_model, training_model
from scalesr.models.weights import load_weights
select_device("cuda:0")
def pixels(seed, draw):
    g = torch.Generator().manual_seed(1 + seed)
    x = torch.nn.functional.interpolate(torch.rand((1, 3, 32, 32), generator=g), size=(512, 512), mode="bilinear") * 2 - 1
    if draw: x = x + 1e-3 * torch.randn(x.shape, generator=torch.Generator().manual_seed(100 * draw + seed))
    return x.to("cuda:0")
def outputs(model, ids, dtype):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if dtype == torch.float32:
        model.float(); base.prompt_cache = None
    result = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        for seed in range(4):
            for draw in range(3 if dtype == torch.bfloat16 else 1):
                x = pixels(seed, draw)
                for name, items in (("plain", None), ("text", [DENSE])):
                    result[seed, draw, name] = model(pixel_values=x.to(dtype), input_ids=ids.to("cuda:0"), observation=x, instances=items).float().cpu()
    return result
save = {}
for folder in map(Path, sys.argv[3:]):
    config = OmegaConf.load(folder / "config.yaml")
    config.text.prompt_device = "cuda:1"
    weights = sorted((folder / "weights").glob("ema-step-*"))[-1]
    for kind in ("training", "rounded", "reloaded", "trained weights", "training tf32", "reloaded tf32"):
        torch.backends.cuda.matmul.allow_tf32 = kind.endswith("tf32")
        for dtype in (torch.bfloat16, torch.float32):
            if kind.startswith("reloaded"):
                model, ids = load_model(config.paths.base_model, weights, "cuda:0", {"prompt_device": "cuda:1"})
            else:
                model, ids = training_model(config)
                load_weights(sorted((folder / "state").glob("step-*"))[-1] / "model.safetensors" if kind == "trained weights" else weights, model, model.get_base_model().ves)
                if kind == "rounded": round_frequencies(model.get_base_model())
                place_model(model, config, "cuda:0")
            save[str(folder), kind, str(dtype)[6:]] = outputs(model, ids, dtype)
            del model; gc.collect(); torch.cuda.empty_cache()
    torch.save(save, sys.argv[2]); print("done", folder, weights.name, flush=True)
