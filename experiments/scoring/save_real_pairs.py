"""Real outputs of the eight acceptance images, alone and in pairs, in bfloat16 and float32.

real_pairs_<dtype>.pt: ids and out[mode, text, arrangement] [8, 3, 512, 512], text in "no text", "bind",
"global_seq", arrangement "alone", "pairs" (0 1)(2 3).. as in batch_control, "shifted" (1 2)..(7 0).
Also the fixed input in every oracle cell, and how far encodings at the wrong attach point are off.
"""
import json, sys
tree, R = sys.argv[1], "/work/pixeltair_runs"
sys.path[:0] = [tree + "/tests/pixeltair", tree]
import torch
from pathlib import Path
from checks import Checks, GRID
from forward import fixed_pixels, select_device
from gpu_conditioning import real_images
from tiny import ITEMS
from scalesr.pipeline import ScaleSR
from scalesr.models import text as T
from scripts.oracle_text import CELLS, cell_instances
select_device("cuda:0")
W = Path(tree) / "weights"
manifest = Path(R) / "manifests/satext_test_lv2.jsonl"
pixels, instances = real_images(manifest, "cuda:0")
ids = [r["id"] for r in map(json.loads, manifest.read_text().splitlines()) if len(r["instances"]) >= 2][:8]
pipe = ScaleSR.from_pretrained(W / "ScaleSR-LoRA/scalesr_v1.safetensors", device="cuda:0", base_model=W / "SenseNova-U1.5-8B-MoT", compile=False, text={"mode": "branch", "prompt_device": "cuda:1"})
TEXTS = {"no text": None, "bind": {"visibility": "bind"}, "global_seq": {"mode": "global_seq", "slot": "user"}}
ORDERS = {"alone": [[i] for i in range(8)], "pairs": [[i, i + 1] for i in range(0, 8, 2)], "shifted": [[i, (i + 1) % 8] for i in range(1, 8, 2)]}
def vector_error(a, b):
    return ((a - b).float().norm(dim=-1) / b.float().norm(dim=-1)).max().item()
for dtype in (torch.bfloat16, torch.float32):
    c = Checks(pipe.model, pipe.input_ids, 1, dtype)
    save = {"ids": ids, "out": {}, "cells": {}}
    for mode in ("inference", "training"):
        with c.use(mode):
            for text, config in TEXTS.items():
                if config: c.configure(**config)
                for order, groups in ORDERS.items():
                    out = torch.empty(8, 3, 512, 512)
                    for g in groups:
                        out[g] = c.run([instances[i] for i in g] if config else None, pixels=pixels[g]).cpu()
                    save["out"][mode, text, order] = out
            fixed = fixed_pixels(512, 512, 2).to("cuda:0")
            for cell, config in CELLS.items():
                texts = None
                if config["mode"] != "none":  # as in Checks.oracle_cells
                    c.configure(**config); texts = [cell_instances(cell, items, 0, "fixed")[0] for items in (ITEMS, ITEMS[:2])]
                save["cells"][mode, cell, 1] = c.run(texts and texts[:1], pixels=fixed[:1]).cpu()
                save["cells"][mode, cell, 2] = c.run(texts, pixels=fixed).cpu()
    encode = T.encode_branches
    for own, wrong in ((364, 371), (371, 364)):
        slot = {364: "user", 371: "think"}[own]
        good = c.split(c.encode([ITEMS], slot=slot)[0], ITEMS)
        T.encode_branches = lambda model, cache, attach, tokens: encode(model, cache, wrong, tokens)
        bad = c.split(c.encode([ITEMS], slot=slot)[0], ITEMS); T.encode_branches = encode
        print(dtype, slot, "attached at", wrong, "largest vector error per instance", [[max(vector_error(x[k], y[k]) for x, y in zip(b, a)) for k in (0, 1)] for a, b in zip(good, bad)], flush=True)
        same = c.split(c.encode([ITEMS, [], ITEMS[:1]], slot=slot)[0], ITEMS)
        print(dtype, slot, "own noise", [[max(vector_error(x[k], y[k]) for x, y in zip(b, a)) for k in (0, 1)] for a, b in zip(good, same)], flush=True)
    torch.save(save, f"{R}/diagnosis/real_pairs_{str(dtype)[6:]}.pt")
    print("saved", dtype, flush=True)
