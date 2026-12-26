"""With logging and validation off, a tree trains exactly like the one before them. Arguments: tree, output."""
import sys
sys.path[:0] = [sys.argv[1] + "/tests/pixeltair", sys.argv[1]]
import torch
from pathlib import Path
from safetensors.torch import load_file
import test_trainer as t
result = {}
for name, options in (("no_text", {}), ("bind_ocr_loss", dict(ocr=0.1, mode="branch", visibility="bind", prompt_dropout=0.2)), ("sentence", dict(mode="global_seq", slot="user", prompt_dropout=0.2))):
    config = t.cell(name, steps=3, **options)
    record = t.run(config, keep=True)
    folder = Path(config.paths.output_dir)
    for path in sorted([*folder.glob("state/*/*"), *folder.glob("weights/*")]):
        key = f"{name}/{path.relative_to(folder)}"
        if path.suffix == ".safetensors": result[key] = t.frozen_copy(load_file(path))
        elif path.suffix == ".pt": result[key] = t.frozen_copy(torch.load(path, weights_only=False))
    result[f"{name}/log"] = [l for l in (folder / "train.log").read_text().splitlines()]
    result[f"{name}/samples"] = t.frozen_copy([[lq, hq] for lq, hq, _ in record.batches])
torch.save(result, sys.argv[2])
