"""Acceptance 1-10 on the released weights, on two GPUs. Loads the model three times in turn.

bfloat16, as it runs: bitwise equality without text, exact properties, the comparisons that working
precision allows, and batching of real images against a control without text. float32: everything that
compares numbers, with limits of 1e-4 per key or value vector and 1e-3 per 32x32 output cell. Both in
the modes of inference and of training.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import torch  # noqa: E402
from checks import SEMANTICS, Checks, check_unmodified  # noqa: E402
from forward import resolve_device, select_device  # noqa: E402
from PIL import Image  # noqa: E402

from scalesr.infer import prepare_input  # noqa: E402
from scalesr.pipeline import ScaleSR  # noqa: E402


# In bfloat16: properties that rounding does not touch, and comparisons of single operations, of whole
# effects or of outputs, which stay within 5 % of a vector (measured 0.6 %), half of the effect (0.2)
# and 15 % of a cell (measured 6 % with text, 8 % without). Encodings are compared coarsely, within
# 30 % of a vector (measured 10 %; 100 % without the text). batch_invariance also tells the output with
# text from the one without, exactly, and every forward checks that the text reaches the attention.
WORKING = ("base_prefix", "binding", "regions", "position", "finite", "tokens")
WORKING += ("all_visible", "explicit_attention", "global_reference", "batch_invariance", "encodings")
WORKING += ("oracle_cells",)
VECTORS, CELLS, ENCODINGS = 0.05, 0.15, 0.3
# The strings to use of the first images of satext_test_lv2.jsonl, by hand from the manifest and the
# specification: all of them but the one that is not ASCII, in the last image.
SELECTED = [
    ["3", "4"],
    ["EEN", "1-125"],
    ["HOTEL", "AVENIDA", "PALACE"],
    ["MAXI", "ZOO"],
    ["Medical", "Center", "Entrance", "Tow"],
    ["MAN", "NEOPLAN", "MAN"],
    ["EMPLOYEES", "ONLY"],
    ["BEY"],
]


def real_images(manifest, device, count=8):
    """The first images of the manifest with several texts, prepared as the pipeline does."""
    pixels, instances = [], []
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        if len(row["instances"]) >= 2 and len(pixels) < count:
            with Image.open(row["lq"]) as image:
                pixels.append(prepare_input(image.convert("RGB"), device)[0])
            instances.append(row["instances"])
    assert len(pixels) == count, f"{manifest} has too few images with several texts"
    return torch.cat(pixels), instances


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="weights/SenseNova-U1.5-8B-MoT", type=Path)
    parser.add_argument("--weights", default="weights/ScaleSR-LoRA/scalesr_v1.safetensors", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prompt-device", default="cuda:1", help="Another GPU than --device")
    parser.add_argument(
        "--manifest", default="results/pixeltair/manifests/satext_test_lv2.jsonl", type=Path
    )
    args = parser.parse_args()
    args.device, args.prompt_device = map(resolve_device, (args.device, args.prompt_device))
    if args.device == args.prompt_device:
        parser.error("float32 and the check of the prompt device need two GPUs")
    select_device(args.device)
    base, weights = args.base_model.resolve(), args.weights.resolve()
    pixels, instances = real_images(args.manifest, args.device)
    with tempfile.TemporaryDirectory() as directory:
        reference = check_unmodified(base, weights, args.device, directory)
    print("ok     1 unmodified", flush=True)
    text = {"mode": "branch", "prompt_device": str(args.prompt_device)}
    pipe = ScaleSR.from_pretrained(
        weights, device=args.device, base_model=base, compile=False, text=text
    )
    checks = Checks(
        pipe.model, pipe.input_ids, VECTORS, cell_tolerance=CELLS, encoding_tolerance=ENCODINGS
    )
    checks.zero_instances(reference[512])
    print("ok     2 zero_instances", flush=True)
    failed = []

    def attempt(label, check, *arguments):
        try:
            result = check(*arguments)
            print(f"ok     {label}" + (f": {result}" if result else ""), flush=True)
        except (AssertionError, RuntimeError) as problem:
            failed.append(label)
            print(f"FAILED {label}: {problem}", flush=True)

    for mode in ("inference", "training"):
        with checks.use(mode):
            for name in WORKING:
                attempt(f"bfloat16 {mode}: {name}", getattr(checks, name))
            attempt(f"bfloat16 {mode}: batch_control", checks.batch_control, pixels, instances, SELECTED)
    attempt("bfloat16: busy_prompts", checks.busy_prompts)
    checks = Checks(pipe.model, pipe.input_ids, 1e-4, torch.float32, cell_tolerance=1e-3)
    for mode in ("inference", "training"):
        with checks.use(mode):
            for name in SEMANTICS:
                attempt(f"float32 {mode}: {name}", getattr(checks, name))
            attempt(f"float32 {mode}: batch_exact", checks.batch_exact, pixels, instances, SELECTED)
    attempt("float32: busy_prompts", checks.busy_prompts)
    if failed:
        sys.exit(f"{len(failed)} failed: {failed}")


if __name__ == "__main__":
    main()
