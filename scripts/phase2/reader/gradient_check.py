"""Is the gradient of an update the same on two cards and on one? The same 16 examples through train.update itself.

    torchrun --standalone --nproc_per_node=2 gradient_check.py --output NEWDIR --device cuda      -> processes-2.*
    python gradient_check.py --output NEWDIR --device cuda:0                                      -> processes-1.*
    python gradient_check.py --output NEWDIR --compare                                            (CPU) -> comparison.json

The adapters are the run's own initial ones with a small random B (B = 0 would leave every A without a gradient), or those
of --adapter FILE. The run on one process computes the gradient twice; the difference of the two is what the card itself
does not repeat. Nothing is trained: learning rate 0, no clipping.

EXPECTED. Each example's gradient comes from the same operations on the same weights; the runs differ in the order in
which 16 float32 gradients are added. That is about 1e-6 relative; bfloat16 enters only if a kernel does not repeat its
result, which the second gradient on one card shows. BARS: loss 1e-5, total gradient norm 1e-4, and for every trained
tensor |difference| / |gradient| (Frobenius) 1e-3. A lost, doubled or wrongly weighted example, or a mean instead of a
sum, changes the tensors by some per cent up to a factor of 2: anything above a bar is a failure until it is explained.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import paths  # first: it puts this tree on the path

import cv2
import torch
from safetensors.torch import load_file, save_file

import data as stream_data
import lora
import ranks
import train

BARS = {"loss": 1e-5, "gradient_norm": 1e-4, "largest_tensor": 1e-3}
MEMORY = {"answer_head": True, "checkpointing": True}


def prepare(model, adapter=None, full=(), rank=lora.RANK, alpha=lora.ALPHA):
    if adapter:
        return lora.load(adapter, model)
    lora.inject(model, train.SEED, rank, alpha, full)
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, value in lora.adapter_state(model).items():
            if name.endswith("lora_B"):
                value.copy_(torch.randn(value.shape, generator=generator) * 1e-3)


def one_update(reader, data, number, group, workers=2, count=train.ACCUMULATION):
    """({"examples", "metrics"}, {name: gradient}) of update `number` (1 is the first) of the run's stream."""
    parameters = lora.adapter_state(reader.model)
    optimizer = train.make_optimizer(list(parameters.values()))
    start = (number - 1) * count
    source = train.presentations(data, start, start + count, workers, rank=group.rank, world=group.world)
    items = list(source)
    metrics = train.update(reader, optimizer, list(parameters.values()), items, 0.0, math.inf, MEMORY, group)
    examples = sorted(pair for part in group.gather([(item["k"], item["id"]) for item in items]) for pair in part)
    gradients = {name: value.grad.detach().cpu().contiguous().clone() for name, value in parameters.items()}
    return {"examples": examples, "metrics": metrics}, gradients


def difference(one, other, gradients_one, gradients_other):
    """Relative differences; other is the reference."""
    if gradients_one.keys() != gradients_other.keys():
        raise ValueError("Not the same trained tensors")
    a, b = one["metrics"], other["metrics"]
    tensors = {}
    for name, reference in gradients_other.items():
        size = float(reference.double().norm())
        change = float((gradients_one[name].double() - reference.double()).norm())
        tensors[name] = change / size if size else math.inf if change else 0.0
    worst = max(tensors, key=tensors.get)
    return {
        "same_examples": [list(pair) for pair in one["examples"]] == [list(pair) for pair in other["examples"]],
        "same_answer_tokens": a["answer_tokens"] == b["answer_tokens"],
        "loss": abs(a["loss"] - b["loss"]) / abs(b["loss"]),
        "gradient_norm": abs(a["gradient_norm"] - b["gradient_norm"]) / b["gradient_norm"],
        "largest_tensor": tensors[worst],
        "largest_tensor_name": worst,
        "mean_tensor": sum(tensors.values()) / len(tensors),
        "tensors": len(tensors),
        "tensors_without_gradient": [name for name, value in gradients_other.items() if not value.any()],
    }


def compare(output, processes=2):
    several, one = (json.loads((output / f"processes-{n}.json").read_text()) for n in (processes, 1))
    if several["code_sha256"] != one["code_sha256"] or several["start"] != one["start"]:
        raise SystemExit("The two were not made with the same code and settings")
    found = difference(several, one, *(load_file(output / f"processes-{n}.safetensors") for n in (processes, 1)))
    passed = found["same_examples"] and found["same_answer_tokens"] and not found["tensors_without_gradient"]
    passed = passed and all(found[name] <= bar for name, bar in BARS.items())
    result = {"passed": passed, "bars": BARS, "processes": processes, "several_against_one": found,
              "one_card_repeated": one["repeated"],
              "loss": [several["metrics"]["loss"], one["metrics"]["loss"]],
              "gradient_norm": [several["metrics"]["gradient_norm"], one["metrics"]["gradient_norm"]]}  # fmt: skip
    train.write_json(output / "comparison.json", result)
    print(json.dumps(result, indent=1))
    print(f"GRADIENT_CHECK {'PASSED' if passed else 'NOT PASSED'}")
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", help="cuda under torchrun, else cuda:N")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--update", type=int, default=1, help="which update's examples")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--unfreeze-modules", nargs="+", default=[])
    args = parser.parse_args()
    output = args.output.resolve()
    if paths.OUTPUT.resolve() not in output.parents:
        parser.error(f"Outputs belong below {paths.OUTPUT}")
    if args.compare:
        return compare(output)
    if not args.device:
        parser.error("--device or --compare")
    began = time.perf_counter()
    group, device = ranks.start(args.device)
    place = output / f"processes-{group.world}.json"
    if group.share(place.exists()):
        raise SystemExit(f"{place} exists")
    torch.set_num_threads(train.THREADS)
    paths.phase1("shared")  # sets OpenCV's threads
    cv2.setNumThreads(1)
    import loading

    data = stream_data.ReaderData(
        paths.TRAIN_DATA, paths.DEGRADATION, paths.EXCLUDE_IDS, paths.EXCLUDE_SHA256, train.SEED
    )
    reader = loading.load_reader(device)
    prepare(reader.model, args.adapter, args.unfreeze_modules)
    train.same_everywhere(group, "at the start", reader.model)
    if reader.device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(reader.device)
    record, gradients = one_update(reader, data, args.update, group)
    record["start"] = {"update": args.update, "adapter": lora.combined(
        {name: lora.tensor_sha256(value) for name, value in lora.adapter_state(reader.model).items()})}  # fmt: skip
    record.update(code_sha256=lora.combined(train.code_files()), processes=group.world)
    if group.world == 1:
        again, second = one_update(reader, data, args.update, group)
        record["repeated"] = difference(again, record, second, gradients)
    if group.rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        save_file(gradients, output / f"processes-{group.world}.safetensors")
        train.write_json(place, {**record, "seconds": time.perf_counter() - began})
        print(json.dumps(record["metrics"]))
    group.wait()
    group.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
