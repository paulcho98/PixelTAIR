"""The reader-only model: the understanding stream of the pinned checkpoint on the device, nothing else.

    reader = load_reader("cuda:0")          reader.native is Phase-1's NativeReader on reader.model

The model is built by scalesr.models.backbone.load_base (strictly, in bfloat16, on the CPU), like the full model that
Phase 1 read with. The understanding modules then move to the device, and the generation-only parameters (`_mot_gen`,
`fm_modules.`) become empty, so that neither the card nor the CPU keeps them. release_prompt_weights is never called.
load_model, which rounds the inverse frequencies of the rotary embeddings to bfloat16 for the restorations, is not used:
here they stay the native float32 ones, for every forward and not only inside NativeReader.read.

Command: python loading.py --device cpu --output FILE.json       inventory, comparison with the checkpoint, times
"""

import argparse
import dataclasses
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import paths
import torch

GENERATION_ONLY = "generation-only"
GROUPS = ("understanding language layers", "norms", "token embedding", "head", "vision tower", GENERATION_ONLY,
          "adapters", "other")  # fmt: skip
UNDERSTANDING = GROUPS[:5]


@dataclasses.dataclass
class Reader:
    model: torch.nn.Module
    tokenizer: object
    native: object
    device: torch.device
    inventory: dict


def base_name(name):
    """The checkpoint's name of a parameter, also where an adapter was injected around it."""
    return name.replace(".base_layer.", ".")


def group(name):
    if ".lora_" in name:
        return "adapters"
    name = base_name(name)
    if "_mot_gen" in name or name.startswith("fm_modules."):
        return GENERATION_ONLY
    if name.startswith("vision_model."):
        return "vision tower"
    if name.startswith("language_model.lm_head."):
        return "head"
    if name.startswith("language_model.model.embed_tokens."):
        return "token embedding"
    if name.startswith("language_model.model.") and "norm" in name:
        return "norms"
    if name.startswith("language_model.model.layers."):
        return "understanding language layers"
    return "other"


def inventory(model):
    """{group: tensors, elements, bytes, unique storages, bytes per device, types} of parameters and buffers."""
    found = {name: [] for name in GROUPS}
    for name, value in model.named_parameters(remove_duplicate=False):
        found[group(name)].append(value)
    buffers = [value for _, value in model.named_buffers(remove_duplicate=False)]

    def describe(values):
        filled = [value for value in values if value.numel()]
        places = {}
        for value in filled:
            places[str(value.device)] = places.get(str(value.device), 0) + value.numel() * value.element_size()
        return {
            "tensors": len(values),
            "tensors_with_data": len(filled),
            "elements": sum(value.numel() for value in filled),
            "bytes": sum(value.numel() * value.element_size() for value in filled),
            "unique_storages": len({(str(v.device), v.untyped_storage().data_ptr()) for v in filled}),
            "bytes_per_device": places,
            "types": sorted({str(value.dtype) for value in filled}),
        }

    language = model.language_model
    head, embedding = language.lm_head.weight, language.model.embed_tokens.weight
    return {
        "groups": {name: describe(values) for name, values in found.items()},
        "buffers": describe(buffers),
        "head_is_tied_to_the_embedding": head.untyped_storage().data_ptr() == embedding.untyped_storage().data_ptr(),
    }


def load_reader(device, base_model=paths.BASE_MODEL):
    from transformers import Qwen2TokenizerFast

    phase1 = paths.phase1("loader")
    from scalesr.models import backbone

    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        raise ValueError("Give the index of the GPU, e.g. cuda:0")
    start = time.perf_counter()
    model = backbone.load_base(base_model).eval()
    built = time.perf_counter()
    for module in phase1.understanding_modules(model).values():
        module.to(device=device, dtype=torch.bfloat16)
    for name, value in model.named_parameters():
        if group(name) == GENERATION_ONLY:
            value.data = value.data.new_empty(0)
    gc.collect()
    tokenizer = Qwen2TokenizerFast.from_pretrained(base_model, local_files_only=True)
    native = phase1.NativeReader(model, tokenizer, device)
    for kind, module in phase1.rotary_modules(model):
        module.inv_freq = native.frequencies[kind]
    # Made on first use otherwise, inside the inference mode of a reading, and then unusable in training.
    model.vision_model.embeddings._ensure_rope_cache(device)
    record = inventory(model)
    record.update(
        base_model=str(Path(base_model).resolve()),
        seconds_to_build_on_the_cpu=built - start,
        seconds=time.perf_counter() - start,
        memory_after_loading=memory(device),
    )
    return Reader(model, tokenizer, native, device, record)


def check_loaded(reader, base_model=paths.BASE_MODEL):
    """The understanding tensors against the files of the checkpoint, and where everything is."""
    phase1 = paths.phase1("loader")
    checkpoint = phase1.CheckpointTensors(base_model)
    wanted = phase1.understanding_names(checkpoint)
    parameters = dict(reader.model.named_parameters(remove_duplicate=False))
    state = {base_name(name): value for name, value in parameters.items() if group(name) != "adapters"}
    problems = {
        "missing": [name for name in wanted if name not in state],
        "not_in_the_checkpoint": sorted(state.keys() - set(checkpoint)),
        "of_no_known_group": [name for name in state if group(name) == "other"],
        "understanding_tensors_changed": [],
        "understanding_tensors_not_on_the_device": [],
        "generation_only_tensors_with_data": [
            name for name, value in state.items() if group(name) == GENERATION_ONLY and value.numel()
        ],
        "rotary_embeddings_without_native_frequencies": [],
    }
    for name in wanted:
        value = state.get(name)
        if value is None:
            continue
        saved = checkpoint[name]
        if value.shape != saved.shape or value.dtype != saved.dtype or not torch.equal(value, saved.to(value.device)):
            problems["understanding_tensors_changed"].append(name)
        if value.device != reader.device:
            problems["understanding_tensors_not_on_the_device"].append(name)
    expected = phase1.native_frequencies(reader.model, reader.device)
    for number, (kind, module) in enumerate(phase1.rotary_modules(reader.model)):
        value = module.inv_freq
        if value.dtype != torch.float32 or value.device != reader.device or not torch.equal(value, expected[kind]):
            problems["rotary_embeddings_without_native_frequencies"].append(f"layer {number // 2} {kind}")
    return {
        "understanding_tensors": len(wanted),
        "generation_only_tensors": len(list(checkpoint)) - len(wanted),
        **problems,
        "passed": bool(wanted) and not any(problems.values()),
    }


def memory(device):
    """Bytes of the CPU process, and on a card what torch allocated and reserved and what nvidia-smi reports."""
    import psutil

    device = torch.device(device)
    record = {"cpu_process_bytes": psutil.Process().memory_info().rss}
    if device.type != "cuda":
        return record
    card = paths.phase1("shared").physical_gpu(device)
    query = ["nvidia-smi", "-i", card, "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    used = subprocess.run(query, capture_output=True, text=True, check=True).stdout
    return {
        **record,
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "card": card,
        "card_used_mib_nvidia_smi": int(used),
    }


def identity(base_model=paths.BASE_MODEL):
    """What a run record needs to say which code and weights read. Reads all 35 GB of the base model."""
    import transformers

    shared, protocol = paths.phase1("shared"), paths.phase1("protocol")
    from scalesr.fingerprint import file_sha256

    return {
        "tree": str(paths.TREE),
        "base_model_sha256": shared.base_identity(base_model),
        "development_manifest_sha256": file_sha256(paths.DEV_MANIFEST),
        "phase1_files": paths.phase1_hashes(),
        "reader_files": {name: file_sha256(paths.HERE / name) for name in
                         ("paths.py", "loading.py", "reading.py", "scoring.py", "panel.py", "parity.py")},
        "scalesr_sha256": shared.evalcommon.digest(
            {str(path.relative_to(paths.TREE)): file_sha256(path) for path in sorted((paths.TREE / "scalesr").rglob("*.py"))}
        ),
        "protocol": protocol.description(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", required=True, help="cpu or cuda:N")
    parser.add_argument("--base-model", type=Path, default=paths.BASE_MODEL)
    parser.add_argument("--drawn-image", type=int, metavar="TOKENS", help="also read Phase-1's drawn image")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
    reader = load_reader(args.device, args.base_model)
    result = {"inventory": reader.inventory, "check": check_loaded(reader, args.base_model)}
    if args.drawn_image:
        from reading import read_image

        image = paths.phase1("loader").drawn_image()
        result["drawn_image"] = read_image(reader, image, max_new_tokens=args.drawn_image)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    args.output.write_text(text + "\n")
    print(text)
    return 0 if result["check"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
