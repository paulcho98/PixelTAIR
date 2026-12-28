"""One ODTSR setting on one test set on one card, by the generator of the ODTSR repository, unmodified.

    python run_odtsr.py --tree FROZEN_TREE --setting NAME --test-set SET --output FOLDER --scratch FOLDER
                        [--limit N] [--reversed]                      (environment odtsr, working folder TREE/odtsr)

Started by phase2/launch/rerun_odtsr.sh. Takes the place of the loop of examples/qwen_image/test_sr.py, whose prompt is
fixed in the code: same model setup, enlargement, padding, call of Generator.infer, crop and colour correction, all by
the repository's own functions. Different: the prompt comes from the list, every random source is reset for each image,
the first image is not restored twice (the script does that to warm up), cuDNN is told to be deterministic.
FOLDER/<id>.png        the restored image, written whole or not at all
FOLDER/<id>.json       written after it: digests, prompt, place in the session, seconds, memory. The image counts from here.
FOLDER/run.json        what the folder is made from. A folder that was made from anything else is refused.
FOLDER/COMPLETE.json   written when every image of the test set (or of the first N) is there.
The functions of the output folder are copied from dit4sr_unit/run_setting.py, which cannot be imported here (its
environment has omegaconf); added: a finished image is also refused when its input changed.
"""
import argparse
import contextlib
import io
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import odtsr_common as common  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

INPUT, SIZE = 128, 512


# ---------------------------------------------------------------- the model and the call, as test_sr.py has them

def pretrained_files(folder):
    """The JSON text test_sr.py builds: nine files of the transformer, four of the text encoder, the VAE."""
    return json.dumps([["%s/transformer/diffusion_pytorch_model-%05d-of-00009.safetensors" % (folder, n) for n in range(1, 10)],
                       ["%s/text_encoder/model-%05d-of-00004.safetensors" % (folder, n) for n in range(1, 5)],
                       "%s/vae/diffusion_pytorch_model.safetensors" % folder])


def check_checkpoint(model, path):
    """The repository loads its checkpoint with strict=False and so would not notice a name that does not fit. Its
    training code saved exactly the trainable parameters (base.py): the names, the shapes and the values have to agree."""
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    trainable = {name: value for name, value in model.named_parameters() if value.requires_grad}
    if set(saved) != set(trainable):
        apart = sorted(set(saved) ^ set(trainable))
        raise SystemExit("the checkpoint does not hold the trainable parameters: %d names differ, %s" % (len(apart), apart[:4]))
    for name, value in trainable.items():
        if value.shape != saved[name].shape or not torch.equal(value.detach().cpu(), saved[name].to(value.dtype)):
            raise SystemExit("not loaded from the checkpoint: %s" % name)
    return len(saved)


class Restorer:
    def __init__(self, setting, weights, log, device="cuda"):
        """The lines of test_sr.py from its Generator call to its first image."""
        from generator import Generator
        from test_sr import adaptive_pad
        from wavelet_color_fix import wavelet_color_fix

        self.setting, self.log, self.pad, self.color_fix = setting, log, adaptive_pad, wavelet_color_fix
        self.tile, self.stride = setting["tiling"]["latent_tile"], setting["tiling"]["latent_stride"]
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        folder, checkpoint = weights["qwen_image"]["path"], str(Path(weights["odtsr"]["path"]) / "weight.pth")
        self.reset()
        with contextlib.redirect_stdout(log):
            model = Generator(torch_dtype=torch.bfloat16, pretrained_weights=pretrained_files(folder),
                              tokenizer_path="%s/tokenizer" % folder, learning_rate=0, use_gradient_checkpointing=False,
                              pretrained_ckpt_path_gen=checkpoint)
        self.checkpoint_tensors = check_checkpoint(model, checkpoint)
        active = [name for name, part in model.named_modules() if part.training and
                  (isinstance(part, torch.nn.modules.batchnorm._BatchNorm) or (isinstance(part, torch.nn.modules.dropout._DropoutNd) and part.p > 0))]
        if active:
            raise SystemExit("layers with dropout or batch statistics are in training mode: %s" % active[:4])
        model.pipe.requires_grad_(False)
        model = model.to(device=device)
        model.device = next(model.parameters()).device
        model.pipe.device = model.device
        self.model = model

    def reset(self):
        """Every random source a process has. Generator.infer draws the start noise from a generator of its own with
        the fixed seed 42 on the card, and one number of a range of length one from the process-wide CPU generator."""
        random.seed(self.setting["seed"])
        np.random.seed(self.setting["seed"])
        torch.manual_seed(self.setting["seed"])  # the CPU and every card

    def restore(self, row):
        """(image, record) of one row of the prompt list."""
        setting, card = self.setting, self.model.device.type == "cuda"
        if card:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        image = Image.open(row["lq"]).convert("RGB")
        if image.size != (INPUT, INPUT):
            raise SystemExit("%s: the input is %s" % (row["id"], image.size))
        width, height = (round(side * float(setting["upscale"])) for side in image.size)
        enlarged = image.resize((width, height), Image.BICUBIC)
        padded = self.pad(enlarged, tilesize=self.tile * 8, stride=self.stride * 8)
        self.reset()
        before = torch.cuda.get_rng_state() if card else None
        with torch.no_grad(), contextlib.redirect_stdout(self.log):
            result = self.model.infer(prompt=row["prompt"], negative_prompt=setting["negative_prompt"], condition_image=padded,
                                      cfg_scale=setting["guidance_scale"], fidelity=setting["fidelity"], tiled=True,
                                      tile_size=self.tile, tile_stride=self.stride)
        if card and not torch.equal(before, torch.cuda.get_rng_state()):
            raise SystemExit("%s: something drew from the card's process-wide generator" % row["id"])
        result = self.color_fix(target=result.crop((0, 0, width, height)), source=enlarged)
        if card:
            torch.cuda.synchronize()
        return result, {"prompt": row["prompt"], "seconds": round(time.time() - start, 3),
                        "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if card else None,
                        "reserved_memory_gib": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2) if card else None}


# ---------------------------------------------------------------- the output folder

def png_bytes(image):
    if image.mode != "RGB" or image.size != (SIZE, SIZE):
        raise SystemExit("the restored image is %s %s" % (image.mode, image.size))
    stored = io.BytesIO()
    image.save(stored, "PNG")
    return stored.getvalue()


def finished(output, row, run_digest):
    """The digest of the finished image of `row`, or None if it has to be made. An image without its record is an
    unfinished one and is made again; a finished one that changed is refused, never replaced."""
    path = output / (row["id"] + ".json")
    if not path.exists():
        return None
    record, image = common.read_json(path), output / (row["id"] + ".png")
    if (record["id"], record["run_digest"], record["prompt"]) != (row["id"], run_digest, row["prompt"]):
        raise SystemExit("%s was made by another run" % path)
    if record["lq_sha256"] != common.sha256_file(row["lq"]):
        raise SystemExit("%s: the input is another file than when it was restored" % row["id"])
    data = image.read_bytes() if image.is_file() else b""
    if common.sha256_bytes(data) != record["png_sha256"]:
        raise SystemExit("%s is missing or not the image that was written: look at it, then move both files away" % image)
    with Image.open(io.BytesIO(data)) as saved:
        if common.sha256_bytes(np.asarray(saved.convert("RGB")).tobytes()) != record["pixels_sha256"]:
            raise SystemExit("%s has other pixels than recorded" % image)
    return record["pixels_sha256"]


def used_weights(everything):
    """weights.json, with every file still of the recorded size and time."""
    for name, entry in everything.items():
        for file, known in entry["files"].items():
            state = (Path(entry["path"]) / file).stat()
            if (state.st_size, state.st_mtime_ns) != (known["bytes"], known["mtime_ns"]):
                raise SystemExit("%s of %s is not the file whose digest was taken" % (file, name))
    return everything


def environment():
    from importlib.metadata import version

    return {"python": platform.python_version(), "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "cpu_threads": torch.get_num_threads(), "card_model": torch.cuda.get_device_name(0),
            **{name: version(name) for name in ("torch", "torchvision", "transformers", "peft", "numpy", "pillow", "safetensors", "einops")}}


def open_run(output, identity):
    """Writes run.json, or compares the one that is there. Returns the digest every image record carries."""
    path = output / "run.json"
    if path.exists():
        before = common.read_json(path)["made_from"]
        if before != identity:
            different = sorted(key for key in set(before) | set(identity) if before.get(key) != identity.get(key))
            raise SystemExit("%s holds images made from something else (%s): use another folder" % (output, ", ".join(different)))
    else:
        others = [found.name for found in output.iterdir() if not found.name.startswith(".")]
        if others:
            raise SystemExit("%s holds files but no run.json: %s" % (output, others[:3]))
        common.write_json(path, {"made_from": identity, "first_start": time.strftime("%F %T"), "command": sys.argv})
    return common.digest(identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("tree", "output", "scratch"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--setting", required=True)
    parser.add_argument("--test-set", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reversed", action="store_true", help="last image first: the results have to be the same")
    args = parser.parse_args()
    tree = args.tree.resolve()
    if common.HERE != tree / "outside_runs/odtsr" or Path.cwd() != tree / "odtsr":
        raise SystemExit("run it from the frozen tree: %s, working folder %s" % (common.HERE, Path.cwd()))
    setting = common.read_setting(args.setting)
    if args.test_set not in setting["test_sets"]:
        raise SystemExit("%s has no test set %s" % (setting["name"], args.test_set))
    rows, list_sha256 = common.read_rows(tree / "prompts", setting["name"], args.test_set)
    rows = rows[:args.limit] if args.limit else rows
    identity = {"setting": setting, "test_set": args.test_set, "images": len(rows), "prompt_list_sha256": list_sha256,
                "weights": used_weights(common.read_json(common.HERE / "weights.json")),
                "code": {"tree": str(tree), "information": (tree / "FROZEN_INFO.txt").read_text().splitlines(),
                         "files_sha256": common.sha256_file(tree / "FROZEN_FILES.sha256")},
                "environment": environment()}
    args.output.mkdir(parents=True, exist_ok=True)
    run_digest = open_run(args.output, identity)
    done = {row["id"]: finished(args.output, row, run_digest) for row in rows}
    missing = [row for row in rows if done[row["id"]] is None]
    print("%s %s, %s: %d of %d images are there" % (time.strftime("%F %T"), setting["name"], args.test_set,
                                                    len(rows) - len(missing), len(rows)), flush=True)
    if missing:
        session = "%s_%d" % (time.strftime("%Y%m%d_%H%M%S"), os.getpid())
        logs = args.scratch / "odtsr_logs"
        logs.mkdir(parents=True, exist_ok=True)
        with open(logs / ("%s_%s_%s.log" % (setting["name"], args.test_set, session)), "x", buffering=1) as log:
            start = time.time()
            restorer = Restorer(setting, identity["weights"], log)
            print("%s model loaded in %.0f s, %d tensors of the checkpoint verified" % (
                time.strftime("%T"), time.time() - start, restorer.checkpoint_tensors), flush=True)
            for number, row in enumerate(reversed(missing) if args.reversed else missing, 1):
                image, record = restorer.restore(row)
                data = png_bytes(image)
                record.update(id=row["id"], run_digest=run_digest, png_sha256=common.sha256_bytes(data), session=session,
                              number_in_session=number, pixels_sha256=common.sha256_bytes(np.asarray(image).tobytes()),
                              lq=row["lq"], lq_sha256=common.sha256_file(row["lq"]))
                common.write_atomic(args.output / (row["id"] + ".png"), data)
                common.write_json(args.output / (row["id"] + ".json"), record)
                done[row["id"]] = record["pixels_sha256"]
                print("%s [%d/%d] %s %.1f s, %.1f GiB" % (time.strftime("%T"), number, len(missing), row["id"],
                                                         record["seconds"], record["peak_memory_gib"] or 0), flush=True)
    for leftover in args.output.glob(".*.tmp"):  # of a write that was cut off; the launcher's lock is held
        leftover.unlink()
    complete = {"images": len(rows), "run_digest": run_digest, "pixels_sha256": done}
    path = args.output / "COMPLETE.json"
    if path.exists() and common.read_json(path) != complete:
        raise SystemExit("%s names other images" % path)
    if not path.exists():
        common.write_json(path, complete)
    print("%s complete: %s" % (time.strftime("%F %T"), args.output), flush=True)


if __name__ == "__main__":
    main()
