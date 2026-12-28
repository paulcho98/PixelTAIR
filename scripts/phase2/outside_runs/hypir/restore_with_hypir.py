"""One HYPIR setting on one test set on one card, by the authors' unmodified code.

    python restore_with_hypir.py --tree FROZEN_TREE --setting NAME --test-set SET --output FOLDER --scratch FOLDER
                                 [--limit N] [--reversed]          (HYPIR environment, working folder TREE/HYPIR)

Started by phase2/launch/rerun_hypir.sh. The loop of the authors' test.py, with the same calls of the same class
(HYPIR.enhancer.sd2.SD2Enhancer: init_models, enhance). Two differences: every random source is reset before every image
(test.py seeds once, so its images depend on their order), and the output folder can be resumed and verified.
FOLDER/<id>.png        the restored image, written whole or not at all
FOLDER/<id>.json       written after it: digests, the prompt, seconds, memory. The image counts from here.
FOLDER/run.json        what the folder is made from. A folder that was made from anything else is refused.
FOLDER/COMPLETE.json   written when every image of the test set (or of the first N) is there.
The folder's rules (open_run, finished, png_bytes) are those of ../dit4sr_unit/run_setting.py, imported unchanged.
"""
import argparse
import contextlib
import os
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import hypir_common as common  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from run_setting import finished, open_run, png_bytes  # noqa: E402  ../dit4sr_unit


class Restorer:
    def __init__(self, setting, weights, log, device="cuda"):
        """As test.py: seed, SD2Enhancer with the README's arguments, init_models."""
        from accelerate.utils import set_seed
        from HYPIR.enhancer.sd2 import SD2Enhancer
        from torchvision.transforms import ToTensor

        self.setting, self.log, self.set_seed, self.to_tensor = setting, log, set_seed, ToTensor()
        self.cuda = str(device).startswith("cuda")
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        values = setting["hypir"]
        set_seed(setting["seed"])
        self.model = SD2Enhancer(
            base_model_path=weights["stable_diffusion_2_1_base"]["path"],
            weight_path=str(Path(weights["hypir"]["path"]) / "HYPIR_sd2.pth"), lora_modules=values["lora_modules"],
            lora_rank=values["lora_rank"], model_t=values["model_t"], coeff_t=values["coeff_t"], device=device)
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            self.model.init_models()  # it stops if a LoRA weight is missing or left over
        training = [name for name, part in (("vae", self.model.vae), ("text encoder", self.model.text_encoder), ("generator", self.model.G))
                    if any(module.training for module in part.modules())]
        if training:
            raise SystemExit("in training mode: %s" % training)

    def restore(self, row):
        """(image, record) of one row of the prompt list."""
        values = self.setting["hypir"]
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        with Image.open(row["lq"]) as image:
            lq = self.to_tensor(image.convert("RGB")).unsqueeze(0)
        self.set_seed(self.setting["seed"])
        with contextlib.redirect_stderr(self.log):  # its progress bars
            result = self.model.enhance(lq=lq, prompt=row["prompt"], scale_by=values["scale_by"], upscale=values["upscale"],
                                        target_longest_side=None, patch_size=values["patch_size"], stride=values["stride"],
                                        return_type="pil")[0]
        record = {"prompt": row["prompt"], "seconds": round(time.time() - start, 3)}
        if self.cuda:
            record["peak_memory_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        return result, record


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

    packages = ("torch", "torchvision", "diffusers", "transformers", "peft", "accelerate", "ftfy", "tokenizers", "numpy", "pillow")
    return {"python": platform.python_version(), "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "cpu_threads": torch.get_num_threads(), "card_model": torch.cuda.get_device_name(0),
            **{name: version(name) for name in packages}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("tree", "output", "scratch"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--setting", required=True, choices=common.setting_names())
    parser.add_argument("--test-set", required=True, choices=list(common.TEST_SETS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reversed", action="store_true", help="last image first: the results have to be the same")
    args = parser.parse_args()
    tree = args.tree.resolve()
    if common.HERE != tree / "outside_runs/hypir" or Path.cwd() != tree / "HYPIR":
        raise SystemExit("run it from the frozen tree: %s, working folder %s" % (common.HERE, Path.cwd()))
    import HYPIR
    if {str(Path(place).resolve()) for place in HYPIR.__path__} != {str(tree / "HYPIR/HYPIR")}:  # it has no __init__.py
        raise SystemExit("HYPIR is imported from %s" % list(HYPIR.__path__))
    setting = common.read_setting(args.setting)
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
        logs = args.scratch / "hypir_output_logs"
        logs.mkdir(parents=True, exist_ok=True)
        with open(logs / ("%s_%s_%s.log" % (setting["name"], args.test_set, session)), "w", buffering=1) as log:
            begin = time.time()
            restorer = Restorer(setting, identity["weights"], log)
            print("%s models loaded in %.0f s" % (time.strftime("%T"), time.time() - begin), flush=True)
            for number, row in enumerate(reversed(missing) if args.reversed else missing, 1):
                image, record = restorer.restore(row)
                data = png_bytes(image)
                record.update(id=row["id"], run_digest=run_digest, png_sha256=common.sha256_bytes(data), session=session,
                              pixels_sha256=common.sha256_bytes(np.asarray(image).tobytes()), lq=row["lq"],
                              lq_sha256=common.sha256_file(row["lq"]))
                common.write_atomic(args.output / (row["id"] + ".png"), data)
                common.write_json(args.output / (row["id"] + ".json"), record)
                done[row["id"]] = record["pixels_sha256"]
                print("%s [%d/%d] %s %.2f s, %.2f GiB" % (time.strftime("%T"), number, len(missing), row["id"],
                                                         record["seconds"], record["peak_memory_gib"]), flush=True)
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
