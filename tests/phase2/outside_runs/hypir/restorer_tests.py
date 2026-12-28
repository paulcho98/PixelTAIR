"""CPU tests of restore_with_hypir.py with HYPIR's real weights, in HYPIR's environment. No card. About 5 minutes.

    TREE=<frozen tree> CUDA_VISIBLE_DEVICES= /storage/TAIR_envs/hypir/bin/python restorer_tests.py [name filter]

ONE DIFFERENCE from a run on a card, besides the card: the networks compute in 32-bit floats, because bfloat16 takes many
minutes per image on this CPU. Everything else is the authors' code, their weights and the real inputs and prompts.
Everything is written below /storage/pixeltair_phase2_tmp/outside_runs/tests and stays there."""
import json
import os
import runpy
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise SystemExit("start with CUDA_VISIBLE_DEVICES= (empty)")
sys.dont_write_bytecode = True
TREE = Path(os.environ["TREE"]).resolve()
WORK = Path("/storage/pixeltair_phase2_tmp/outside_runs/tests/hypir_restorer_%s_%d" % (time.strftime("%Y%m%d_%H%M%S"), os.getpid()))
WORK.mkdir(parents=True)
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TMPDIR=str(WORK), HF_HOME=str(WORK / "hf"), TORCH_HOME=str(WORK / "torch"),
                  XDG_CACHE_HOME=str(WORK / "xdg"), MPLCONFIGDIR=str(WORK / "mpl"))
os.chdir(TREE / "HYPIR")
sys.path[:0] = [str(TREE / "outside_runs/hypir"), str(TREE / "HYPIR")]
import numpy as np
import torch
from PIL import Image

torch.set_num_threads(8)
import hypir_common as common
import restore_with_hypir as program
from accelerate.utils import set_seed
from diffusers.models.autoencoders import vae as vae_module
from diffusers.schedulers import scheduling_ddpm
from HYPIR.enhancer import base as enhancer_base
from HYPIR.enhancer.sd2 import SD2Enhancer

WEIGHTS = common.read_json(TREE / "outside_runs/hypir/weights.json")
LOG = open(WORK / "networks.log", "w", buffering=1)
IN_THE_CODE = SD2Enhancer("", "", [], 1, 1, 1, "cpu").weight_dtype
plain_init = enhancer_base.BaseEnhancer.__init__


def init_in_32_bits(self, *args, **kwargs):
    plain_init(self, *args, **kwargs)
    self.weight_dtype = torch.float32


enhancer_base.BaseEnhancer.__init__ = init_in_32_bits
kept = {}


def rows_of(name, count):
    return common.read_rows(TREE / "prompts", name, "realtext")[0][:count]


def restorer():
    if "restorer" not in kept:
        kept["restorer"] = program.Restorer(common.read_setting("hypir_base_prompt"), WEIGHTS, LOG, device="cpu")
    return kept["restorer"]


def restored(row):
    return np.asarray(restorer().restore(row)[0])


def test_the_code_computes_in_bfloat16():
    assert IN_THE_CODE == torch.bfloat16


def test_the_same_images_as_the_authors_test_py():
    """Their script itself runs, with the README's words. Only addition: the seed is set before every image."""
    values, plain, calls = common.HYPIR_VALUES, SD2Enhancer.enhance, []

    def reseeded(self, *args, **kwargs):
        set_seed(231)
        calls.append(kwargs["prompt"])
        return plain(self, *args, **kwargs)

    for name in ("hypir_base_prompt", "hypir_ground_truth_sentence", "hypir_empty_prompt"):
        rows, inputs, output = rows_of(name, 2), WORK / ("inputs_" + name), WORK / ("their_script_" + name)
        inputs.mkdir()
        for row in rows:
            (inputs / Path(row["lq"]).name).symlink_to(row["lq"])
        text = ["--captioner", "empty"] if name == "hypir_empty_prompt" else ["--txt_dir", str(TREE / "prompts" / name / "realtext")]
        before, calls[:] = sys.argv, []
        sys.argv = ["test.py", "--base_model_type", "sd2", "--base_model_path", WEIGHTS["stable_diffusion_2_1_base"]["path"], "--model_t", "200",
                    "--coeff_t", "200", "--lora_rank", "256", "--lora_modules", ",".join(values["lora_modules"]), "--weight_path",
                    WEIGHTS["hypir"]["path"] + "/HYPIR_sd2.pth", "--patch_size", "512", "--stride", "256", "--lq_dir", str(inputs), "--scale_by",
                    "factor", "--upscale", "4", *text, "--output_dir", str(output), "--seed", "231", "--device", "cpu"]
        SD2Enhancer.enhance = reseeded
        try:
            runpy.run_path("test.py", run_name="__main__")
        finally:
            sys.argv, SD2Enhancer.enhance = before, plain
        assert sorted(calls) == sorted(row["prompt"] for row in rows)
        for row in rows:
            theirs, ours = np.asarray(Image.open(output / "result" / (row["id"] + ".png"))), restored(row)
            assert ours.shape == (512, 512, 3) and np.array_equal(theirs, ours), (name, row["id"])
            kept[name, row["id"]] = ours
    for row in rows:
        base, given, empty = (kept[name, row["id"]] for name in ("hypir_base_prompt", "hypir_ground_truth_sentence", "hypir_empty_prompt"))
        shares = [round(float((base != other).any(2).mean()), 3) for other in (given, empty)]
        print("        %s: share of pixels changed by the sentence %.3f, by leaving the caption out %.3f" % (row["id"], *shares))
        assert min(shares) > 0


def test_which_random_draws_reach_the_image():
    row, draws = rows_of("hypir_base_prompt", 1)[0], []
    first, second = vae_module.randn_tensor, scheduling_ddpm.randn_tensor
    normal = restored(row)

    def watch(name, function, change=lambda found: found):
        def replacement(shape, *args, **kwargs):
            draws.append((name, tuple(shape)))
            return change(function(shape, *args, **kwargs))
        return replacement

    try:
        vae_module.randn_tensor, scheduling_ddpm.randn_tensor = watch("encoder", first), watch("scheduler", second, torch.zeros_like)
        same = restored(row)
        assert draws == [("encoder", (1, 4, 64, 64)), ("scheduler", (1, 4, 64, 64))], draws
        assert np.array_equal(normal, same)
        vae_module.randn_tensor = watch("encoder", first, torch.zeros_like)
        other = restored(row)
        assert not np.array_equal(normal, other)
    finally:
        vae_module.randn_tensor, scheduling_ddpm.randn_tensor = first, second
    apart = np.abs(normal.astype(int) - other).max()
    print("        without the encoder's noise: pixels differ by at most %d" % apart)


def run_main(output, *more):
    """main() of the program in this process, with a stand-in for what asks the card."""
    restorer()  # with the program's own class

    class OnCpu(program.Restorer):
        def __init__(self, setting, weights, log):
            self.__dict__.update(restorer().__dict__)  # the models are loaded once

        def restore(self, row):
            if kept.get("stop_after") == 0:
                raise KeyboardInterrupt
            kept["stop_after"] = kept.get("stop_after", 99) - 1
            image, record = super().restore(row)
            return image, dict(record, peak_memory_gib=0.0)

    before = program.Restorer, program.environment, sys.argv
    program.Restorer, program.environment = OnCpu, lambda: {"stand-in": "CPU"}
    sys.argv = ["restore_with_hypir.py", "--tree", str(TREE), "--setting", "hypir_base_prompt", "--test-set", "realtext", "--output", str(output),
                "--scratch", str(WORK / "scratch"), "--limit", "3", *more]
    try:
        program.main()
    finally:
        program.Restorer, program.environment, sys.argv = before
        kept.pop("stop_after", None)


def compare(*words):
    done = subprocess.run([sys.executable, str(TREE / "outside_runs/dit4sr_unit/compare_images.py"), *map(str, words)], stdout=subprocess.PIPE, text=True, env=dict(os.environ, TREE=str(TREE)))
    return done.returncode, done.stdout


def test_order_and_interruption_do_not_change_the_images():
    forward, backward = WORK / "forward", WORK / "backward"
    kept["stop_after"] = 1
    try:
        run_main(forward)
    except KeyboardInterrupt:
        pass
    assert len(list(forward.glob("*.png"))) == 1 and not (forward / "COMPLETE.json").exists()
    run_main(forward)  # goes on after the interruption
    sessions = {json.loads(path.read_text())["session"] for path in forward.glob("*.json") if path.name not in ("run.json", "COMPLETE.json")}
    assert (forward / "COMPLETE.json").exists() and len(sessions) >= 1
    run_main(backward, "--reversed")
    code, text = compare(forward, "--with", backward)
    assert code == 0 and "images=3 identical=3" in text, text
    run_main(forward)  # a finished folder is verified and left as it is
    damaged = WORK / "damaged_copy_of_forward"  # `forward` and `backward` stay whole: check_reproduction.py card reads them
    shutil.copytree(forward, damaged)
    picture = sorted(damaged.glob("*.png"))[0]
    picture.write_bytes(sorted(damaged.glob("*.png"))[1].read_bytes())
    try:
        run_main(damaged)
    except SystemExit as refusal:
        assert "not the image that was written" in str(refusal), refusal
    else:
        raise AssertionError("a changed image was accepted")


def test_lora_weights_that_do_not_fit_are_refused():
    folder = WORK / "wrong_weights"
    folder.mkdir()
    weights = torch.load(WEIGHTS["hypir"]["path"] + "/HYPIR_sd2.pth", map_location="cpu", weights_only=True, mmap=True)
    weights = {key: value for key, value in list(weights.items())[1:]}
    torch.save({key: value for key, value in weights.items() if "mid_block" in key}, folder / "HYPIR_sd2.pth")
    try:
        program.Restorer(common.read_setting("hypir_base_prompt"), dict(WEIGHTS, hypir={"path": str(folder)}), LOG, device="cpu")
    except AssertionError as refusal:
        assert "Missing" in str(refusal)
    else:
        raise AssertionError("accepted")


if __name__ == "__main__":
    failed = 0
    for name, test in [(n, t) for n, t in globals().items() if n.startswith("test_")]:
        if len(sys.argv) > 1 and sys.argv[1] not in name:
            continue
        begin = time.time()
        try:
            test()
            print("ok      %s (%.0f s)" % (name, time.time() - begin), flush=True)
        except BaseException:
            failed += 1
            print("FAILED  %s\n%s" % (name, traceback.format_exc()), flush=True)
    print("HYPIR_RESTORER_TESTS failed=%d" % failed)
    raise SystemExit(failed > 0)
