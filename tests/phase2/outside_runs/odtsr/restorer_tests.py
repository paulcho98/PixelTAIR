"""CPU tests of run_odtsr.py and compare_odtsr_runs.py in the environment odtsr, with a stand-in for the network.

    cd TREE/odtsr; TREE=<frozen tree> CUDA_VISIBLE_DEVICES= PYTHONPATH=$TREE/odtsr:$TREE/odtsr/examples/qwen_image <odtsr python> restorer_tests.py [name filter]

Not covered: the network itself, the card, memory. Everything is written below
/storage/pixeltair_phase2_tmp/outside_runs/tests_odtsr and stays there."""
import contextlib
import io
import json
import os
import random
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise SystemExit("start with CUDA_VISIBLE_DEVICES= (empty)")
sys.dont_write_bytecode = True
TREE = Path(os.environ["TREE"]).resolve()
WORK = Path("/storage/pixeltair_phase2_tmp/outside_runs/tests_odtsr/restorer_%s_%d" % (time.strftime("%Y%m%d_%H%M%S"), os.getpid()))
WORK.mkdir(parents=True)
sys.path.insert(0, str(TREE / "outside_runs/odtsr"))
import numpy as np
import torch
from PIL import Image

import generator
import odtsr_common as common
import run_odtsr
import test_sr

assert Path(run_odtsr.__file__).is_relative_to(TREE) and Path(test_sr.__file__).is_relative_to(TREE)
CALLS = []


class StandIn(torch.nn.Module):
    """In place of generator.Generator: notes what it is given; its image depends on the input, the prompt and every
    process-wide random source, so a missing reset would show."""

    def __init__(self, **given):
        super().__init__()
        CALLS.append(("made", given))
        self.pipe = torch.nn.Linear(2, 2)

    def to(self, **given):
        CALLS.append(("to", given))
        return self

    def infer(self, **given):
        image = np.asarray(given["condition_image"])
        CALLS.append(("infer", dict(given, condition_image=(image.shape, image.tobytes()))))
        noise = torch.randint(0, 9, image.shape).numpy() + np.random.randint(0, 9) + random.randint(0, 9)
        print("a line of the repository")
        return Image.fromarray(np.clip(image.astype(int) + noise + len(given["prompt"]) % 50, 0, 255).astype(np.uint8))


generator.Generator = test_sr.Generator = StandIn
run_odtsr.check_checkpoint, real_check = (lambda model, path: 0), run_odtsr.check_checkpoint
run_odtsr.environment = lambda: {"stand-in": True}
WEIGHTS = common.read_json(common.HERE / "weights.json")


def rows_of(name, test_set="realtext"):
    return common.read_rows(TREE / "prompts", name, test_set)[0]


def test_what_reaches_the_generator_is_what_the_released_script_gives_it():
    images = WORK / "inputs"
    images.mkdir()
    rows = sorted(rows_of("odtsr_released_script_prompt")[:4], key=lambda row: Path(row["lq"]).name)
    for row in rows:
        (images / Path(row["lq"]).name).symlink_to(row["lq"])
    words = re.findall(r"--(scale|cfg|align_method) (\S+)", (TREE / "odtsr/examples/qwen_image/test_gan.sh").read_text())
    words = dict(words, align_method=re.search(r'ALIGN_METHOD="(\w+)"', (TREE / "odtsr/examples/qwen_image/test_gan.sh").read_text()).group(1))
    assert words == {"scale": "4.0", "cfg": "1.0", "align_method": "wavelet"}
    checkpoint = str(Path(WEIGHTS["odtsr"]["path"]) / "weight.pth")
    os.environ["qwen_path"] = WEIGHTS["qwen_image"]["path"]
    sys.argv = ["test_sr.py", "--input_path", str(images), "--output_path", str(WORK / "script"), "--trained_ckpt", checkpoint] + \
        [part for key, value in words.items() for part in ("--" + key, value)]
    # the script never resets the process-wide sources; the stand-in's use of them is made equal for the comparison only
    infer = StandIn.infer

    def reset_first(self, **given):
        random.seed(42), np.random.seed(42), torch.manual_seed(42)
        return infer(self, **given)

    StandIn.infer = reset_first
    CALLS.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        test_sr.test(test_sr.parse_args())
    StandIn.infer, released = infer, list(CALLS)
    for name in common.setting_names():
        CALLS.clear()
        mine = {row["id"]: row for row in rows_of(name)}
        restorer = run_odtsr.Restorer(common.read_setting(name), WEIGHTS, io.StringIO())
        results = [restorer.restore(mine[row["id"]])[0] for row in rows]
        made, to, *calls = CALLS
        assert to == released[1] == ("to", {"device": "cuda"})
        ours, theirs = dict(made[1]), dict(released[0][1])
        assert json.loads(ours.pop("pretrained_weights")) == json.loads(theirs.pop("pretrained_weights")) and ours == theirs, (ours, theirs)
        script_calls = released[2:]
        assert script_calls[0] == script_calls[1] and len(script_calls) == 5 and len(calls) == 4  # its first image twice
        for row, call, expected in zip(rows, calls, script_calls[1:]):
            given, wanted = dict(call[1]), dict(expected[1])
            assert given.pop("prompt") == mine[row["id"]]["prompt"] and wanted.pop("prompt") == common.SCRIPT_PROMPT
            assert given == wanted, row["id"]
        if name == "odtsr_released_script_prompt":
            for row, result in zip(rows, results):
                saved = Image.open(WORK / "script" / (Path(row["lq"]).stem + ".png"))
                assert np.array_equal(np.asarray(saved), np.asarray(result)) and result.size == (512, 512)


def test_checkpoint_check():
    model = torch.nn.Module()
    model.a, model.b = torch.nn.Linear(2, 3, bias=False), torch.nn.Linear(3, 2, bias=False)
    model.b.requires_grad_(False)
    good = {"a.weight": model.a.weight.detach().clone()}
    for number, (saved, expected) in enumerate(((good, None), ({}, "1 names differ"), (dict(good, c=torch.zeros(1)), "1 names differ"),
                                               ({"a.weight": good["a.weight"] + 1}, "not loaded"), ({"a.weight": torch.zeros(3, 3)}, "not loaded"))):
        path = WORK / ("checkpoint_%d.pth" % number)
        torch.save(saved, path)
        try:
            assert real_check(model, path) == 1 and expected is None
        except SystemExit as stop:
            assert expected and expected in str(stop), stop


def run(folder, *more, name="odtsr_ground_truth_sentence", limit=6):
    sys.argv = ["run_odtsr.py", "--tree", str(TREE), "--setting", name, "--test-set", "realtext", "--output", str(WORK / folder),
                "--scratch", str(WORK / "scratch"), "--limit", str(limit), *more]
    os.chdir(TREE / "odtsr")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        run_odtsr.main()
    return out.getvalue()


def refused(expected, call, *given, **named):
    try:
        call(*given, **named)
    except SystemExit as stop:
        assert expected in str(stop), stop
        return
    raise AssertionError("not refused: " + expected)


def compare(*words, tree=TREE):
    done = subprocess.run([sys.executable, str(TREE / "outside_runs/odtsr/compare_odtsr_runs.py"), *map(str, words)], stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, env=dict(os.environ, TREE=str(tree)))
    return done.returncode, done.stdout


def test_order_interruption_and_comparison():
    run("forward")
    run("backwards", "--reversed")
    pixels = common.read_json(WORK / "forward/COMPLETE.json")["pixels_sha256"]
    assert len(set(pixels.values())) == 6 and pixels == common.read_json(WORK / "backwards/COMPLETE.json")["pixels_sha256"]
    # an interruption after the third image, a cut-off write and an image without its record
    restore, count = run_odtsr.Restorer.restore, []

    def third(self, row):
        count.append(row["id"])
        if len(count) == 4:
            raise KeyboardInterrupt
        return restore(self, row)

    run_odtsr.Restorer.restore = third
    try:
        run("interrupted")
        raise AssertionError("not interrupted")
    except KeyboardInterrupt:
        run_odtsr.Restorer.restore = restore
    folder = WORK / "interrupted"
    assert not (folder / "COMPLETE.json").exists() and len(list(folder.glob("*.png"))) == 3
    code, text = compare("order", folder, WORK / "forward")
    assert code == 2 and "COMPLETE.json is missing" in text, text
    (folder / (count[0] + ".json")).rename(WORK / "record_moved_away.json")
    (folder / ".x.png.1.tmp").write_bytes(b"cut")
    assert "2 of 6 images are there" in run("interrupted")
    assert common.read_json(folder / "COMPLETE.json")["pixels_sha256"] == pixels and not list(folder.glob(".*"))
    assert "6 of 6 images are there" in run("interrupted")
    # the comparisons
    code, text = compare("order", WORK / "forward", WORK / "backwards")
    assert code == 0 and "order images=6 prompts_that_differ=0 as_expected=6 identical=6" in text, text
    run("forward_again")
    assert "same order" in compare("order", WORK / "forward", WORK / "forward_again")[1]
    run("empty", name="odtsr_base_prompt")
    code, text = compare("settings", WORK / "empty", WORK / "forward")
    assert code == 0 and "settings images=6 prompts_that_differ=6 as_expected=6 identical=0" in text, text
    run("five", limit=5)
    for words, expected in ((("order", WORK / "forward", WORK / "empty"), "made from different things"), (("order", WORK / "forward", WORK / "five"), "different images"),
                            (("settings", WORK / "forward", WORK / "backwards"), "not two settings"), (("order", WORK / "forward", WORK / "forward"), "same folder"),
                            (("order", WORK / "forward"), "usage")):
        code, text = compare(*words)
        assert code == 2 and expected in text and "COMPARE_ODTSR_RUNS" not in text, text
    assert "give the frozen tree" in compare("order", WORK / "forward", WORK / "backwards", tree=WORK)[1]
    earlier = WORK / "earlier_tree"
    earlier.mkdir()
    (earlier / "FROZEN_FILES.sha256").write_text("x")
    assert "another tree" in compare("order", WORK / "forward", WORK / "backwards", tree=earlier)[1]
    # an effect of the prompt that is missing on one image is found
    forged = WORK / "empty/COMPLETE.json"
    one = sorted(pixels)[0]
    complete, record = common.read_json(forged), common.read_json(WORK / "empty" / (one + ".json"))
    data = (WORK / "forward" / (one + ".png")).read_bytes()
    (WORK / "empty" / (one + ".png")).write_bytes(data)
    record.update(png_sha256=common.sha256_bytes(data), pixels_sha256=pixels[one])
    complete["pixels_sha256"][one] = pixels[one]
    common.write_json(forged, complete)
    common.write_json(WORK / "empty" / (one + ".json"), record)
    code, text = compare("settings", WORK / "empty", WORK / "forward")
    assert code == 1 and "as_expected=5" in text, text


def test_finished_images_are_verified():
    run("verified", limit=2)
    one = sorted((WORK / "verified").glob("*.png"))[0]
    refused("made from something else (images)", run, "verified", limit=3)
    refused("made from something else", run, "verified", limit=2, name="odtsr_base_prompt")
    row = next(row for row in rows_of("odtsr_ground_truth_sentence") if row["id"] == one.stem)
    digest = common.read_json(one.with_suffix(".json"))["run_digest"]
    other = WORK / "another_input.jpg"
    other.write_bytes(b"x")
    refused("another file than when", run_odtsr.finished, WORK / "verified", dict(row, lq=str(other)), digest)
    refused("made by another run", run_odtsr.finished, WORK / "verified", dict(row, prompt="x"), digest)
    one.write_bytes(one.read_bytes() + b"x")
    refused("not the image that was written", run, "verified", limit=2)
    foreign = WORK / "foreign"
    foreign.mkdir()
    (foreign / "a.png").write_bytes(b"")
    refused("holds files but no run.json", run, "foreign")


def test_refusals_of_the_restorer():
    restorer = run_odtsr.Restorer(common.read_setting("odtsr_base_prompt"), WEIGHTS, io.StringIO())
    Image.new("RGB", (100, 128)).save(WORK / "small.png")
    refused("the input is (100, 128)", restorer.restore, {"id": "x", "lq": str(WORK / "small.png"), "prompt": ""})
    refused("the restored image is", run_odtsr.png_bytes, Image.new("RGB", (511, 512)))
    broken = json.loads(json.dumps(WEIGHTS))
    broken["odtsr"]["files"]["weight.pth"]["mtime_ns"] += 1
    refused("not the file whose digest", run_odtsr.used_weights, broken)
    run_odtsr.used_weights(WEIGHTS)


if __name__ == "__main__":
    failed = 0
    for name, test in [(n, t) for n, t in globals().items() if n.startswith("test_") and callable(t)]:
        if len(sys.argv) > 1 and sys.argv[1] not in name:
            continue
        begin, words = time.time(), list(sys.argv)
        try:
            test()
            print("ok      %s (%.0f s)" % (name, time.time() - begin), flush=True)
        except BaseException:
            failed += 1
            print("FAILED  %s\n%s" % (name, traceback.format_exc()), flush=True)
        sys.argv = words
    print("ODTSR_RESTORER_TESTS failed=%d" % failed)
    raise SystemExit(failed > 0)
