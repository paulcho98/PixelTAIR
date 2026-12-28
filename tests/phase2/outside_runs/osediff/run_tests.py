"""CPU tests: python run_tests.py [name filter]     (ScaleSR environment; no card is used, nvidia-smi is a stand-in)

The model, the tagger and the Phase-1 modules are replaced by stand-ins that answer with the saved pictures; everything
else (prompt files, saved records, manifests) is real and only read. Temporary files go below $TMPDIR.
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import traceback
import types
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
TREE = Path(__file__).resolve().parents[4]
CODE = TREE / "scripts/phase2/outside_runs/osediff"
sys.path[:0] = [str(CODE), str(TREE)]

import compare_with_saved  # noqa: E402
import numpy as np  # noqa: E402
import places  # noqa: E402
import restore_with_prompts  # noqa: E402
from PIL import Image  # noqa: E402

LAUNCHER = Path("/work/pixeltair_runs/phase2/launch/rerun_osediff_with_sentence.sh")
SCORING = Path("/work/ScaleSR-p2/scripts/phase2/outside_systems")  # not in the frozen tree
OSEDIFF_PYTHON = "/work/envs/pixeltair_p1_osediff/bin/python"


def call(main, *arguments):
    """(exit code or message, printed text)"""
    sys.argv, out, code = ["program", *map(str, arguments)], io.StringIO(), 0
    with contextlib.redirect_stdout(out):
        try:
            main()
        except SystemExit as end:
            code = end.code or 0
    return code, out.getvalue()


def stand_ins(test_set, other_tag=None, stop_after=None, wrong_pixels=False):
    """The Phase-1 modules, answering for the saved run of `test_set`. The picture of an image is the saved one if the
    model gets the saved prompt, and a slightly brighter one otherwise."""
    saved, log = places.saved_run(test_set)
    entries, made = {entry["id"]: entry for entry in log}, []
    pixels_of = {row["lq"]: entries[row["id"]] for row in places.read_lines(places.MANIFESTS[test_set])}

    def restore(model, prompter, picture, device, seed, color_fix, stages):
        if stop_after is not None and len(made) == stop_after + 2:  # two warm-up runs
            raise KeyboardInterrupt
        entry = pixels_of[picture.lq]
        prompt = prompter([entry["id"]])[0]
        made.append(prompt)
        pixels = np.asarray(Image.open(places.saved_folder(test_set) / "images" / (entry["id"] + ".png")))
        if prompt != entry["prompt"] or wrong_pixels:
            pixels = np.where(pixels < 255, pixels + 1, pixels).astype(np.uint8)
        return Image.fromarray(pixels), prompt

    class Opened:
        def __init__(self, path):
            self.lq = str(path)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def convert(self, mode):
            return self

    class Clip:
        def __call__(self, prompt, truncation):
            lines = places.prompts(test_set)[1]
            return types.SimpleNamespace(input_ids=[0] * next(
                line["clip_tokens"] if line["prompt"] == prompt else line["clip_tokens_tags_only"] for line, entry in zip(lines, log)
                if prompt in (line["prompt"], entry["prompt"])))

    class Prompter:
        tagger = types.SimpleNamespace(record=lambda: saved["tagger"])

        def __call__(self, images):
            return [other_tag or entries[images[0]]["prompt"]]

    phase1 = types.ModuleType("infer_osediff_matched")
    phase1.UPSTREAM_TEST, phase1.ATTENTION_KERNELS = saved["upstream_test_settings"], saved["attention_kernels"]
    phase1.check_weights = lambda args: saved["checkpoint"]
    phase1.Image = types.SimpleNamespace(open=Opened)
    phase1.Stages = lambda: types.SimpleNamespace(seconds={"all": 0.1})
    phase1.by_stage = lambda model, run: run()
    phase1.differences = lambda first, second: {}
    phase1.restore = restore
    matched = types.ModuleType("matched")
    matched.RELEASED, matched.SD21 = Path(saved["arguments"]["weights"]), "sd21"
    matched.one_card = lambda device: device
    matched.code_hashes = lambda: saved["code_sha256"]
    matched.checked_sd21 = lambda: saved["sd21_base"]
    matched.upstream_args = lambda folder: types.SimpleNamespace()
    matched.runtime = lambda: dict(saved["runtime"])
    prompts = types.ModuleType("prompts")
    prompts.make_prompter = lambda args, device: (Prompter(), {})
    osediff = types.ModuleType("osediff")
    osediff.OSEDiff_test = lambda args: types.SimpleNamespace(tokenizer=Clip())
    sys.modules.update(infer_osediff_matched=phase1, matched=matched, prompts=prompts, osediff=osediff)
    return made


def arguments(root, setting, limit=4, test_set="satext_lv2"):
    return ["--setting", setting, "--test-set", test_set, "--limit", limit, "--output-root", root]


def test_own_tags_reproduce_the_saved_pictures(root):
    stand_ins("satext_lv2")
    assert call(restore_with_prompts.main, *arguments(root, places.OWN_TAGS))[0] == 0
    code, text = call(compare_with_saved.main, *arguments(root, places.OWN_TAGS))
    assert code == 0 and "4 pictures, 0 differ" in text, text


def test_other_pixels_fail_the_comparison(root):
    stand_ins("satext_lv2", wrong_pixels=True)
    call(restore_with_prompts.main, *arguments(root, places.OWN_TAGS))
    code, text = call(compare_with_saved.main, *arguments(root, places.OWN_TAGS))
    assert code == 1 and "same prompt, other pixels (largest difference 1" in text, text


def test_sentence_reaches_the_model(root):
    made = stand_ins("satext_lv2")
    assert call(restore_with_prompts.main, *arguments(root, places.SENTENCE))[0] == 0
    assert made[2:] == [line["prompt"] for line in places.prompts("satext_lv2")[1][:4]]
    assert all(prompt.startswith('The image features the texts "') for prompt in made)
    code, text = call(compare_with_saved.main, *arguments(root, places.SENTENCE))
    assert code == 0 and "4 pictures, 4 differ" in text, text


def test_interrupted_run_goes_on(root):
    folder = places.output_folder(root, places.SENTENCE, "satext_lv2", 4)
    stand_ins("satext_lv2", stop_after=2)
    try:
        call(restore_with_prompts.main, *arguments(root, places.SENTENCE))
        raise AssertionError("not interrupted")
    except KeyboardInterrupt:
        pass
    assert not (folder / "complete.json").exists() and len(list((folder / "images").iterdir())) == 2
    assert call(compare_with_saved.main, *arguments(root, places.SENTENCE))[0] == 2
    with (folder / "images.jsonl").open("a") as log:
        log.write('{"id": "half a li')
    made = stand_ins("satext_lv2")
    assert call(restore_with_prompts.main, *arguments(root, places.SENTENCE))[0] == 0
    assert len(made) == 2 + 2  # two warm-up runs, the two missing images
    run = places.read_json(folder / "run.json")
    assert run["status"] == "complete" and [s["images_finished_before"] for s in run["starts"]] == [0, 2]
    assert call(compare_with_saved.main, *arguments(root, places.SENTENCE))[0] == 0
    assert "finished before" in call(restore_with_prompts.main, *arguments(root, places.SENTENCE))[1]


def test_changed_picture_and_other_settings_are_refused(root):
    folder = places.output_folder(root, places.SENTENCE, "satext_lv2", 4)
    stand_ins("satext_lv2")
    call(restore_with_prompts.main, *arguments(root, places.SENTENCE))
    (folder / "complete.json").rename(folder / "aside.json")
    run = places.read_json(folder / "run.json")
    places.write_json(folder / "run.json", {**run, "seed": 1})
    assert "other settings (seed)" in call(restore_with_prompts.main, *arguments(root, places.SENTENCE))[0]
    places.write_json(folder / "run.json", run)
    picture = next((folder / "images").iterdir())
    picture.write_bytes(picture.read_bytes() + b"x")
    assert "changed after it was written" in call(restore_with_prompts.main, *arguments(root, places.SENTENCE))[0]
    (folder / "aside.json").rename(folder / "complete.json")
    assert call(compare_with_saved.main, *arguments(root, places.SENTENCE))[0] == 2


def test_other_tags_or_code_are_refused(root):
    stand_ins("satext_lv2", other_tag="cat, ,")
    assert "the tagger gives" in call(restore_with_prompts.main, *arguments(root, places.SENTENCE))[0]
    stand_ins("satext_lv2")
    sys.modules["matched"].code_hashes = lambda: {}
    assert "not the code of the saved run" in call(restore_with_prompts.main, *arguments(root, places.OWN_TAGS))[0]
    stand_ins("satext_lv2")
    runtime = sys.modules["matched"].runtime()
    sys.modules["matched"].runtime = lambda: {**runtime, "card": "another card"}
    assert "versions or kind of card" in call(restore_with_prompts.main, *arguments(root, places.OWN_TAGS))[0]


def test_prompt_files(root):
    """The files are what the builder makes now (it compares every image with the saved ScaleSR runs)."""
    done = subprocess.run([sys.executable, CODE / "build_prompts.py", "--check"], capture_output=True, text=True)
    assert done.returncode == 0 and "the same prompts" in done.stdout, done.stderr
    for test_set in places.MANIFESTS:
        saved = {entry["id"]: entry["prompt"] for entry in places.saved_run(test_set)[1]}
        for line in places.prompts(test_set)[1]:
            words = ", ".join(f'"{word}"' for word in line["words"])
            wanted = f"The image features the texts {words}. {saved[line['id']]}" if words else saved[line["id"]]
            assert line["prompt"] == wanted, line["id"]


def test_token_counts_with_the_tokenizer_of_the_restorer(root):
    """In OSEDiff's own environment: the counts, and what is cut, from the token ids that the text encoder really gets."""
    program = """
import json, sys
from transformers import AutoTokenizer
clip = AutoTokenizer.from_pretrained(sys.argv[1], subfolder="tokenizer", local_files_only=True)
small = lambda text: "".join(text.lower().split())
count = 0
for path in sys.argv[2:]:
    for row in map(json.loads, open(path, encoding="utf-8")):
        whole = clip(row["prompt"], truncation=False).input_ids
        seen = clip(row["prompt"], max_length=clip.model_max_length, padding="max_length", truncation=True).input_ids
        assert len(whole) == row["clip_tokens"] and len(seen) == 77, row["id"]
        cut = bool(row["words_cut"] or row["tags_cut"])
        if len(whole) <= 77:
            assert not cut, row["id"]
            continue
        text = small(clip.decode(seen[1:76]))
        words = "".join(small('"' + w + '",') for w in row["words"][:len(row["words"]) - len(row["words_cut"])])
        assert words[:-1] in text, (row["id"], words, text)
        if row["words_cut"]:
            assert words + small('"' + row["words_cut"][0]) not in text, row["id"]
        elif row["tags_cut"]:
            tags = row["tags"].split(", ")
            kept = tags[:len(tags) - len(row["tags_cut"])]
            assert text.split('".')[-1].startswith(small(",".join(kept))), (row["id"], text)
            assert not text.endswith(small(",".join(tags))), row["id"]
        count += 1
print(count)
"""
    done = subprocess.run([OSEDIFF_PYTHON, "-c", program, "/work/OSEDiff/preset/models/stable-diffusion-2-1-base",
                           *(CODE / "prompts" / f"{name}.jsonl" for name in places.MANIFESTS)], capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.strip() == "14", done.stdout + done.stderr


def test_registry_row(root):
    """The row passes the check of the scoring code, beside the rows that are there."""
    program = """
import json, os, sys
sys.path.insert(0, sys.argv[1])
import outside_setup as s
rows = {**s.common.read_json(s.HERE / "registry.json")["rows"], **json.load(open(sys.argv[2]))["rows"]}
s.check_registry(rows)
print(sorted(json.load(open(sys.argv[2]))["rows"]))
"""
    done = subprocess.run([sys.executable, "-c", program, SCORING, CODE / "registry_row.json"],
                          capture_output=True, text=True, env={**os.environ, "OUTSIDE_SCRATCH": "/storage/pixeltair_phase2_tmp/outside_systems/registry_row_test"})
    assert done.returncode == 0 and "osediff_released_ground_truth_sentence" in done.stdout, done.stderr
    images = places.read_json(CODE / "registry_row.json")["rows"]["osediff_released_ground_truth_sentence"]["images"]
    assert images == {name: str(places.output_folder(places.OUTPUT, places.SENTENCE, name) / "images") for name in places.MANIFESTS}


def test_launcher(root):
    """With stand-ins for nvidia-smi and for the restorer, on a card index that does not exist."""
    tree, tools = root / "tree", root / "tools"
    program = tree / "scripts/phase2/outside_runs/osediff/restore_with_prompts.py"
    program.parent.mkdir(parents=True), tools.mkdir()
    program.write_text("import os, sys, time\nprint('STAND-IN', *sys.argv[1:], os.environ['CUDA_VISIBLE_DEVICES'])\n"
                       "time.sleep(float(os.environ.get('STAND_IN_SECONDS', 0)))\nsys.exit(int(os.environ.get('STAND_IN_EXIT', 0)))\n")
    files = subprocess.run("find . -type f ! -name 'FROZEN_*' | xargs sha256sum", shell=True, cwd=tree, capture_output=True, text=True).stdout
    (tree / "FROZEN_FILES.sha256").write_text(files)
    (tools / "nvidia-smi").write_text('#!/bin/bash\ncase "$*" in *memory.used*) echo "GPU-stand-in, ${USED:-2}";; *compute-apps*) echo -n "$PROCESS";; esac\n')
    (tools / "nvidia-smi").chmod(0o755)
    base = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}", "TREE": str(tree), "OUT_ROOT": str(root / "out"),
            "SCRATCH_ROOT": str(root / "scratch"), "MIN_FREE_GB": "0"}

    def launch(*arguments, **changed):
        done = subprocess.run([LAUNCHER, *arguments], capture_output=True, text=True, env={**base, **changed})
        assert done.stdout.splitlines()[-1] == f"RERUN_OSEDIFF_WITH_SENTENCE_EXIT {done.returncode}", done.stdout + done.stderr
        return done.returncode, done.stdout

    code, text = launch("99", "realtext", "--limit", "8")
    assert code == 0 and f"STAND-IN --setting ground_truth_sentence_then_tags --test-set realtext --limit 8 --output-root {root}/out GPU-stand-in" in text, text
    assert "--setting own_tags_only --test-set satext_lv1 --output-root" in launch("99", "satext_lv1", "--own-tags-only")[1]
    assert launch("99", "realtext", STAND_IN_EXIT="7")[0] == 7
    for arguments, changed, message in (
            (("99", "realtext"), {"USED": "500"}, "in use (500 MiB)"), (("99", "realtext"), {"PROCESS": "123"}, "in use by process 123"),
            (("99", "other"), {}, "unknown test set"), (("x", "realtext"), {}, "not a card index"), (("99",), {}, "usage"),
            (("99", "realtext", "--limit"), {}, "needs a number"), (("99", "realtext", "8"), {}, "unknown argument"),
            (("99", "realtext"), {"TREE": ""}, "give a frozen tree"), (("99", "realtext"), {"TREE": str(root)}, "not a frozen tree"),
            (("99", "realtext"), {"OUT_ROOT": "/work/x"}, "which is full"),
            (("99", "realtext"), {"MIN_FREE_GB": "9999999"}, "GB free")):
        code, text = launch(*arguments, **changed)
        assert code == 2 and "REFUSED" in text and message in text and "STAND-IN" not in text, text
    running = subprocess.Popen([LAUNCHER, "99", "realtext"], env={**base, "STAND_IN_SECONDS": "60"}, stdout=subprocess.PIPE, text=True)
    while "STAND-IN" not in running.stdout.readline():
        pass
    assert "is being restored" in launch("99", "realtext")[1]
    running.terminate()
    assert "RERUN_OSEDIFF_WITH_SENTENCE_EXIT 143" in running.stdout.read() and running.wait() == 143
    assert launch("99", "realtext")[0] == 0  # the lock is free again
    program.write_text(program.read_text() + "\n")
    assert "was changed" in launch("99", "realtext")[1]


def main():
    chosen, failed = sys.argv[1] if len(sys.argv) > 1 else "", 0
    for name, test in [(n, t) for n, t in globals().items() if n.startswith("test_") and chosen in n]:
        with tempfile.TemporaryDirectory() as folder:
            try:
                test(Path(folder).resolve())
                print("passed", name, flush=True)
            except Exception:
                failed += 1
                print("FAILED", name, traceback.format_exc(), flush=True)
    print(f"failed: {failed}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
