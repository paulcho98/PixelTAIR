"""CPU tests of the ODTSR prompts, settings, registry rows and launcher.

    TREE=<frozen tree> CUDA_VISIBLE_DEVICES= <ScaleSR python> run_tests.py [name filter]

The launcher runs with stand-ins for nvidia-smi and for run_odtsr.py: no card is asked for or named by its real state.
Everything is written below /storage/pixeltair_phase2_tmp/outside_runs/tests_odtsr and stays there."""
import ast
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise SystemExit("start with CUDA_VISIBLE_DEVICES= (empty)")
sys.dont_write_bytecode = True
TREE = Path(os.environ["TREE"]).resolve()
WORKTREE = Path("/work/ScaleSR-p2")
WORK = Path("/storage/pixeltair_phase2_tmp/outside_runs/tests_odtsr/run_%s_%d" % (time.strftime("%Y%m%d_%H%M%S"), os.getpid()))
WORK.mkdir(parents=True)
sys.path.insert(0, str(TREE / "outside_runs/odtsr"))
import build_odtsr_prompts
import count_odtsr_tokens
import odtsr_common as common

LAUNCHER = Path("/work/pixeltair_runs/phase2/launch/rerun_odtsr.sh")
LINES = {name: {test_set: common.read_rows(TREE / "prompts", name, test_set)[0] for test_set in common.TEST_SETS} for name in common.setting_names()}
BASE, GIVEN, SCRIPT = "odtsr_base_prompt", "odtsr_ground_truth_sentence", "odtsr_released_script_prompt"


def test_settings_differ_only_in_the_prompt():
    assert set(LINES) == {BASE, GIVEN, SCRIPT}
    base = common.read_setting(BASE)
    for name in (GIVEN, SCRIPT):
        other = common.read_setting(name)
        assert {key for key in common.FIELDS if base[key] != other[key]} <= {"name", "title", "prompt", "sources", "notes"}
        assert {key: value for key, value in base["sources"].items() if key != "prompt"}.items() <= other["sources"].items()
    assert base["prompt"] == {"ground_truth_sentence": False, "base": ""} and base["fidelity"] == 1.0
    assert common.read_setting(GIVEN)["prompt"] == {"ground_truth_sentence": True, "base": ""}


def test_settings_say_what_the_repository_does():
    source = (TREE / "odtsr/examples/qwen_image/test_sr.py").read_text()
    infer = (TREE / "odtsr/examples/qwen_image/generator.py").read_text()
    assert 'prompt = """%s"""' % common.SCRIPT_PROMPT in source and "fidelity = 1.0," in source and "tilesize = 64\n" in source
    assert "tile_stride = tilesize - tilesize // 4" in source and '"seed": 42,' in infer and "start_timestep = 750\n" in infer
    assert '"%s"' % (common.SCRIPT_PROMPT) in json.dumps(common.read_setting(SCRIPT))


def test_prompts():
    images = 0
    for test_set in common.TEST_SETS:
        for base, given, script in zip(*(LINES[name][test_set] for name in (BASE, GIVEN, SCRIPT))):
            images += 1
            assert base["id"] == given["id"] == script["id"] and base["lq"] == given["lq"] == script["lq"]
            assert base["prompt"] == "" and script["prompt"] == common.SCRIPT_PROMPT and base["sentence"] is script["sentence"] is None
            quoted = ", ".join('"%s"' % word for word in given["words_in_sentence_order"])
            assert given["prompt"] == given["sentence"] == "The image features the texts %s." % quoted and given["words_in_sentence_order"]
            assert not (base["cut"] or given["cut"] or script["cut"]) and base["tokens"] == 5 < given["tokens"]
            for name in (BASE, GIVEN, SCRIPT):
                assert (TREE / "prompts" / name / test_set / (base["id"] + ".txt")).is_file()
    assert images == 3847


def test_words_are_those_of_the_reviewed_harness():
    """The same lists as in the prompts from which the DiT4SR / UniT results are made."""
    other = Path("/storage/pixeltair_phase2_eval/outside_runs_trees/reruns_r2/prompts/unit_ground_truth_sentence")
    for test_set in common.TEST_SETS:
        theirs = [json.loads(line) for line in (other / (test_set + ".jsonl")).read_text().splitlines()]
        for key in ("id", "lq", "words_in_selection_order", "words_in_sentence_order"):
            assert [row.get(key) for row in theirs] == [row.get(key) for row in LINES[GIVEN][test_set]], (test_set, key)


def test_images_are_those_of_the_evaluation():
    for name, sets in LINES.items():
        for test_set, rows in sets.items():
            manifest = [json.loads(line) for line in build_odtsr_prompts.MANIFESTS[test_set].read_text().splitlines()]
            assert [(row["id"], row["lq"]) for row in rows] == [(row["id"], row["lq"]) for row in manifest], (name, test_set)


def test_composition_and_token_rule():
    compose = build_odtsr_prompts.compose
    assert (compose(None, ""), compose("s.", ""), compose("s.", "b"), compose(None, "b")) == ("", "s.", "s. b", "b")
    template, dropped, limit = count_odtsr_tokens.prompt_encoder(TREE / "odtsr")
    assert dropped == 34 and limit == 1024 and template.count("{}") == 1 and template.startswith("<|im_start|>system\nDescribe the image")
    counts, limit = build_odtsr_prompts.count_tokens(TREE / "odtsr", ["", "word " * 1100])
    assert limit == 1024 and counts[""] == 5 and counts["word " * 1100] > 1024


def test_unknown_settings_are_refused():
    setting = common.read_setting(BASE)
    kept, common.read_json = common.read_json, None
    try:
        for change in ({"seed": 1}, {"fidelity": 2.0}, {"fidelity": 1}, {"color_correction": "adain"}, {"prompt": {"ground_truth_sentence": True, "base": "x"}}, {"more": 1}, {"name": "x"}):
            common.read_json = lambda path: dict(setting, **change)
            try:
                common.read_setting(BASE)
            except SystemExit:
                continue
            raise AssertionError("accepted: %s" % change)
    finally:
        common.read_json = kept


def test_registry_rows_are_accepted_by_the_scoring_code():
    rows = common.read_json(TREE / "outside_runs/odtsr/registry_fragment.json")["rows"]
    folder = WORKTREE / "scripts/phase2/outside_systems"
    names = ("TEXT_GIVEN", "KINDS", "FIELDS", "RESERVED")
    wanted = [node for node in ast.parse((folder / "outside_setup.py").read_text()).body if getattr(node, "name", "") == "check_registry"
              or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names)]
    space = {"re": re, "os": os, "PHASE1_ROWS": {}, "study": SimpleNamespace(TEST_SETS=common.TEST_SETS)}
    exec(compile(ast.Module(wanted, []), "outside_setup.py", "exec"), space)
    present = {key: value for key, value in common.read_json(folder / "registry.json")["rows"].items() if key not in rows}
    space["check_registry"]({**present, **rows})
    assert set(rows) == set(LINES)
    for name, row in rows.items():
        setting = common.read_setting(name)
        assert (row["text_given"] == "ground-truth text") == setting["prompt"]["ground_truth_sentence"]
        for test_set, images in row["images"].items():
            assert Path(images) == common.output_folder(setting, test_set, "/storage/TAIR", "/x", "/t")


def test_output_folders():
    setting = common.read_setting(BASE)
    folder = lambda *more: str(common.output_folder(setting, "realtext", "/r", "/s", "/trees/t1", *more))
    assert folder() == "/r/ODTSR/odtsr_base_prompt/realtext"
    assert folder(8) == "/s/checks_odtsr/t1/first_8_images/odtsr_base_prompt/realtext"
    assert folder(8, True) == "/s/checks_odtsr/t1/first_8_images_last_image_first/odtsr_base_prompt/realtext"
    assert folder(None, True) == "/s/checks_odtsr/t1/all_images_last_image_first/odtsr_base_prompt/realtext"


# ---------------------------------------------------------------- the launcher with stand-ins

RUNNER = '''import json, os, sys, time
print("STAND-IN", json.dumps(sys.argv[1:]), os.environ["CUDA_VISIBLE_DEVICES"], os.getcwd(), os.environ["PYTHONPATH"], flush=True)
for name in ("HF_HOME", "TORCH_HOME", "TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "MODELSCOPE_CACHE", "CUPY_CACHE_DIR"):
    assert os.environ[name].startswith(os.environ["SCRATCH_ROOT"]) and os.path.isdir(os.environ[name]), name
assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"
time.sleep(float(os.environ.get("STAND_IN_SECONDS", "0")))
sys.exit(int(os.environ.get("STAND_IN_CODE", "0")))
'''
SMI = '''#!/bin/bash
[ "$1 $2" = "-i 77" ] || { echo "No devices were found"; exit 6; }
case "$3" in
  --query-gpu=uuid,memory.used) echo "GPU-00000000-stand-in, ${SMI_USED:-2}" ;;
  --query-compute-apps=pid) echo -n "${SMI_PROCESS:-}" ;;
  *) exit 9 ;;
esac
'''


def launcher_tree():
    tree = WORK / "tree"
    if not tree.exists():
        (tree / "odtsr").mkdir(parents=True)
        shutil.copytree(TREE / "outside_runs", tree / "outside_runs")
        (tree / "outside_runs/odtsr/run_odtsr.py").write_text(RUNNER)
        subprocess.run("find . -type f ! -name FROZEN_FILES.sha256 -print0 | sort -z | xargs -0 sha256sum > FROZEN_FILES.sha256", shell=True, cwd=tree, check=True)
        (WORK / "bin").mkdir()
        (WORK / "bin/nvidia-smi").write_text(SMI)
        (WORK / "bin/nvidia-smi").chmod(0o755)
    return tree


def start(*words, **changes):
    environment = dict(os.environ, PATH="%s:%s" % (WORK / "bin", os.environ["PATH"]), TREE=str(launcher_tree()),
                       OUT_ROOT=str(WORK / "results"), SCRATCH_ROOT=str(WORK / "scratch"), MIN_FREE_GB="1")
    environment.update({key: str(value) for key, value in changes.items()})
    return subprocess.Popen([str(LAUNCHER), *map(str, words)], env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)


def launch(*words, **changes):
    process = start(*words, **changes)
    text = process.communicate(timeout=60)[0]
    assert text.rstrip().endswith("RERUN_ODTSR_EXIT %d" % process.returncode), text
    return process.returncode, text


def test_launcher_starts_the_runner_with_the_right_words():
    code, text = launch(77, BASE, "satext_lv2")
    assert code == 0 and str(WORK / "results/ODTSR/odtsr_base_prompt/satext_lv2") in text and "GPU-00000000-stand-in" in text, text
    assert "%s/odtsr %s/odtsr:%s/odtsr/examples/qwen_image" % ((launcher_tree(),) * 3) in text and "--limit" not in text, text
    code, text = launch(77, GIVEN, "realtext", "--limit", 8, "--reversed")
    assert code == 0 and "checks_odtsr/tree/first_8_images_last_image_first/%s/realtext" % GIVEN in text and '"--limit", "8", "--reversed"' in text, text
    assert launch(77, BASE, "satext_lv2", STAND_IN_CODE=3)[0] == 3


def test_launcher_refuses():
    good = (77, BASE, "realtext")
    changed, added = WORK / "changed", WORK / "added"
    shutil.copytree(launcher_tree(), changed)
    (changed / "outside_runs/odtsr/odtsr_common.py").write_text("print('/tmp')\n")
    shutil.copytree(launcher_tree(), added)
    (added / "odtsr/json.py").write_text("")
    for words, changes, expected in (
            (good, {"SMI_USED": 500}, "in use (500 MiB)"), (good, {"SMI_PROCESS": 123}, "in use by process 123"),
            ((76, *good[1:]), {}, "no answer for card 76"), (("7a", *good[1:]), {}, "not a card index"),
            ((77, "odtsr", "realtext"), {}, "unknown setting"), ((77, "../x", "realtext"), {}, "not a setting"),
            ((77, BASE, "satext"), {}, "unknown test set"), ((*good, "--limit", "0"), {}, "not --limit"), ((*good, "--limit"), {}, "not --limit"),
            ((*good, "more"), {}, "unknown word"), (good[:2], {}, "usage"), (good, {"TREE": ""}, "give a frozen tree"), (good, {"TREE": WORK}, "not a frozen tree"),
            (good, {"TREE": changed}, "tree was changed"), (good, {"TREE": added}, "has files that it did not have"),
            (good, {"OUT_ROOT": "/work/x"}, "not below /storage"),
            (good, {"OUT_ROOT": "/storage/../x"}, "leads to"), (good, {"MIN_FREE_GB": 99999}, "GB free")):
        code, text = launch(*words, **changes)
        assert code == 2 and "REFUSED" in text and expected in text and "STAND-IN" not in text, (words, changes, text)


def test_launcher_holds_the_card_and_ends_with_its_job():
    first = start(77, BASE, "realtext", STAND_IN_SECONDS=30)
    while "STAND-IN" not in (line := first.stdout.readline()):
        assert line, "the stand-in did not start"
    code, text = launch(77, BASE, "satext_lv1")
    assert code == 2 and "starting or running on card 77" in text, text
    os.kill(first.pid, signal.SIGTERM)
    text = first.communicate(timeout=30)[0]
    assert "RERUN_ODTSR_EXIT 143" in text, text
    assert not subprocess.run(["pgrep", "-g", str(first.pid)], stdout=subprocess.PIPE, text=True).stdout.split()
    assert launch(77, BASE, "satext_lv1")[0] == 0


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
    print("ODTSR_TESTS failed=%d" % failed)
    raise SystemExit(failed > 0)
