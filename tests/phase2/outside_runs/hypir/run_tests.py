"""CPU tests of the HYPIR settings, prompts, registry rows, launcher and comparison tools.

    TREE=<frozen tree> CUDA_VISIBLE_DEVICES= <ScaleSR python> run_tests.py [name filter]

The launcher runs with stand-ins for nvidia-smi and for the runner: no card is asked for or named by its real state.
Everything is written below /storage/pixeltair_phase2_tmp/outside_runs/tests and stays there."""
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
CODE = TREE / "outside_runs/hypir"
WORKTREE = Path("/work/ScaleSR-p2")
WORK = Path("/storage/pixeltair_phase2_tmp/outside_runs/tests/hypir_%s_%d" % (time.strftime("%Y%m%d_%H%M%S"), os.getpid()))
WORK.mkdir(parents=True)
sys.path[:0] = [str(CODE), str(WORKTREE)]
import numpy as np
from PIL import Image

import build_prompts
import hypir_common as common

LAUNCHER = Path("/work/pixeltair_runs/phase2/launch/rerun_hypir.sh")
NAMES = common.setting_names()
LINES = {name: {test_set: common.read_rows(TREE / "prompts", name, test_set)[0] for test_set in common.TEST_SETS} for name in NAMES}
PAIRS = (("hypir_ground_truth_sentence", "hypir_base_prompt"), ("hypir_ground_truth_sentence_only", "hypir_empty_prompt"))


def test_the_tree_is_the_working_tree():
    for name in ("hypir", "dit4sr_unit"):
        for path in (TREE / "outside_runs" / name).rglob("*"):
            if path.is_file():
                assert path.read_bytes() == (WORKTREE / "scripts/phase2/outside_runs" / path.relative_to(TREE / "outside_runs")).read_bytes(), path
    shown = subprocess.run(["git", "-C", str(common.REPOSITORY), "status", "--porcelain"], stdout=subprocess.PIPE, text=True, check=True).stdout
    assert shown == "", shown
    for path in (TREE / "HYPIR").rglob("*"):
        if path.is_file():
            assert path.read_bytes() == (common.REPOSITORY / path.relative_to(TREE / "HYPIR")).read_bytes(), path


def test_settings_have_the_values_of_the_readme():
    command = (common.REPOSITORY / "README.md").read_text().split("python test.py \\\n", 1)[1].split("```", 1)[0]
    given = dict(re.findall(r"--(\w+) ([^\s\\]+)", command))
    modules = re.search(r"LORA_MODULES_LIST=\(([^)]*)\)", (common.REPOSITORY / "README.md").read_text()).group(1).split()
    values = common.HYPIR_VALUES
    for key in ("model_t", "coeff_t", "lora_rank", "scale_by", "upscale", "patch_size", "stride"):
        assert given[key] == str(values[key]), key
    assert modules == values["lora_modules"]
    for name in NAMES:
        setting = common.read_setting(name)
        assert str(setting["seed"]) == given["seed"] and setting["hypir"] == values


def test_ground_truth_settings_differ_from_their_base_only_in_the_sentence():
    assert sorted(name for pair in PAIRS for name in pair) == NAMES
    for given, base in PAIRS:
        one, other = common.read_setting(given), common.read_setting(base)
        assert one["prompt"].pop("ground_truth_sentence") is True and other["prompt"].pop("ground_truth_sentence") is False
        for key in common.FIELDS - {"name", "title", "sources", "notes"}:
            assert one[key] == other[key], (given, key)
        for test_set in common.TEST_SETS:
            for a, b in zip(LINES[given][test_set], LINES[base][test_set]):
                assert (a["id"], a["lq"]) == (b["id"], b["lq"]) and not b["sentence"] and a["sentence"]
                assert a["prompt"] == (a["sentence"] + " " + b["prompt"] if b["prompt"] else a["sentence"])


def test_the_words_are_those_of_the_other_systems():
    """The reviewed DiT4SR / UniT prompt lists and OSEDiff's hold the same words in the same order for all 3,847 images."""
    reviewed = Path("/storage/pixeltair_phase2_eval/outside_runs_trees/reruns_r2/prompts/unit_ground_truth_sentence")
    count = 0
    for test_set in common.TEST_SETS:
        others = [json.loads(line) for line in (reviewed / (test_set + ".jsonl")).read_text().splitlines()]
        osediff = [json.loads(line) for line in (WORKTREE / "scripts/phase2/outside_runs/osediff/prompts" / (test_set + ".jsonl")).read_text().splitlines()]
        for given, _ in PAIRS:
            rows = LINES[given][test_set]
            assert len(rows) == len(others) == len(osediff)
            for row, other, third in zip(rows, others, osediff):
                assert row["id"] == other["id"] == third["id"] and row["lq"] == other["lq"]
                assert row["words"] == other["words_in_sentence_order"] == third["words"]
                assert row["sentence"] == third["sentence"] == 'The image features the texts %s.' % ", ".join('"%s"' % word for word in row["words"])
        count += len(rows)
    assert count == 3847


def test_captions_are_the_stored_ones():
    source = Path("/mnt/nvme1n1/labmate/cvpr26/DiT4SR/result_vlm/orig_dit4sr")
    for test_set, rows in LINES["hypir_base_prompt"].items():
        for row in rows:
            assert row["prompt"] == (source / test_set / "llava13b_prompt" / (row["id"] + ".txt")).read_text(encoding="utf-8")
    assert all(row["prompt"] == "" for rows in LINES["hypir_empty_prompt"].values() for row in rows)


def test_images_are_those_of_the_evaluation():
    for name, sets in LINES.items():
        for test_set, rows in sets.items():
            manifest = [json.loads(line) for line in build_prompts.reviewed.MANIFESTS[test_set].read_text().splitlines()]
            assert [(row["id"], row["lq"]) for row in rows] == [(row["id"], row["lq"]) for row in manifest], (name, test_set)
            assert all(row["id"] + ".png" == one["evaluator_filename"] for row, one in zip(rows, manifest))
    for rows in LINES["hypir_base_prompt"].values():
        for row in rows:
            with Image.open(row["lq"]) as image:
                assert image.size == (128, 128), row["lq"]


def test_what_the_tokenizer_cuts():
    long = {"prompt": 'The image features the texts "%s", "LAST". rest' % " ".join(["word"] * 80), "words": [" ".join(["word"] * 80), "LAST"]}
    short = {"prompt": 'The image features the texts "A", "A.B!". rest', "words": ["A", "A.B!"]}
    one, other, none = build_prompts.look_at([(long["prompt"], long["words"]), (short["prompt"], short["words"]), ("", [])])
    assert one["tokens"] > 77 and one["words_not_seen_whole"] == long["words"]
    assert other["words_not_seen_whole"] == [] and other["tokens"] < 77 and none["tokens"] == 2
    assert all(row["same_in_small_letters"] for sets in LINES.values() for rows in sets.values() for row in rows)
    for given, _ in PAIRS:
        for rows in LINES[given].values():
            assert [row["id"] for row in rows if row["words_not_seen_whole"]] == [row["id"] for row in rows if row["sentence_cut"]]


def test_registry_rows_are_accepted_by_the_scoring_code():
    rows = common.read_json(CODE / "registry_fragment.json")["rows"]
    folder = WORKTREE / "scripts/phase2/outside_systems"
    source = ast.parse((folder / "outside_setup.py").read_text())
    wanted = [node for node in source.body if getattr(node, "name", "") == "check_registry" or (
        isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("TEXT_GIVEN", "KINDS", "FIELDS", "RESERVED"))]
    space = {"re": re, "os": os, "PHASE1_ROWS": {}, "study": SimpleNamespace(TEST_SETS=common.TEST_SETS)}
    exec(compile(ast.Module(wanted, []), "outside_setup.py", "exec"), space)
    present = {key: value for key, value in common.read_json(folder / "registry.json")["rows"].items() if key not in rows}
    space["check_registry"]({**present, **rows})
    assert sorted(rows) == NAMES
    for name, row in rows.items():
        setting = common.read_setting(name)
        assert row["title"] == setting["title"]
        for test_set, images in row["images"].items():
            assert Path(images) == common.output_folder(setting, test_set, "/storage/TAIR", "/x")
        expected = "ground-truth text" if setting["prompt"]["ground_truth_sentence"] else "automatic caption" if setting["prompt"]["caption"] == common.STORED_CAPTION else "none"
        assert row["text_given"] == expected, name


def test_output_folders_and_settings():
    setting = common.read_setting("hypir_base_prompt")
    where = lambda *more: str(common.output_folder(setting, "realtext", "/r", "/s", *more))
    assert where() == "/r/HYPIR/hypir_base_prompt/realtext" and where(8) == "/s/checks_hypir/first_8_images/hypir_base_prompt/realtext"
    assert where(None, True) == "/s/checks_hypir/all_images_last_image_first/hypir_base_prompt/realtext"
    folder, before = WORK / "settings", common.HERE
    folder.mkdir()
    common.HERE = WORK
    try:
        for change in ({"seed": 1}, {"more": 1}, {"name": "x"}, {"hypir": dict(setting["hypir"], stride=512)}, {"prompt": {"ground_truth_sentence": False, "caption": "?"}}):
            (folder / "changed.json").write_text(json.dumps(dict(setting, name="changed") | change))
            try:
                common.read_setting("changed")
            except SystemExit:
                continue
            raise AssertionError("accepted: %s" % change)
    finally:
        common.HERE = before


# ---------------------------------------------------------------- the launcher with stand-ins

RUNNER = '''import json, os, sys, time
print("STAND-IN", json.dumps(sys.argv[1:]), os.environ["CUDA_VISIBLE_DEVICES"], os.getcwd(), os.environ["PYTHONPATH"], os.environ["HF_HOME"], os.environ["HF_HUB_OFFLINE"], flush=True)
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
        (tree / "HYPIR").mkdir(parents=True)
        shutil.copytree(TREE / "outside_runs", tree / "outside_runs")
        (tree / "outside_runs/hypir/restore_with_hypir.py").write_text(RUNNER)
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
    assert text.rstrip().endswith("RERUN_HYPIR_EXIT %d" % process.returncode), text
    return process.returncode, text


def test_launcher_starts_the_runner_with_the_right_words():
    code, text = launch(77, "hypir_base_prompt", "satext_lv2")
    assert code == 0 and str(WORK / "results/HYPIR/hypir_base_prompt/satext_lv2") in text and "GPU-00000000-stand-in" in text, text
    assert "%s/HYPIR %s/HYPIR %s/hf 1" % (launcher_tree(), launcher_tree(), WORK / "scratch") in text and "--limit" not in text, text
    code, text = launch(77, "hypir_ground_truth_sentence", "realtext", "--limit", 8, "--reversed")
    assert code == 0 and "checks_hypir/first_8_images_last_image_first/hypir_ground_truth_sentence/realtext" in text and '"--limit", "8", "--reversed"' in text, text
    assert launch(77, "hypir_base_prompt", "satext_lv2", STAND_IN_CODE=3)[0] == 3


def test_launcher_refuses():
    good = (77, "hypir_base_prompt", "realtext")
    changed, added = WORK / "changed", WORK / "added"
    shutil.copytree(launcher_tree(), changed)
    (changed / "outside_runs/hypir/hypir_common.py").write_text("print('/tmp')\n")
    shutil.copytree(launcher_tree(), added)
    (added / "HYPIR/json.py").write_text("")
    for words, changes, expected in (
            (good, {"SMI_USED": 500}, "in use (500 MiB)"), (good, {"SMI_PROCESS": 123}, "in use by process 123"),
            ((76, *good[1:]), {}, "no answer for card 76"), (("7a", *good[1:]), {}, "not a card index"),
            ((77, "hypir", "realtext"), {}, "unknown setting"), ((77, "../x", "realtext"), {}, "not a setting"),
            ((77, "hypir_base_prompt", "p0_reference"), {}, "unknown test set"),
            ((*good, "--limit", "0"), {}, "not --limit"), ((*good, "--limit"), {}, "not --limit"), ((*good, "more"), {}, "unknown word"),
            (good[:2], {}, "usage"), (good, {"TREE": ""}, "give a frozen tree"), (good, {"TREE": WORK}, "not a frozen tree"),
            (good, {"TREE": changed}, "tree was changed"), (good, {"TREE": added}, "has files that it did not have"),
            (good, {"OUT_ROOT": "/work/x"}, "not below /storage"),
            (good, {"OUT_ROOT": "/storage/../x"}, "leads to"), (good, {"MIN_FREE_GB": 99999}, "GB free")):
        code, text = launch(*words, **changes)
        assert code == 2 and "REFUSED" in text and expected in text and "STAND-IN" not in text, (words, changes, text)


def test_launcher_holds_the_card_and_ends_with_its_job():
    first = start(77, "hypir_base_prompt", "realtext", STAND_IN_SECONDS=30)
    for _ in range(100):
        if "STAND-IN" in first.stdout.readline():
            break
    code, text = launch(77, "hypir_base_prompt", "satext_lv1")
    assert code == 2 and "starting or running on card 77" in text, text
    os.kill(first.pid, signal.SIGTERM)
    text = first.communicate(timeout=30)[0]
    assert "RERUN_HYPIR_EXIT 143" in text, text
    assert not subprocess.run(["pgrep", "-g", str(first.pid)], stdout=subprocess.PIPE, text=True).stdout.split()
    assert launch(77, "hypir_base_prompt", "satext_lv1")[0] == 0


# ---------------------------------------------------------------- the comparison tools

def finished_run(name, setting, count=3, value=9, special=None, change=None):
    """A completed output folder as restore_with_hypir.py writes it, with small one-colour images."""
    folder = WORK / name
    folder.mkdir()
    rows, sha256 = common.read_rows(TREE / "prompts", setting, "realtext")
    made_from = {"setting": common.read_setting(setting), "test_set": "realtext", "images": count, "prompt_list_sha256": sha256, "weights": 1,
                 "code": {"tree": str(TREE), "files_sha256": common.sha256_file(TREE / "FROZEN_FILES.sha256")}, "environment": 1, **(change or {})}
    common.write_json(folder / "run.json", {"made_from": made_from})
    hashes = {}
    for number, row in enumerate(rows[:count]):
        image = np.full((8, 8, 3), value if special is None or number != special[0] else special[1], np.uint8)
        path = folder / (row["id"] + ".png")
        Image.fromarray(image).save(path)
        hashes[row["id"]] = common.sha256_bytes(image.tobytes())
        common.write_json(folder / (row["id"] + ".json"), {"id": row["id"], "prompt": row["prompt"], "run_digest": common.digest(made_from),
                                                           "pixels_sha256": hashes[row["id"]], "png_sha256": common.sha256_file(path)})
    common.write_json(folder / "COMPLETE.json", {"images": count, "run_digest": common.digest(made_from), "pixels_sha256": hashes})
    return folder


def tool(name, *words, tree=TREE):
    done = subprocess.run([sys.executable, str(TREE / "outside_runs" / name), *map(str, words)], stdout=subprocess.PIPE, text=True, env=dict(os.environ, TREE=str(tree)))
    return done.returncode, done.stdout


def test_order_check_with_the_reviewed_comparison():
    base = "hypir_base_prompt"
    one, two, other = finished_run("order_1", base), finished_run("order_2", base), finished_run("order_3", base, special=(2, 10))
    assert tool("dit4sr_unit/compare_images.py", one, "--with", two)[0] == 0
    code, text = tool("dit4sr_unit/compare_images.py", one, "--with", other)
    assert code == 1 and "images=3 identical=2" in text, text
    (two / "COMPLETE.json").unlink()
    code, text = tool("dit4sr_unit/compare_images.py", one, "--with", two)
    assert code == 2 and "COMPLETE.json is missing" in text, text


def test_compare_settings():
    given, base = PAIRS[0]
    compare = lambda *words, **more: tool("hypir/compare_settings.py", *words, **more)
    without, changed = finished_run("run_without", base), finished_run("run_changed", given, value=30)
    code, text = compare(without, changed)
    assert code == 0 and "COMPARE_SETTINGS images=3 changed=3 without_a_sentence=0 not_as_expected=0" in text, text
    code, text = compare(without, finished_run("one_equal", given, value=30, special=(1, 9)))
    assert code == 1 and "changed=2" in text and "not_as_expected=1" in text, text
    interrupted, damaged = finished_run("interrupted", given), finished_run("damaged", given, value=30)
    (interrupted / "COMPLETE.json").unlink()
    first = sorted(damaged.glob("*.png"))[0]
    first.write_bytes((without / first.name).read_bytes())
    for words, expected, more in (
            ((without, interrupted), "COMPLETE.json is missing", {}), ((without, damaged), "not the image that the run wrote", {}),
            ((changed, without), "differ in more than the sentence", {}), ((without, without), "in setting and prompts alone", {}),
            ((without, finished_run("fewer", given, count=2)), "in setting and prompts alone", {}),
            ((without, finished_run("other_weights", given, change={"weights": 2})), "in setting and prompts alone", {}),
            ((without, finished_run("other_tree", given, change={"code": {"tree": "/earlier", "files_sha256": "0"}})), "another tree", {}),
            ((without, finished_run("other_pair", "hypir_ground_truth_sentence_only")), "differ in more than the sentence", {}),
            ((without, finished_run("other_list", given, change={"prompt_list_sha256": "0"})), "another prompt list", {}),
            ((without, changed), "give the frozen tree", {"tree": ""})):
        code, text = compare(*words, **more)
        assert code == 2 and expected in text and "COMPARE_SETTINGS" not in text, (words, text)


def test_descriptions_do_not_claim_the_paper_version():
    for name in NAMES:
        notes = " ".join(common.read_setting(name)["notes"])
        assert "is not established" in notes and "rank 64" in notes
    for row in common.read_json(CODE / "registry_fragment.json")["rows"].values():
        assert "not established" in row["version"] and "231" in row["version"]


def test_the_tables_show_the_qualifications():
    """outside_rows.py shows title, text_given and text_form only."""
    for name, row in common.read_json(CODE / "registry_fragment.json")["rows"].items():
        given, shown = common.read_setting(name)["prompt"], row["text_form"]
        assert "public SD 2.1 weights, perhaps not the paper's" in shown and "512-pixel output, a size the authors call weaker" in shown
        assert ("stand-in for the authors' LLaVA v1.5 captions" in shown) == (given["caption"] == common.STORED_CAPTION)
        assert ("reads 77 tokens, in small letters" in shown) == (name != "hypir_empty_prompt")
    texts = "".join(path.read_text() for path in [*(CODE / "settings").glob("*.json"), CODE / "registry_fragment.json"])
    assert "LLaVA gave no caption" not in texts and "names no LLaVA version" not in texts and "LLaVA version" not in texts
    assert sum(row["prompt"] == "." for rows in LINES["hypir_base_prompt"].values() for row in rows) == 85


def test_card_check_refuses_a_replaced_image():
    whole, same, damaged = (finished_run("card_" + name, "hypir_base_prompt") for name in ("whole", "same", "damaged"))
    check = lambda other: subprocess.run([sys.executable, str(CODE / "check_reproduction.py"), "card", str(whole), str(other)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    good = check(same)
    assert good.returncode == 0 and "CHECK_REPRODUCTION images=3" in good.stdout, good.stdout
    Image.fromarray(np.full((8, 8, 3), 77, np.uint8)).save(sorted(damaged.glob("*.png"))[-1])
    bad = check(damaged)
    assert bad.returncode != 0 and "REFUSED" in bad.stdout and "PSNR" not in bad.stdout, bad.stdout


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
    print("HYPIR_TESTS failed=%d" % failed)
    raise SystemExit(failed > 0)
