"""CPU tests of scripts/phase2/outside_systems, without pytest. No card is used or named.

    CUDA_VISIBLE_DEVICES= python tests/phase2/outside_systems/run_tests.py [name filter]

Everything is written below SCRATCH/tests/<time>_<pid>/ on /mnt/sde and stays there. Saved Phase-1 results are only read.
test_every_step_* run every step for the parity rows with the real image check, harness preflight, official scorers,
per-word matching, tables and parity comparison. Stand-ins replace only what needs a card: the spotters (their saved
answers for the same images), the image-quality networks (saved numbers), and in the runs over all images the
recognizers (saved readings). In the smoke of 8 images PARSeq and TrOCR really read, on the CPU.
"""
import sys

sys.dont_write_bytecode = True
import contextlib
import csv
import io
import json
import os
import re
import subprocess
import time
import traceback
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
TREE = Path(__file__).resolve().parents[3]
CODE = TREE / "scripts/phase2/outside_systems"
SCRATCH = Path("/storage/pixeltair_phase2_tmp/outside_systems")
WORK = SCRATCH / "tests" / ("%s_%d" % (time.strftime("%Y%m%d_%H%M%S"), os.getpid()))
os.environ.update(OUTSIDE_RESULTS=str(WORK / "results"), OUTSIDE_SCRATCH=str(WORK / "scratch"))
LAUNCH = Path("/work/pixeltair_runs/phase2/launch")
TABLES = Path("/storage/pixeltair_presentation/tables")
SPOTTER_PYTHON = {"testr": "/envs/conda/TESTR_tair/bin/python",
                  "abcnetv2": "/envs/conda/abcnet_tair/bin/python"}
CARD = "GPU-00000000-0000-0000-0000-000000000000"

# every file that this process opens for writing, or makes, moves or removes
written = []
PLACES = {"os.mkdir": 0, "os.symlink": 1, "os.remove": 0, "os.rmdir": 0, "os.rename": 1, "os.link": 1, "os.truncate": 0}


def watch(event, arguments):
    if event == "open":
        path, _, flags = arguments
        if isinstance(path, (str, bytes)) and flags and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            written.append(os.path.abspath(os.fsdecode(path)))
    elif event in PLACES and isinstance(arguments[PLACES[event]], (str, bytes, os.PathLike)):
        if event == "os.mkdir" and os.path.isdir(arguments[0]):
            return
        if arguments[-1] == -1 or os.path.isabs(os.fsdecode(arguments[PLACES[event]])):
            written.append(os.path.abspath(os.fsdecode(arguments[PLACES[event]])))


sys.addaudithook(watch)
sys.path.insert(0, str(CODE))
import outside_setup as setup  # noqa: E402
from outside_setup import common, study  # noqa: E402

import numpy as np  # noqa: E402
import outside_images  # noqa: E402
import outside_rows  # noqa: E402
import outside_run  # noqa: E402
from PIL import Image  # noqa: E402

LOW = "parity_low_quality_input"
RELEASED = "parity_released_scalesr_no_text"


@contextlib.contextmanager
def replaced(owner, name, value):
    before = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, before)


def refused(call, message):
    try:
        call()
    except SystemExit as error:
        assert re.search(message, str(error)), "refused for another reason: %s" % error
        return
    raise AssertionError("accepted, expected: %s" % message)


def listing(folder):
    return sorted((p.name, p.lstat().st_size, p.lstat().st_mtime_ns) for p in Path(folder).iterdir())


# ---------------------------------------------------------------- the registry


def test_registry():
    rows = setup.REGISTRY
    for name, entry in rows.items():
        shown = " ".join((name, entry["title"], entry["text_form"]))
        assert not re.search(r"hl3|LABMATE|STAGE\d|swin(Real|Code)|kernel|ctrlV|unetV|\bC\d\b", shown), shown
    assert [name for name, entry in rows.items() if entry["other_files_allowed"]] == ["real_text_input_provider_version"]
    assert rows["terediff_no_prompt"]["images"].keys() == {"satext_lv2"}
    assert "_FINAL_" not in "".join(rows["terediff_earlier_checkpoint_no_prompt"]["images"].values())
    for name in ("terediff_ground_truth_caption", "terediff_own_reading_caption", "terediff_no_prompt"):
        assert all("_FINAL_STAGE3_swinReal_kernelReal_" in folder for folder in rows[name]["images"].values())
    for entry in rows.values():  # the folder of a test set is of that test set
        for test_set, folder in entry["images"].items():
            named = set(re.findall(r"text(?:_test)?_(lv\d)", folder.lower()))
            assert named == (set() if test_set == "realtext" else {test_set[-3:]}), folder
            assert test_set != "realtext" or re.search("realtext|real_benchmark|low_quality", folder), folder


def test_registry_refusals():
    good = setup.REGISTRY["stablesr"]

    def one(name="another", **changes):
        return lambda: setup.check_registry({name: {**good, **changes}})

    one()()
    refused(one("Bad-Name"), "not a row name")
    refused(one("summaries"), "not a row name")
    refused(one("osediff_released"), "row of Phase 1")
    refused(one(text_given="GT"), "text_given")
    refused(one(title=" "), "title is empty")
    refused(one(images={}), "test sets")
    refused(one(images={"satext_lv4": "/x"}), "test sets")
    refused(one(images={"realtext": "relative/folder"}), "absolute")
    refused(one(images={"realtext": "/x", "satext_lv1": "/x"}), "one folder for two")
    refused(one(format="WEBP"), "format")
    refused(one(more=1), "other fields")
    refused(one(other_files_allowed="yes"), "true or false")
    refused(lambda: setup.check_registry({"a": good, "b": good}), "used twice")
    refused(lambda: setup.choose("no_such_row", "realtext"), "not a row of the registry")
    refused(lambda: setup.choose("terediff_no_prompt", "realtext"), "has no images of realtext")


# ---------------------------------------------------------------- where it writes


def test_places():
    inputs = [folder for entry in setup.REGISTRY.values() for folder in entry["images"].values()]
    for path in ("/work/x", "/work/pixeltair_runs/phase1/osediff_eval/results", "/tmp/x", "/home/x",
                 "/storage/pixeltair_phase2_train", "/storage/pixeltair_phase2_eval/checkpoints",
                 "/storage/pixeltair_phase2_eval/outside_systems/../checkpoints", *inputs):
        refused(lambda: setup.writable_folder(path), "is not below|leads to")
        refused(lambda: setup.temporary.confined(path), "is not below|leads to")
        refused(lambda: study.new_folder(path), "is not below|leads to")
    WORK.mkdir(parents=True, exist_ok=True)
    link = WORK / "link_to_the_full_disk"
    if not link.is_symlink():
        link.symlink_to("/work")
    refused(lambda: setup.writable_folder(link / "x"), "leads to")
    refused(lambda: study.new_folder(link / "x"), "leads to")
    # reading a finished Phase-1 stage is allowed, writing there is not
    assert setup.readable(setup.PHASE1_RESULTS / "all_images/realtext/crop_reads/clean_image")
    for name, value in (("OUTSIDE_RESULTS", "/work/tmp/x"), ("OUTSIDE_SCRATCH", "/work/tmp/x"),
                        ("OUTSIDE_RESULTS", inputs[0])):
        done = subprocess.run([sys.executable, str(CODE / "outside_run.py"), "images", "--row", LOW, "--test-set", "realtext"],
                              env={**os.environ, name: value}, text=True, capture_output=True)
        assert done.returncode and "is not below" in done.stdout + done.stderr and not Path(value, LOW).exists()


# ---------------------------------------------------------------- the image check


def folder_of(name, change=lambda folder, first: None, source=None):
    """A complete folder of Real-Text images, made of links to the saved ones, then changed."""
    folder = WORK / "image_folders" / name
    folder.mkdir(parents=True)
    for path in sorted(Path(source or setup.REGISTRY[LOW]["images"]["realtext"]).glob("*.png")):
        (folder / path.name).symlink_to(path)
    first = folder / (study.Scope("realtext", 8).ids[0] + ".png")
    change(folder, first)
    return folder


def check(folder, limit=8, **changes):
    entry = {**setup.REGISTRY[LOW], "images": {"realtext": str(folder)}, **changes}
    before = listing(folder)
    report = outside_images.check(entry, study.Scope("realtext", limit))
    assert listing(folder) == before
    return report


def swap(path, image, **options):
    path.unlink()
    image.save(path, **options)


def test_image_check():
    report = check(folder_of("good"))
    assert not report["problems"] and (report["found_images"], report["expected_images"], report["checked_images"]) == (847, 847, 8)
    picture = Image.fromarray(np.zeros((512, 512, 3), np.uint8))

    def rename(folder, first):
        first.rename(folder / "another_name.png")

    def unreadable(folder, first):
        data = first.read_bytes()
        first.unlink()
        first.write_bytes(data[:len(data) // 2])

    cases = {
        "one_missing": (lambda folder, first: first.unlink(), "1 images are missing"),
        "one_wrong_name": (rename, "1 images are missing.*neither images"),
        "one_extra_image": (lambda folder, first: picture.save(folder / "Canon_999.png"), "1 entries are neither"),
        "one_extra_text_file": (lambda folder, first: (folder / "prompt.csv").write_text("x"), "1 entries are neither.*prompt.csv"),
        "one_subfolder": (lambda folder, first: (folder / "sub").mkdir(), "1 entries are neither"),
        "one_wrong_size": (lambda folder, first: swap(first, picture.resize((1024, 1024))), "is 1024x1024.*not resized"),
        "one_unreadable": (unreadable, "not readable"),
        "one_empty": (lambda folder, first: (first.unlink(), first.write_bytes(b"")), "not readable"),
        "one_grey": (lambda folder, first: swap(first, picture.convert("L")), "not 8-bit RGB"),
        "one_with_alpha": (lambda folder, first: swap(first, picture.convert("RGBA")), "not 8-bit RGB"),
        "one_jpeg_called_png": (lambda folder, first: swap(first, picture, format="JPEG"), "is a JPEG"),
    }
    for name, (change, message) in cases.items():
        report = check(folder_of(name, change))
        assert re.search(message, " ".join(report["problems"])), (name, report["problems"])
    assert check(folder_of("known_side_file", cases["one_extra_text_file"][0]), side_files=["prompt.csv"])["problems"] == []
    assert "does not exist" in check_missing()
    # a refused row: the report is written, nothing else, and there is no stage to score
    entry = {**setup.REGISTRY[LOW], "images": {"realtext": str(WORK / "image_folders/one_missing")}}
    study.OUTPUT = setup.RESULTS / "refused_row"
    scope = study.Scope("realtext", 8)
    refused(lambda: outside_images.prepare(LOW, entry, scope), "REFUSED.*\n- 1 images are missing")
    assert [p.name for p in scope.folder.iterdir()] == ["image_check.json"]


def check_missing():
    entry = {**setup.REGISTRY[LOW], "images": {"realtext": str(WORK / "nothing_here")}}
    return " ".join(outside_images.check(entry, study.Scope("realtext", 8))["problems"])


def test_jpeg_keeps_its_pixels():
    entry, scope = setup.choose("real_esrgan", "realtext", 8)
    source = Path(entry["images"]["realtext"])
    before = listing(source)
    outside_images.prepare("real_esrgan", entry, scope)
    assert listing(source) == before
    for one, (path, sha256) in study.images(scope, "real_esrgan").items():
        with Image.open(path) as stored, Image.open(source / (one + ".jpg")) as given:
            assert stored.format == "PNG" and np.array_equal(np.array(stored), np.array(given))
        assert not path.is_symlink() and common.sha256(path) == sha256


# ---------------------------------------------------------------- the launcher, with stand-in programs


def launcher(arguments, answer="GPU-1111, 2", processes="", **environment):
    """The launcher with a stand-in nvidia-smi that gives this answer, and a frozen tree whose steps only print."""
    place = WORK / ("launcher_%d" % len(list(WORK.glob("launcher_*"))))
    (place / "bin").mkdir(parents=True)
    smi = place / "bin/nvidia-smi"
    smi.write_text("#!/bin/bash\necho \"$*\" >> %s/asked\ncase \"$*\" in *compute-apps*) echo -n '%s' ;; *) echo '%s' ;; esac\n" % (
        place, processes, answer))
    smi.chmod(0o755)
    tree = place / "tree"
    (tree / "scripts/phase2/outside_systems").mkdir(parents=True)
    (tree / "scripts/phase2/outside_systems/outside_run.py").write_text(
        "import os, sys, time\nprint('STEP', sys.argv[1:], os.environ['CUDA_VISIBLE_DEVICES'], os.environ['OUTSIDE_RESULTS'])\n"
        "time.sleep(float(os.environ.get('STAND_IN_SECONDS', 0)))\n"
        "sys.exit(5 if sys.argv[1] == os.environ.get('STAND_IN_FAILS') else 0)\n")
    subprocess.run("find . -type f ! -name 'FROZEN_*' -print0 | xargs -0 sha256sum > FROZEN_FILES.sha256", shell=True, cwd=tree, check=True)
    given = {**os.environ, "PATH": "%s:%s" % (place / "bin", os.environ["PATH"]), "TREE": str(tree),
             "OUT_ROOT": str(WORK / "launcher_results"), "SCRATCH_ROOT": str(WORK / "launcher_scratch"), **environment}
    done = subprocess.run([str(LAUNCH / "score_outside_system.sh"), *arguments], env=given, text=True, capture_output=True)
    done.asked = (place / "asked").read_text() if (place / "asked").exists() else ""
    done.tree = tree
    return done


def test_launcher():
    row = ["99", "stablesr", "realtext"]  # there is no card 99; only the stand-in is asked
    done = launcher(row)
    assert done.returncode == 0, done.stdout + done.stderr
    steps = [eval(line[5:line.index("]") + 1]) for line in done.stdout.splitlines() if line.startswith("STEP")]
    assert [step[0] for step in steps] == ["images", "score", "words", "words", "crops", "quality", "finish"]
    assert steps[1] == ["score", "--row", "stablesr", "--test-set", "realtext", "--card", "99"] and "GPU-1111" in done.stdout
    assert done.stdout.splitlines()[-1] == "SCORE_OUTSIDE_SYSTEM_EXIT 0"
    done = launcher([*row, "--limit", "8"])
    assert done.returncode == 0 and done.stdout.count("'--limit', '8'") == 7
    done = launcher(row, STAND_IN_FAILS="words")
    assert done.returncode == 5 and done.stdout.count("STEP") == 3 and done.stdout.splitlines()[-1] == "SCORE_OUTSIDE_SYSTEM_EXIT 5"

    def no(message, *arguments, **options):
        done = launcher(*arguments, **options)
        assert done.returncode == 2 and re.search(message, done.stdout) and "STEP" not in done.stdout, done.stdout + done.stderr
        return done

    no("in use .500 MiB", row, "GPU-1111, 500")
    no("in use by process 4242", row, "GPU-1111, 2", "4242")
    no("unexpected answer", row, "No devices were found")
    for arguments in (row[:2], [*row, "--limit"], [*row, "--limit", "0"], [*row, "--limit=8", "x"], ["x", *row[1:]], ["4,5", *row[1:]],
                      ["99", "../x", "realtext"], ["99", "stablesr", "realbench"], [*row, "8"]):
        assert not no("REFUSED", arguments).asked, arguments
    no("on /mnt/nvme1n1", row, OUT_ROOT="/work/tmp/x")
    no("on /mnt/nvme1n1", row, SCRATCH_ROOT="/work/tmp/x")
    no("leads to", row, OUT_ROOT=str(WORK / "link_to_the_full_disk" / "x"))
    no("give a frozen tree", row, TREE="")
    no("not a frozen tree", row, TREE=str(TREE))
    no("needs 999999", row, MIN_FREE_GB="999999")
    changed = done.tree
    (changed / "scripts/phase2/outside_systems/outside_run.py").write_text("print('STEP')")
    no("frozen tree was changed", row, TREE=str(changed))


def test_launcher_one_job_at_a_time():
    lock = WORK / "launcher_scratch/one_job_at_a_time.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    holder = subprocess.Popen(["flock", str(lock), "sleep", "20"])
    try:
        time.sleep(1)
        done = launcher(["99", "stablesr", "realtext"])
        assert done.returncode == 2 and "another scoring of this kind" in done.stdout, done.stdout
    finally:
        subprocess.run(["pkill", "-P", str(holder.pid)])
        holder.wait()


def test_launcher_ends_its_steps():
    """TERM to the launcher, as the guard gives it, leaves no step behind."""
    import threading

    found = []
    thread = threading.Thread(target=lambda: found.append(launcher(["99", "stablesr", "satext_lv1"], STAND_IN_SECONDS="60")))
    thread.start()
    time.sleep(4)
    mine = subprocess.run(["pgrep", "-P", str(os.getpid()), "-f", "score_outside_system.sh"], text=True, capture_output=True).stdout.split()
    assert len(mine) == 1, mine
    steps = subprocess.run(["pgrep", "-P", mine[0]], text=True, capture_output=True).stdout.split()
    assert steps
    os.kill(int(mine[0]), 15)
    thread.join(20)
    assert found and found[0].returncode == 143 and "SCORE_OUTSIDE_SYSTEM_EXIT 143" in found[0].stdout
    assert not any(Path("/proc", pid).exists() for pid in steps)


# ---------------------------------------------------------------- the definitions of the tables


def saved_table(name):
    with open(TABLES / (name + ".csv"), newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_tables_are_those_of_the_presentation():
    """Phase-1 rows through the functions of this folder give the numbers of the presentation tables."""
    checked = 0
    for test_set, title in (("realtext", "Real-Text"), ("satext_lv2", "SA-Text level 2")):
        rows = outside_rows.phase1_rows(test_set)
        saved = {(line["configuration"], line["text given at test"]): line for line in saved_table(
            "2_word_size_exact_recall_" + test_set.replace("satext_lv", "satext_level_"))}
        for name in ("released", "baseline", "ocr_loss"):
            text = outside_rows.label("osediff_" + name)[1]
            assert "automatic tags from the low-quality input" in text and "no text given" not in text
        assert outside_rows.label("scalesr_released")[1] == "no text given"
        for line in outside_rows.by_size(rows, "testr exact"):
            expected = saved.get((line["system"], line["text given at test"]))
            if expected is None:
                assert line["system"].startswith("OSEDiff")
                continue
            for size, name in zip(outside_rows.readout.STRATA, ("below 16 px", "16-24 px", "24-32 px", "32-48 px", "48+ px")):
                assert int(expected[name + ": read exactly"]) == line[size + ": correct"], (line, expected)
                assert int(expected[name + ": words"]) == line[size + ": words"]
                assert abs(float(expected[name + ": exact recall %"]) - line[size + ": %"]) < 0.006
                checked += 1
        saved = {(line["configuration"], line["text given at test"]): line for line in saved_table(
            "2_word_size_fixed_crops_trocr_" + test_set.replace("satext_lv", "satext_level_"))}
        for line in outside_rows.by_size(rows, "independent"):
            expected = saved.get((line["system"], line["text given at test"]))
            if expected is None:
                assert line["system"].startswith("OSEDiff")
                continue
            for size, name in zip(outside_rows.readout.STRATA, ("below 16 px", "16-24 px", "24-32 px", "32-48 px", "48+ px")):
                key = next(k for k in expected if k.startswith(name + " (") and k.endswith("correct"))
                assert int(expected[key]) == line[size + ": correct"] and "(%d words)" % line[size + ": words"] in key
                checked += 1
            assert int(expected["all: correct"]) == line["all: correct"]
        headline = {(line["system"], line["text given at test"]): line for line in outside_rows.headline(rows)}
        for line in saved_table("1_generator_matrix_headline"):
            mine = headline.get((line["configuration"], line["text given at test"]))
            if line["test set"] == title and mine:
                assert (mine["TESTR words read exactly"], mine["TESTR detections"]) == (
                    int(line["words read exactly"]), int(line["detections"]))
                assert abs(mine["TESTR end-to-end F1 %"] - float(line["end-to-end F1 %"])) < 0.006
                checked += 1
        for line in saved_table("3_ocr_loss_without_text_osediff"):
            system = "OSEDiff trained" + ("" if "no OCR" in line["training"] else " + OCR loss")
            if line["test set"] == title:
                mine = headline[system, outside_rows.TAGS]
                assert (mine["TESTR words read exactly"], mine["TESTR detections"]) == (
                    int(line["words read exactly"]), int(line["detections"]))
                assert abs(mine["fixed crops, TrOCR %"] - float(line["TrOCR fixed crops %"])) < 0.006
                assert abs(mine["fixed crops, PARSeq %"] - float(line["PARSeq fixed crops %"])) < 0.006
                checked += 1
        if test_set == "realtext":
            found = {(line["system"], line["text given at test"]): line for line in outside_rows.recovered(rows)}
            for line in saved_table("2_words_recovered_from_unreadable_input"):
                text = outside_rows.TAGS if line["configuration"].startswith("OSEDiff") else line["text given at test"]
                mine = found.get((line["configuration"], text))
                if mine is None:
                    assert line["configuration"].startswith("bind"), line
                    continue
                assert (mine["words"], mine["read by TrOCR"], mine["read by PARSeq"]) == tuple(
                    int(line[key]) for key in ("words", "read by TrOCR", "read by PARSeq")), (mine, line)
                sizes = [int(mine["TrOCR, " + size].split(" of ")[0]) for size in outside_rows.readout.STRATA]
                assert sizes == [int(line["TrOCR " + size]) for size in ("below 16 px", "16-24 px", "24-32 px", "32-48 px", "48+ px")]
                checked += 1
    assert checked > 90, checked


# ---------------------------------------------------------------- every step, with stand-ins for the networks


def run_step(*arguments):
    with replaced(sys, "argv", ["outside_run.py", *map(str, arguments)]), contextlib.redirect_stdout(io.StringIO()) as shown:
        outside_run.main()
    return shown.getvalue()


def every_step(row, test_set, limit=None):
    """All steps of the launcher, in its order. Returns the scope."""
    import crop_reads
    import image_quality
    import outside_parity
    import score as phase1_score
    import torch
    from scripts.phase1.ves_audit import harness

    before = outside_parity.PAIRS[row]
    old = setup.phase1_scope(test_set, limit)
    saved_evaluation = study.evaluation_folders(old, before)[0]
    scope_arguments = ["--row", row, "--test-set", test_set, *(["--limit", limit] if limit else [])]
    source = setup.REGISTRY[row]["images"][test_set]
    listed = listing(source)
    start_stage = phase1_score.start_stage

    def stand_in_spotter(command, **given):
        if command[0] == "nvidia-smi":
            return types.SimpleNamespace(stdout="2\n")
        if Path(command[1]).name != "spot.py":
            return start_stage(command, **given)
        option = {command[n]: command[n + 1] for n in range(2, len(command) - 1) if command[n].startswith("--")}
        hashes = common.read_json(option["--experiment"])["cells"]["C0"]
        for one, sha256 in hashes.items():
            answer = common.read_json(saved_evaluation / "spotting" / option["--spotter"] / "C0" / (one + ".json"))
            assert answer["image_sha256"] == sha256  # the same image was given to the spotter then
            common.write_artifact(Path(option["--output"]) / (one + ".json"), option["--run-id"], "spot", "C0", option["--spotter"],
                                  id=one, image_sha256=sha256, predictions=answer["predictions"])

    def stand_in_quality(command, check, env):
        assert command[0] == image_quality.PYTHON and command[1] == str(CODE / "outside_child.py") and "HF_TOKEN" not in env
        option = {command[n]: command[n + 1] for n in range(3, len(command) - 1) if command[n].startswith("--")}
        kept = study.RUNS / "iqa_unit/released_weights" / test_set / "no_text.csv"
        record, output = common.read_json(kept.with_suffix(".json")), Path(option["--output"])
        ids = [json.loads(line)["id"] for line in Path(option["--manifest"]).read_text().splitlines() if line.strip()]
        lines = kept.read_text().splitlines()
        output.write_text("\n".join([lines[0]] + [line for line in lines[1:] if line.split(",")[0] in set(ids)]) + "\n")
        common.write_json(output.with_suffix(".json"), {**record, "manifest_sha256": common.sha256(option["--manifest"]),
                                                       "number_of_images": len(ids), "images": option["--images"]})

    def saved_readings(rows, found, parseq, independent, device):
        lines = (old.folder / "crop_reads" / before / "reads.jsonl").read_text().splitlines()
        return [json.loads(line) for line in lines]

    locks = WORK / "locks"
    locks.mkdir(exist_ok=True)
    really_read = limit is not None
    load_independent, load_recognizer, read_row = crop_reads.load_independent, crop_reads.load_recognizer, crop_reads.read_row
    with \
            replaced(study, "claim_card", lambda index=None: CARD), replaced(study, "require_free_card", lambda card: None), \
            replaced(harness.run_eval, "LOCKS", locks), replaced(phase1_score, "start_stage", stand_in_spotter), \
            replaced(outside_run, "subprocess", types.SimpleNamespace(run=stand_in_quality)), \
            replaced(torch.cuda, "device_count", lambda: 1), \
            replaced(crop_reads, "load_recognizer", (lambda path, device: load_recognizer(path, "cpu")) if really_read else lambda *a: None), \
            replaced(crop_reads, "load_independent", (lambda device: load_independent("cpu")) if really_read else lambda *a: None), \
            replaced(crop_reads, "read_row", (lambda rows, found, a, b, device: read_row(rows, found, a, b, "cpu"))
                     if really_read else saved_readings):
        run_step("images", *scope_arguments)
        run_step("score", *scope_arguments, "--card", "99")
        for spotter, python in SPOTTER_PYTHON.items():
            done = subprocess.run([python, str(CODE / "outside_run.py"), "words", *map(str, scope_arguments), "--spotter", spotter],
                                  text=True, capture_output=True)
            assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
        run_step("crops", *scope_arguments)
        run_step("quality", *scope_arguments, "--card", "99")
        run_step("finish", *scope_arguments)
        assert run_step("score", *scope_arguments, "--card", "99").startswith("finished before")
    assert listing(source) == listed  # the input folder is as it was
    return setup.choose(row, test_set, limit)[1]


def parity(row, test_set, limit=None):
    arguments = ["--row", row, "--test-set", test_set, *(["--limit", str(limit)] if limit else [])]
    done = subprocess.run([sys.executable, str(CODE / "outside_parity.py"), *arguments], text=True, capture_output=True)
    return done.returncode, done.stdout + done.stderr


def check_complete(row, test_set, scope, status):
    record = common.read_json(scope.folder / "complete.json")
    assert record["status"] == status and record["registry_entry"] == setup.REGISTRY[row]
    assert record["source"]["image_folder"] == setup.REGISTRY[row]["images"][test_set]
    assert {"names_sha256", "files_sha256"} <= set(record["source"]) and record["code"]["phase1"] == setup.PHASE1_CODE
    assert record["code"]["tree"] == str(TREE) and len(record["stages"]) == 6 and record["tables"]
    return record


def test_every_step_smoke():
    for row, test_set in ((LOW, "realtext"), (LOW, "satext_lv2"), (RELEASED, "realtext")):
        scope = every_step(row, test_set, 8)
        check_complete(row, test_set, scope, "smoke, not a result")
        code, shown = parity(row, test_set, 8)
        assert code == 0 and "PARITY PASSED" in shown, shown
    # the summary of a smoke: the two finished sets, our rows beside them, and what is missing said by name
    done = subprocess.run([sys.executable, str(CODE / "outside_summary.py"), "--limit", "8", "--test-sets", "realtext", "satext_lv2",
                           "--rows", LOW, RELEASED, "terediff_no_prompt"], text=True, capture_output=True)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    folder = max((setup.RESULTS / "summaries").iterdir())
    shown = (folder / "summary.md").read_text()
    assert "NOT A RESULT" in shown and "- SA-Text level 2, TeReDiff, no prompt: not scored yet" in shown
    assert "- Real-Text, TeReDiff, no prompt: no images" in shown and "| OSEDiff trained + OCR loss | %s |" % outside_rows.TAGS in shown
    with open(folder / "realtext_spotting_and_fixed_crops.csv", newline="") as handle:
        lines = {line["system"]: line for line in csv.DictReader(handle)}
    mine, saved = lines[study.ROWS[RELEASED]], lines["released ScaleSR (zero-shot)"]
    different = {key for key in mine if mine[key] != saved[key]}
    assert different == {"system", "text given at test"}, different
    # one changed reading, with records that fit it: the comparison has to see it
    folder = scope.folder / "crop_reads" / RELEASED
    lines = (folder / "reads.jsonl").read_text().splitlines()
    word = json.loads(lines[0])
    word["parseq"] += "x"
    (folder / "reads.jsonl").write_text("\n".join([json.dumps(word, ensure_ascii=False), *lines[1:]]) + "\n")
    code, shown = parity(RELEASED, "realtext", 8)
    assert code == 1 and "changed after its stage had finished" in shown, shown
    record = common.read_json(folder / "complete.json")
    record["files"]["reads.jsonl"] = common.sha256(folder / "reads.jsonl")
    (folder / "complete.json").write_text(json.dumps(record))
    whole = common.read_json(scope.folder / "complete.json")
    whole["stages"]["crop_reads/" + RELEASED] = common.sha256(folder / "complete.json")
    (scope.folder / "complete.json").write_text(json.dumps(whole))
    code, shown = parity(RELEASED, "realtext", 8)
    assert code == 3 and "fixed crops: readings of both recognizers: 1 differ" in shown, shown


def test_every_step_all_images():
    for row, test_set, expected in ((LOW, "realtext", (438, 783)), (LOW, "satext_lv2", (282, 660)), (RELEASED, "realtext", (826, 1815))):
        scope = every_step(row, test_set)
        results = check_complete(row, test_set, scope, "result")["results"]
        assert (results["TESTR words read exactly"], results["TESTR detections"]) == expected
        code, shown = parity(row, test_set)
        assert code == 0 and "PARITY PASSED" in shown, shown
    print(shown)


def test_programs_that_need_a_card_start():
    """The real spotter and image-quality programs, through outside_child.py and in their own environments, come as far as
    they can without a card: imports, configuration, checks of the images."""
    import image_quality
    from scripts.phase1.ves_audit import harness

    scope = every_step(LOW, "satext_lv2", 8) if not (setup.RESULTS / LOW / "smoke_first_8_images/satext_lv2/complete.json").exists() \
        else setup.choose(LOW, "satext_lv2", 8)[1]
    evaluation = study.evaluation_folders(scope, LOW)[0]
    run_id = (evaluation / "RUN_ID").read_text().strip()
    for spotter, python in SPOTTER_PYTHON.items():
        done = subprocess.run([python, str(CODE / "outside_child.py"), str(study.ROOT / "scripts/eval/spot.py"), "--spotter", spotter,
                               "--run-id", run_id, "--experiment", str(evaluation / "experiment.json"), "--cell", "C0",
                               "--output", str(WORK / "spot" / spotter)], env=harness.run_eval.child_environment(""),
                              text=True, capture_output=True, cwd=WORK)
        assert done.returncode == 1 and "no GPU visible" in done.stderr, done.stderr[-2000:]
    done = subprocess.run([image_quality.PYTHON, str(CODE / "outside_child.py"), str(image_quality.SCRIPT),
                           "--manifest", str(scope.manifest(evaluation.parent)), "--images", str(evaluation.parents[2] / "restorations" / LOW / "C0"),
                           "--output", str(WORK / "quality.csv"), "--device", "cuda:0"], env=image_quality.environment(),
                          text=True, capture_output=True, cwd=WORK)
    assert done.returncode == 1 and "No CUDA GPUs are available" in done.stderr, done.stderr[-2000:]
    # and the starter itself refuses a temporary folder elsewhere
    done = subprocess.run([sys.executable, str(CODE / "outside_child.py"), "/bin/true"], text=True, capture_output=True,
                          env={**os.environ, "TMPDIR": "/work/tmp"})
    assert done.returncode == 1 and "is not below" in done.stderr


def test_folder_with_other_files():
    """Only the row that says so may lie in a larger folder; what else lies there is counted, and never scored."""
    row = "real_text_input_provider_version"
    entry, scope = setup.choose(row, "realtext", 8)
    outside_images.prepare(row, entry, scope)
    report = common.read_json(scope.folder / "image_check.json")
    assert (report["found_images"], report["other_files"]["count"], report["problems"]) == (847, 95, [])
    assert sorted(p.stem for p in (scope.folder / "restorations" / row / "C0").iterdir()) == sorted(scope.ids)
    source = common.read_json(scope.folder / "restorations" / row / "complete.json")["source"]
    assert source["other_files"] == report["other_files"]
    strict = outside_images.check({**entry, "other_files_allowed": False}, scope)
    assert "95 entries are neither" in " ".join(strict["problems"])
    # a subfolder and a missing image stay refused with the flag
    folder = folder_of("flag_and_subfolder", lambda folder, first: (folder / "sub").mkdir())
    assert "neither" in " ".join(check(folder, other_files_allowed=True)["problems"])
    folder = folder_of("flag_and_missing", lambda folder, first: first.unlink())
    assert "missing" in " ".join(check(folder, other_files_allowed=True)["problems"])


def test_regenerated_source_is_refused():
    """The input folder gets new content under the same names: refused on reuse, before complete.json, and in the summary,
    for a JPEG row, whose images are copies, and for a PNG row."""
    for form, row, ending in (("JPEG", "real_esrgan", ".jpg"), ("PNG", LOW, ".png")):
        original = Path(setup.REGISTRY[row]["images"]["realtext"])
        folder = WORK / "image_folders" / ("regenerated_" + form)
        folder.mkdir(parents=True)
        for path in original.glob("*" + ending):
            (folder / path.name).symlink_to(path)
        entry = {**setup.REGISTRY[row], "images": {"realtext": str(folder)}}
        study.OUTPUT = setup.RESULTS / ("regenerated_" + form.lower())
        scope = study.Scope("realtext", 8)
        outside_images.prepare(row, entry, scope)
        outside_images.require_same_source(row, entry, scope)
        reuse = types.SimpleNamespace(row=row)
        with contextlib.redirect_stdout(io.StringIO()):
            outside_run.images(reuse, entry, scope)
        # a finished row, as far as outside_rows.complete looks
        stages = {"restorations/" + row: common.sha256(scope.folder / "restorations" / row / "complete.json")}
        common.write_json(scope.folder / "complete.json", dict(
            study.label(scope, row), source=common.read_json(scope.folder / "restorations" / row / "complete.json")["source"],
            code={"phase1": setup.PHASE1_CODE}, stages=stages))
        with replaced(setup, "REGISTRY", {**setup.REGISTRY, row: entry}):
            assert outside_rows.complete(row, scope)
            one = folder / (scope.ids[2] + ending)
            swap(one, Image.new("RGB", (512, 512), (9, 9, 9)), format=form)
            message = "not those that were taken for scoring .*files_sha256"
            refused(lambda: outside_images.require_same_source(row, entry, scope), message)
            refused(lambda: outside_run.images(reuse, entry, scope), message)
            refused(lambda: outside_rows.complete(row, scope), message)
            (scope.folder / "complete.json").unlink()
            nothing = lambda *a, **k: {}
            with replaced(outside_rows, "phase1_rows", nothing), replaced(outside_rows, "outside_row", nothing), \
                    replaced(outside_rows, "quality", nothing), replaced(outside_rows, "all_tables", lambda rows: []):
                refused(lambda: outside_rows.finish(row, entry, scope), message)
            assert not (scope.folder / "complete.json").exists()
            one.unlink()
            one.symlink_to(original / one.name)
            outside_images.require_same_source(row, entry, scope)  # the former content again
            (folder / "new_file.txt").write_text("x")
            refused(lambda: outside_images.require_same_source(row, entry, scope), "1 entries are neither")


def test_interrupted_step_is_moved():
    entry, scope = setup.choose(LOW, "satext_lv1", 8)
    folder = scope.folder / "restorations" / LOW
    (folder / "C0").mkdir(parents=True)
    (folder / "C0/half").write_text("x")
    shown = run_step("images", "--row", LOW, "--test-set", "satext_lv1", "--limit", 8)
    assert "an interrupted step was moved to" in shown and (folder / "complete.json").is_file()
    kept = list((setup.SCRATCH / "interrupted").glob("*satext_lv1_restorations*/C0/half"))
    assert len(kept) == 1


def test_changed_input_is_refused():
    """An image that changes after the check stops every later step."""
    folder = folder_of("changes_later")
    entry = {**setup.REGISTRY[LOW], "images": {"realtext": str(folder)}}
    study.OUTPUT = setup.RESULTS / "changed_input"
    scope = study.Scope("realtext", 8)
    copy = folder / (scope.ids[3] + ".png")
    data = copy.read_bytes()
    copy.unlink()
    copy.write_bytes(data)
    outside_images.prepare(LOW, entry, scope)
    assert len(study.images(scope, LOW)) == 8
    swap(copy, Image.new("RGB", (512, 512)))
    refused(lambda: study.images(scope, LOW), "changed after its stage")


def test_other_phase1_code_is_refused():
    with replaced(setup, "PHASE1_CODE", {**setup.PHASE1_CODE, "reused": "0"}):
        refused(setup.code, "not the one that made the saved scores")


def test_nothing_was_written_elsewhere():  # keep it the last test
    """Runs last. Every write of this process went below the scratch folder of the tests."""
    allowed = (str(WORK) + os.sep, "/dev/", "/proc/")
    elsewhere = sorted({path for path in written if not (path + os.sep).startswith(allowed)
                        and path not in (str(p) for p in WORK.parents)})
    assert not elsewhere, elsewhere[:10]


def main():
    wanted = sys.argv[1] if len(sys.argv) > 1 else ""
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "NOT_RESULTS.txt").write_text("Made by tests/phase2/outside_systems/run_tests.py with stand-ins for the networks.\n")
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith("test_") and wanted in name:
            begin = time.time()
            try:
                test()
                print("ok      %s (%.0f s)" % (name, time.time() - begin), flush=True)
            except BaseException:
                failed += 1
                traceback.print_exc()
                print("FAILED  %s" % name, flush=True)
    print("%s; folder: %s" % ("%d FAILED" % failed if failed else "all passed", WORK))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
