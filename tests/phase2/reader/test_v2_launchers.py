"""The launchers of the data side of reader version 2, with stand-ins for python, nvidia-smi, df and the guard."""

import os
import subprocess
import tempfile
from pathlib import Path

import v2_common as common

LAUNCH = Path("/work/pixeltair_runs/phase2/launch")
PRETEST, PREVIEWS, LABELS = (f"reader_v2_{n}.sh" for n in ("preview_pretest", "make_previews", "build_subset_labels"))


def executable(path, text):
    path.write_text("#!/bin/bash\n" + text + "\n")
    path.chmod(0o755)
    return path


def start(launcher, *arguments, guard="same", used="3", running="", free="150", tree="frozen", code="0", damage=False):
    work = Path(tempfile.mkdtemp(prefix="v2_launch_", dir=common.SCRATCH / "tmp"))
    programs, trees = work / "bin", work / "trees"
    programs.mkdir()
    (trees / "frozen").mkdir(parents=True)
    (trees / "frozen/file").write_text("x")
    subprocess.run("sha256sum ./file > FROZEN_FILES.sha256", shell=True, cwd=trees / "frozen", check=True)
    if damage:
        (trees / "frozen/file").write_text("y")
    executable(programs / "nvidia-smi", f'echo asked >> {work}/asked\ncase "$*" in *compute-apps*) echo "{running}" ;; *) echo "{used}" ;; esac')
    executable(programs / "df", f"echo Avail; echo {free}")
    python = executable(programs / "python", f'echo "PROGRAM $* card=$CUDA_VISIBLE_DEVICES in=$PWD $TMPDIR $XDG_CACHE_HOME $HF_HOME $TORCH_HOME $CUDA_CACHE_PATH $TRITON_CACHE_DIR"\nexit {code}')
    executable(work / "run_guarded.sh", 'shift 2; "$@"; exit $?')  # a stand-in: the real one writes into phase2/logs
    environment = {**os.environ, "PATH": f"{programs}:{os.environ['PATH']}", "READER_V2_PY": str(python), "READER_V2_TREES": str(trees),
                   "TREE": str(trees / tree) if tree else ""}  # fmt: skip
    command = [str(LAUNCH / launcher), *arguments]
    if guard:
        command = [str(work / "run_guarded.sh"), arguments[0] if guard == "same" and arguments else guard, "name", *command]
    done = subprocess.run(command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=work)
    return done.returncode, done.stdout, (work / "asked").exists()


def test_refusals():
    cases = [((card,), {}, "one of 4 to 7") for card in ("0", "1", "2", "3", "8", "45", "4,5", "x")]
    cases += [(("5",), {"guard": None}, "run_guarded.sh 5"), (("5",), {"guard": "6"}, "run_guarded.sh 5"),
              (("5",), {"used": "500"}, "in use"), (("5",), {"used": "[N/A]"}, "nvidia-smi says"), (("5",), {"running": "4711"}, "has a process"),
              (("5",), {"tree": ""}, "TREE must be"), (("5",), {"tree": "other"}, "TREE must be"), (("5",), {"damage": True}, "was changed"),
              (("5",), {"free": "4"}, "GB free")]  # fmt: skip
    for launcher, more, marker in ((PRETEST, (), "PRETEST"), (PREVIEWS, (), "PREVIEWS"), (LABELS, ("preview",), "LABELS")):
        for arguments, options, message in cases:
            code, text, asked = start(launcher, *arguments, *more, **options)
            assert code == 1 and message in text and "PROGRAM" not in text, (launcher, arguments, options, text)
            assert text.strip().endswith(f"READER_V2_{marker}_EXIT 1"), text
            assert not asked or arguments == ("5",)  # nothing is asked about a card that is not allowed
    for launcher, arguments in ((PRETEST, ()), (PRETEST, ("5", "6")), (PREVIEWS, ("5", "0")), (LABELS, ("5",)), (LABELS, ("5", "clean"))):
        code, text, _ = start(launcher, *arguments, guard="5")
        assert code == 1 and "PROGRAM" not in text, text


def test_programs_and_environment():
    code, text, _ = start(PRETEST, "5")
    lines = [line for line in text.splitlines() if line.startswith("PROGRAM")]
    assert code == 0 and text.strip().endswith("READER_V2_PRETEST_EXIT 0"), text
    assert [line.split()[1].split("/")[-1] for line in lines] == ["v2_subset.py", "v2_previews.py", "v2_readings.py", "v2_readings.py", "v2_pretest.py"]
    for line in lines:
        places = line.split(" in=")[1].split()
        assert " card=5 " in line and places[0].endswith("trees/frozen")
        assert len(places) == 7 and all(place.startswith(str(common.SCRATCH) + "/") for place in places[1:]), places
    assert "--input low_quality" in lines[2] and "--input preview" in lines[3] and "training" not in text
    code, text, _ = start(PREVIEWS, "7", "1", "2")
    assert code == 0 and "--set training --device cuda:0 --part 1 --parts 2 card=7" in text
    code, text, _ = start(LABELS, "4", "low_quality")
    assert code == 0 and "--set training --input low_quality --device cuda:0 --part 0 --parts 1 card=4" in text
    code, text, _ = start(LABELS, "4", "low_quality", "training_mixed_severity")
    assert code == 0 and "--set training_mixed_severity --input low_quality --device cuda:0 --part 0 --parts 1 card=4" in text
    code, text, _ = start(LABELS, "4", "low_quality", "development_mild", "1", "2")
    assert code == 0 and "--set development_mild --input low_quality --device cuda:0 --part 1 --parts 2 card=4" in text
    code, text, _ = start(LABELS, "4", "low_quality", "1", "2")
    assert code == 0 and "--set training --input low_quality --device cuda:0 --part 1 --parts 2 card=4" in text
    code, text, _ = start(LABELS, "4", "low_quality", "../runs")
    assert code == 1 and "not the name of a set" in text and "PROGRAM" not in text
    code, text, asked = start("reader_v2_build_mixed_severity.sh", guard=None)
    assert code == 0 and not asked and text.index("v2_mixed.py panel card= ") < text.index("v2_mixed.py training --workers 8 card= ")
    code, text, asked = start("reader_v2_build_subset.sh", guard=None)
    assert code == 0 and "v2_subset.py training --workers 8 card= " in text and not asked and text.strip().endswith("READER_V2_SUBSET_EXIT 0")


def test_a_failure_ends_the_launcher_with_its_code():
    code, text, _ = start(PRETEST, "5", code="7")
    assert code == 7 and text.count("PROGRAM") == 1 and text.strip().endswith("READER_V2_PRETEST_EXIT 7")

