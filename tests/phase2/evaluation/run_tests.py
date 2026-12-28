"""CPU tests of scripts/phase2/evaluation without pytest: python run_tests.py [name filter ...]

test_*.py runs here, in the ScaleSR environment; testr_*.py is started with the TESTR python.
"""
import importlib
import os
import subprocess
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "scripts/phase2/evaluation")]


def main(prefix, wanted):
    failed = passed = 0
    for path in sorted(HERE.glob(prefix + "_*.py")):
        module = importlib.import_module(path.stem)
        for name, test in list(vars(module).items()):
            label = "%s.%s" % (path.stem, name)
            if not name.startswith("test_") or not callable(test) or not any(part in label for part in wanted):
                continue
            try:
                test()
                passed += 1
                print("ok    " + label, flush=True)
            except BaseException:
                failed += 1
                print("FAIL  " + label, flush=True)
                traceback.print_exc()
    print("%s: %d passed, %d failed" % (prefix, passed, failed), flush=True)
    return failed


if __name__ == "__main__":
    if sys.argv[1:2] == ["--in-testr"]:
        sys.exit(bool(main("testr", sys.argv[2:] or [""])))
    bad = main("test", sys.argv[1:] or [""])
    from driver import PYTHONS

    code = subprocess.run([str(PYTHONS["testr"]), str(HERE / "run_tests.py"), "--in-testr", *sys.argv[1:]]).returncode
    sys.exit(1 if bad or code else 0)
