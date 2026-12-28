"""CPU tests of Track R (reader): python tests/phase2/reader/run_tests.py [-x] [filter ...]

Runs every test_*.py of this folder. A test imports the reader modules by name (paths, loading, labels, forward, ...)
and the miniature model through miniature.py. Everything temporary goes to a new folder below
/storage/pixeltair_phase2_tmp/reader/tmp, which is left there. A filter is part of "test_file.test_name".
"""

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
    os.environ.setdefault(_name, "4")
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
sys.dont_write_bytecode = True

import importlib  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
_base = Path("/storage/pixeltair_phase2_tmp/reader/tmp")
_base.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = tempfile.mkdtemp(prefix="tests_", dir=_base)
os.environ["TMPDIR"] = tempfile.tempdir  # also for child processes
sys.path[:0] = [str(p) for p in (HERE, ROOT / "scripts/phase2/reader", ROOT)]
sys.modules.setdefault("wandb", None)


def main():
    first = "-x" in sys.argv
    wanted, failed, count = [a for a in sys.argv[1:] if a != "-x"] or [""], [], 0
    for path in sorted(HERE.glob("test_*.py")):
        if all(word.startswith("test_") and not word.startswith(path.stem) and not path.stem.startswith(word)
               for word in wanted):
            continue
        try:
            module = importlib.import_module(path.stem)
        except Exception:  # another owner's unfinished file does not hide the results of the others
            traceback.print_exc()
            count += 1
            failed.append(f"{path.stem} (import)")
            print(f"FAILED {path.stem} (import)", flush=True)
            if first:
                sys.exit(1)
            continue
        for name, test in list(vars(module).items()):
            label = f"{path.stem}.{name}"
            if not name.startswith("test_") or not callable(test) or not any(word in label for word in wanted):
                continue
            count += 1
            start = time.perf_counter()
            try:
                test()
                status = "ok"
            except Exception:
                traceback.print_exc()
                status = "FAILED"
                failed.append(label)
            print(f"{status:7}{label} ({time.perf_counter() - start:.1f} s)", flush=True)
            if failed and first:
                sys.exit(1)
    if not count:
        sys.exit(f"No test matches {wanted}")
    print(f"{count - len(failed)} of {count} tests passed")
    if failed:
        sys.exit(f"{len(failed)} failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
