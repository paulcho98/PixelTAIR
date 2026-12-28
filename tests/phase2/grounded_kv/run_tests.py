"""CPU tests of the grounded word KV probe: python tests/phase2/grounded_kv/run_tests.py [-x] [filter ...]

The miniature model and all outputs of a test process go to a new folder below pixeltair_runs/tmp/phase2/tmp, which is
left there (about 100 MB; nothing is deleted).
"""

import importlib
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
tempfile.tempdir = "/work/pixeltair_runs/tmp/phase2/tmp"
# This folder's modules come before tests/pixeltair, which has a checks.py too.
sys.path[:0] = [str(p) for p in (HERE, ROOT / "scripts/phase2/grounded_kv", ROOT / "tests/pixeltair", ROOT)]
sys.modules.setdefault("wandb", None)


def main():
    first = "-x" in sys.argv
    wanted, failed, count = [a for a in sys.argv[1:] if a != "-x"] or [""], [], 0
    for path in sorted(HERE.glob("test_*.py")):
        if all(word.startswith("test_") and not word.startswith(path.stem) for word in wanted):
            continue
        module = importlib.import_module(path.stem)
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
