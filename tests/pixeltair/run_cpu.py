"""Run the CPU tests without pytest: python tests/pixeltair/run_cpu.py [-x] [name filter ...]"""

import importlib
import os
import sys
import time
import traceback
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "8")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
sys.modules.setdefault("wandb", None)  # as scalesr/trainer.py does, before timm imports it


def main():
    first = "-x" in sys.argv  # stop at the first failure
    wanted = [argument for argument in sys.argv[1:] if argument != "-x"] or [""]
    failed = []
    for path in sorted(HERE.glob("test_*.py")):
        module = importlib.import_module(path.stem)
        for name, test in list(vars(module).items()):  # a warning adds to it
            label = f"{path.stem}.{name}"
            if not name.startswith("test_") or not callable(test) or not any(w in label for w in wanted):
                continue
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
    if failed:
        sys.exit(f"{len(failed)} failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
