"""Runs an existing program unchanged, as ScaleSR-p1/scripts/phase1/osediff_eval/child.py does: child PROGRAM ARGUMENT ...

The only difference is where temporary files may lie: the parent's folder, on /mnt/sde. Python 3.8 to 3.10.
"""
import sys

sys.dont_write_bytecode = True  # before anything is imported
import os  # noqa: E402
import runpy  # noqa: E402
from pathlib import Path  # noqa: E402

if __name__ == "__main__":
    sys.path.insert(0, "/work/ScaleSR-p1/scripts/phase1/osediff_eval")
    import temporary

    del sys.path[0]
    temporary.WRITABLE = (Path("/storage/pixeltair_phase2_tmp/outside_systems"),)
    temporary.use(os.environ.get("TMPDIR", "/no temporary folder was given"))
    del sys.argv[0]
    sys.path[0] = os.path.dirname(os.path.abspath(sys.argv[0]))
    runpy.run_path(sys.argv[0], run_name="__main__")
