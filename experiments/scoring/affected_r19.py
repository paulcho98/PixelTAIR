"""Runs the mutations that the reporting change can affect: in a file it touches, or caught by a test in
test_reports, test_trainer or test_data. Arguments: tree, jobs, threads."""
import re, subprocess, sys
from pathlib import Path
tree, old = Path(sys.argv[1]), Path("/work/pixeltair_runs/frozen_r17")
sys.path[:0] = [str(tree / "tests/pixeltair")]
import mutations as m
tests = {n for f in ("test_reports", "test_trainer", "test_data") for n in re.findall(r"^def (test_\w+)", (tree / f"tests/pixeltair/{f}.py").read_text(), re.M)}
tests |= {f"{f}.{n}" for f in ("test_reports", "test_trainer", "test_data") for n in re.findall(r"^def (test_\w+)", (tree / f"tests/pixeltair/{f}.py").read_text(), re.M)}
same = lambda p: (old / p).is_file() and (old / p).read_bytes() == (tree / p).read_bytes()
chosen, skipped = [], []
for name, path, a, b, names in m.catalogue():
    (chosen if not same(path) or any(t in n for t in names for n in tests) else skipped).append((name, path))
print(len(chosen), "affected,", len(skipped), "skipped; files of the skipped ones, all identical to frozen_r17:", sorted({p for _, p in skipped}), flush=True)
wanted = {n for n, _ in chosen}
full = m.catalogue
m.catalogue = lambda: [e for e in full() if e[0] in wanted]
sys.argv = ["mutations", "--jobs", sys.argv[2], "--threads", sys.argv[3]]
m.main()
