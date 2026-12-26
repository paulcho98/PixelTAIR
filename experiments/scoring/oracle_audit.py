"""Per image: did every cell that should differ from another actually differ, on the real oracle outputs?"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

root = Path(sys.argv[1])
CELLS = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C4u"]
PAIRS = [("C1", "C0"), ("C2", "C0"), ("C3", "C0"), ("C4", "C0"), ("C5", "C0"), ("C6", "C0"), ("C7", "C0"),
         ("C4u", "C0"), ("C3", "C2"), ("C4", "C3"), ("C5", "C4"), ("C6", "C2"), ("C7", "C4"), ("C4u", "C4")]
ids = sorted(p.stem for p in (root / "C0").glob("*.png"))

def one(i):
    arrays = {c: np.asarray(Image.open(root / c / f"{i}.png").convert("RGB")) for c in CELLS}
    meta = {c: json.loads((root / c / f"{i}.json").read_text()) for c in CELLS}
    same = {pair: bool(np.array_equal(arrays[pair[0]], arrays[pair[1]])) for pair in PAIRS}
    used = {c: len(meta[c]["instances"]) for c in CELLS}
    tokens = {c: meta[c].get("tokens", 0) for c in CELLS}
    return i, same, used, tokens, meta["C5"]["shuffled"], meta["C5"]["changed"]

with ThreadPoolExecutor(16) as pool:
    rows = list(pool.map(one, ids))
print(root.name, len(rows), "images")
with_text = [r for r in rows if r[2]["C4"] > 0]
without = [r for r in rows if r[2]["C4"] == 0]
print("images with at least one usable instance:", len(with_text), "| none:", len(without))
print("instances used equal across C1..C4u for every image:", all(len({r[2][c] for c in CELLS[1:]}) == 1 for r in rows))
print("C0 uses no instance and no token anywhere:", all(r[2]["C0"] == 0 and r[3]["C0"] == 0 for r in rows))
print("every text cell has tokens when it has instances:", all((r[3][c] > 0) == (r[2][c] > 0) for r in rows for c in CELLS[1:]))
print("\nidentical PNG to the reference cell (8-bit), among images WITH usable text / WITHOUT:")
for pair in PAIRS:
    a = sum(r[1][pair] for r in with_text); b = sum(r[1][pair] for r in without)
    print(f"  {pair[0]:>3} = {pair[1]:<3}: {a:4d} of {len(with_text)}   | {b} of {len(without)}")
shuffled = [r for r in rows if r[4]]
fixed = [r for r in rows if not r[4]]
print("\nC5: shuffled images", len(shuffled), "boxes changed", sum(r[5] for r in shuffled))
print("  C5 = C4 among shuffled images:", sum(r[1][("C5", "C4")] for r in shuffled), "of", len(shuffled))
print("  C5 = C4 among images that were not shuffled:", sum(r[1][("C5", "C4")] for r in fixed), "of", len(fixed))
