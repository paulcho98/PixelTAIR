import json, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
root = Path(sys.argv[1])
ids = sorted(p.stem for p in (root / "C0").glob("*.png"))
norm = lambda s: re.sub(r"[^A-Za-z0-9]", "", s).upper()
def one(i):
    load = lambda c: np.asarray(Image.open(root / c / f"{i}.png").convert("RGB"))
    meta = lambda c: json.loads((root / c / f"{i}.json").read_text())
    m4, m5 = meta("C4"), meta("C5")
    inst = m4["instances"]
    anchors = [(int(min(p[1] for p in it["polygon"]) // 32), int(min(p[0] for p in it["polygon"]) // 32)) for it in inst]
    changed = [(a["text"], b["text"]) for a, b in zip(inst, m5["instances"]) if a["text"] != b["text"]]
    return dict(n=len(inst), c4c3=np.array_equal(load("C4"), load("C3")), c6c2=np.array_equal(load("C6"), load("C2")),
                origin=all(a == (0, 0) for a in anchors), shuffled=m5["shuffled"], changed=len(changed),
                changed_norm=sum(norm(a) != norm(b) for a, b in changed), empty=sum(norm(b) == "" for a, b in changed))
with ThreadPoolExecutor(16) as pool:
    rows = list(pool.map(one, ids))
print(root.name)
for k in (1, 2):
    sub = [r for r in rows if (r["n"] == 1) == (k == 1)]
    print(f"  images with {'one instance' if k == 1 else 'two or more'}: {len(sub)}; C4 = C3 in {sum(r['c4c3'] for r in sub)}")
same = [r for r in rows if r["c6c2"]]
print("  C6 = C2 images:", len(same), "| all their boxes start in the top-left cell (approx.):", sum(r["origin"] for r in same),
      "| images with all boxes at the top-left cell overall:", sum(r["origin"] for r in rows))
sh = [r for r in rows if r["shuffled"]]
print("  shuffled images:", len(sh), "| boxes changed (exact string):", sum(r["changed"] for r in sh),
      "| still different after ignoring case and punctuation:", sum(r["changed_norm"] for r in sh),
      "| of those, given string empty after that:", sum(r["empty"] for r in sh),
      "| images with at least one such box:", sum(r["changed_norm"] > 0 for r in sh))
