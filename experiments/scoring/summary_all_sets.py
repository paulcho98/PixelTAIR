"""Quick summary over all test sets: end-to-end F1 per trained weights and test condition, and the main paired
differences (not part of the reviewed harness; CPU only, reads the existing per-image records).
Conditions on disk: C0 = no text, C1 = sentence, C4 = bind, C5 = bind with shuffled strings."""
import json, os, sys
import numpy as np
R = "/work/pixeltair_runs"
rng = np.random.default_rng(0); B = 4000
SETS = ("realtext", "satext_lv1", "satext_lv2", "satext_lv3")
def folder(weights, s):
    return f"{R}/eval/{s}" if weights == "released" else f"{R}/trained_scores/{weights}/step-5000/eval/{s}"
def counts(weights, s, cell, key="tp_e2e"):
    path = f"{folder(weights, s)}/scores/testr/{cell}.json"
    if not os.path.exists(path):
        return None
    per = json.load(open(path))["results"]["none"]["per_image"]
    ids = sorted(per)
    return ids, np.array([[per[i]["gt"], per[i]["det"], per[i][key]] for i in ids], dtype=float)
f1 = lambda a: 2 * a[..., 2] / np.maximum(a[..., 0] + a[..., 1], 1)
def score(weights, s, cell, key="tp_e2e"):
    c = counts(weights, s, cell, key)
    return None if c is None else 100 * f1(c[1].sum(0))
def paired(s, wa, ca, wb, cb, key="tp_e2e"):
    a, b = counts(wa, s, ca, key), counts(wb, s, cb, key)
    if a is None or b is None:
        return None
    assert a[0] == b[0]
    idx = rng.integers(0, len(a[0]), size=(B, len(a[0])))
    d = f1(a[1][idx].sum(1)) - f1(b[1][idx].sum(1)); lo, hi = np.percentile(d, [2.5, 97.5])
    return 100 * (f1(a[1].sum(0)) - f1(b[1].sum(0))), 100 * lo, 100 * hi
show = lambda v: "   - " if v is None else f"{v:5.1f}"
ROWS = [("released", "C1"), ("no_text", None), ("no_text_ocr_loss", None), ("bind", None), ("bind_ocr_loss", None),
        ("sentence", "C1"), ("sentence_ocr_loss", "C1")]
print("END-TO-END F1 (TESTR, no lexicon): trained weights, then per test set: no text | bind | sentence | detection F1 without text")
print(f"{'':20s}" + "".join(f"{s:>30s}" for s in SETS))
for w, _ in ROWS:
    line = f"{w:20s}"
    for s in SETS:
        line += "   " + " ".join(show(score(w, s, c)) for c in ("C0", "C4", "C1")) + " |" + show(score(w, s, "C0", "tp_det"))
    print(line)
print("\nPAIRED DIFFERENCES A-B [95 %] per test set")
PAIRS = [
    ("training with bind: bind run vs released, with bind", "bind", "C4", "released", "C4", "tp_e2e"),
    ("OCR loss on top of bind: bind_ocr_loss vs bind, with bind", "bind_ocr_loss", "C4", "bind", "C4", "tp_e2e"),
    ("sentence run vs released, with the sentence", "sentence", "C1", "released", "C1", "tp_e2e"),
    ("bind run vs sentence run, each with its text", "bind", "C4", "sentence", "C1", "tp_e2e"),
    ("OCR loss without text: no_text_ocr_loss vs no_text, no text", "no_text_ocr_loss", "C0", "no_text", "C0", "tp_e2e"),
    ("training alone: no_text vs released, no text", "no_text", "C0", "released", "C0", "tp_e2e"),
    ("bind_ocr_loss vs no_text_ocr_loss, with bind", "bind_ocr_loss", "C4", "no_text_ocr_loss", "C4", "tp_e2e"),
    ("bind vs no_text, with bind", "bind", "C4", "no_text", "C4", "tp_e2e"),
    ("DETECTION without text: no_text_ocr_loss vs released", "no_text_ocr_loss", "C0", "released", "C0", "tp_det"),
    ("DETECTION without text: bind_ocr_loss vs released", "bind_ocr_loss", "C0", "released", "C0", "tp_det"),
    ("sentence_ocr_loss vs sentence, with the sentence (OCR loss on the sentence)", "sentence_ocr_loss", "C1", "sentence", "C1", "tp_e2e"),
    ("bind_ocr_loss with bind vs sentence_ocr_loss with the sentence", "bind_ocr_loss", "C4", "sentence_ocr_loss", "C1", "tp_e2e"),
    ("sentence_ocr_loss vs no_text_ocr_loss, no text", "sentence_ocr_loss", "C0", "no_text_ocr_loss", "C0", "tp_e2e"),
    ("DETECTION without text: sentence_ocr_loss vs released", "sentence_ocr_loss", "C0", "released", "C0", "tp_det"),
]
for label, wa, ca, wb, cb, key in PAIRS:
    cells = []
    for s in SETS:
        r = paired(s, wa, ca, wb, cb, key)
        cells.append("          -          " if r is None else f"{r[0]:+5.1f} [{r[1]:+5.1f},{r[2]:+5.1f}]")
    if any("[" in c for c in cells):
        print(f"{label:74s}" + "  ".join(cells))
