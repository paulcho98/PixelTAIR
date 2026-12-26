"""Quick paired differences for the two runs trained without text input (not part of the reviewed harness;
CPU only, reads the existing per-image records). Conditions on disk: C0 = no text, C4 = bind."""
import json
import numpy as np
R = "/work/pixeltair_runs"
rng = np.random.default_rng(0); B = 4000
def counts(folder, cell, key):
    per = json.load(open(f"{folder}/scores/testr/{cell}.json"))["results"]["none"]["per_image"]
    ids = sorted(per)
    return ids, np.array([[per[i]["gt"], per[i]["det"], per[i][key]] for i in ids], dtype=float)
f1 = lambda a: 2 * a[..., 2] / np.maximum(a[..., 0] + a[..., 1], 1)
def paired(fa, ca, fb, cb, key="tp_e2e"):
    ia, a = counts(fa, ca, key); ib, b = counts(fb, cb, key); assert ia == ib
    idx = rng.integers(0, len(ia), size=(B, len(ia)))
    d = f1(a[idx].sum(1)) - f1(b[idx].sum(1)); lo, hi = np.percentile(d, [2.5, 97.5])
    return 100 * f1(a.sum(0)), 100 * f1(b.sum(0)), 100 * (f1(a.sum(0)) - f1(b.sum(0))), 100 * lo, 100 * hi
sets = ("realtext", "satext_lv2")
rel = {s: f"{R}/eval/{s}" for s in sets}
run = lambda name: {s: f"{R}/trained_scores/{name}/step-5000/eval/{s}" for s in sets}
nt, nto, bind, first = run("no_text"), run("no_text_ocr_loss"), run("bind"), run("bind_ocr_loss")
for s in sets:
    print(f"\n{s}: end-to-end F1 (TESTR, no lexicon): trained weights x test condition")
    for name, f in (("released", rel), ("no_text", nt), ("no_text_ocr_loss", nto), ("bind", bind), ("bind_ocr_loss", first)):
        a = 100 * f1(counts(f[s], "C0", "tp_e2e")[1].sum(0)); b = 100 * f1(counts(f[s], "C4", "tp_e2e")[1].sum(0))
        d = 100 * f1(counts(f[s], "C0", "tp_det")[1].sum(0))
        print(f"  {name:18s} no text {a:5.1f}   bind {b:5.1f}   (detection F1 without text {d:5.1f})")
    print("  paired differences A-B [95 %]:")
    for label, fa, ca, fb, cb, key in [
        ("no_text run vs released, tested without text (training alone)", nt[s], "C0", rel[s], "C0", "tp_e2e"),
        ("no_text_ocr_loss vs no_text run, tested without text (OCR loss, no text)", nto[s], "C0", nt[s], "C0", "tp_e2e"),
        ("no_text_ocr_loss vs released, tested without text", nto[s], "C0", rel[s], "C0", "tp_e2e"),
        ("no_text run: bind vs no text at test (response to text it never trained with)", nt[s], "C4", nt[s], "C0", "tp_e2e"),
        ("no_text_ocr_loss run: bind vs no text at test", nto[s], "C4", nto[s], "C0", "tp_e2e"),
        ("released: bind vs no text at test", rel[s], "C4", rel[s], "C0", "tp_e2e"),
        ("bind run vs no_text run, both tested with bind (training WITH the text input)", bind[s], "C4", nt[s], "C4", "tp_e2e"),
        ("bind_ocr_loss vs no_text_ocr_loss, both tested with bind", first[s], "C4", nto[s], "C4", "tp_e2e"),
        ("bind_ocr_loss vs no_text_ocr_loss, both tested without text", first[s], "C0", nto[s], "C0", "tp_e2e"),
        ("bind run vs no_text run, both tested without text", bind[s], "C0", nt[s], "C0", "tp_e2e"),
        ("DETECTION: no_text_ocr_loss vs released, without text", nto[s], "C0", rel[s], "C0", "tp_det"),
        ("DETECTION: no_text run vs released, without text", nt[s], "C0", rel[s], "C0", "tp_det"),
    ]:
        a, b, d, lo, hi = paired(fa, ca, fb, cb, key)
        print(f"    {label:78s} {a:5.1f} {b:5.1f}  {d:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]")
