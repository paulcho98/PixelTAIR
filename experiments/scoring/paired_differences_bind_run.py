"""Quick paired differences for the bind run (not part of the reviewed harness; CPU only, reads existing records)."""
import csv, json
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
bind, first, sen = run("bind"), run("bind_ocr_loss"), run("sentence")
print("READING (TESTR end-to-end F1, no lexicon), paired over images: A, B, A-B [95 %]")
for s in sets:
    for label, fa, ca, fb, cb, key in [
        ("bind run with bind      vs released with bind", bind[s], "C4", rel[s], "C4", "tp_e2e"),
        ("bind run no text        vs released no text", bind[s], "C0", rel[s], "C0", "tp_e2e"),
        ("first run with bind     vs bind run with bind   (what the OCR loss adds)", first[s], "C4", bind[s], "C4", "tp_e2e"),
        ("first run no text       vs bind run no text", first[s], "C0", bind[s], "C0", "tp_e2e"),
        ("bind run with bind      vs sentence run with sentence", bind[s], "C4", sen[s], "C1", "tp_e2e"),
        ("bind run no text        vs sentence run no text", bind[s], "C0", sen[s], "C0", "tp_e2e"),
        ("bind run: bind          vs no text", bind[s], "C4", bind[s], "C0", "tp_e2e"),
        ("bind run: shuffled      vs no text", bind[s], "C5", bind[s], "C0", "tp_e2e"),
        ("DETECTION F1: bind run no text vs released no text", bind[s], "C0", rel[s], "C0", "tp_det"),
    ]:
        a, b, d, lo, hi = paired(fa, ca, fb, cb, key)
        print(f"  {s:10s} {label:72s} {a:5.1f} {b:5.1f}  {d:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]")
metrics = ["psnr", "ssim", "lpips", "dists", "niqe", "maniqa", "musiq", "clipiqa"]
def table(path): return {r["id"]: r for r in csv.DictReader(open(path)) if r["id"] != "mean"}
print("\nIMAGE QUALITY, mean per-image difference A-B (interval excludes zero: *)")
for s in sets:
    for label, pa, pb in [
        ("bind run, bind  minus  released, bind", f"{R}/iqa_unit/bind_step_5000/{s}/bind.csv", f"{R}/iqa_unit/released_weights/{s}/bind.csv"),
        ("bind run, bind  minus  first run, bind", f"{R}/iqa_unit/bind_step_5000/{s}/bind.csv", f"{R}/iqa_unit/bind_ocr_loss_step_5000/{s}/bind.csv"),
    ]:
        A, Bt = table(pa), table(pb); ids = sorted(A); assert ids == sorted(Bt)
        out = []
        for m in metrics:
            d = np.array([float(A[i][m]) - float(Bt[i][m]) for i in ids]); idx = rng.integers(0, len(d), size=(B, len(d)))
            lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5]); out.append(f"{m} {d.mean():+.4f}{'*' if lo > 0 or hi < 0 else ''}")
        print(f"  {s:10s} {label}: " + "  ".join(out))
