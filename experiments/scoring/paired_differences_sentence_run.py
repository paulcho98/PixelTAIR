"""Quick paired differences between weights (not part of the reviewed harness; CPU only, reads existing records)."""
import csv, json, sys
import numpy as np
R = "/work/pixeltair_runs"
rng = np.random.default_rng(0)
B = 4000
def counts(folder, cell, key):
    d = json.load(open(f"{folder}/scores/testr/{cell}.json"))["results"]["none"]
    per = d["per_image"]
    ids = sorted(per)
    a = np.array([[per[i]["gt"], per[i]["det"], per[i][key]] for i in ids], dtype=float)
    return ids, a
def f1(a):  # a: (..., 3) summed counts gt, det, tp
    return 2 * a[..., 2] / np.maximum(a[..., 0] + a[..., 1], 1)
def paired(fa, ca, fb, cb, key="tp_e2e"):
    ia, a = counts(fa, ca, key); ib, b = counts(fb, cb, key)
    assert ia == ib, "different images"
    n = len(ia)
    idx = rng.integers(0, n, size=(B, n))
    sa, sb = f1(a.sum(0)), f1(b.sum(0))
    diff = f1(a[idx].sum(1)) - f1(b[idx].sum(1))
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return 100 * sa, 100 * sb, 100 * (sa - sb), 100 * lo, 100 * hi
rel = {s: f"{R}/eval/{s}" for s in ("realtext", "satext_lv2")}
sen = {s: f"{R}/trained_scores/sentence/step-5000/eval/{s}" for s in rel}
first = {s: f"{R}/trained_scores/bind_ocr_loss/step-5000/eval/{s}" for s in rel}
print("READING (TESTR end-to-end F1, no lexicon), paired over images: A, B, A-B [95 %]")
for s in rel:
    for label, fa, ca, fb, cb, key in [
        ("sentence run with sentence  vs  released with sentence", sen[s], "C1", rel[s], "C1", "tp_e2e"),
        ("sentence run no text        vs  released no text", sen[s], "C0", rel[s], "C0", "tp_e2e"),
        ("first run with bind         vs  released with bind", first[s], "C4", rel[s], "C4", "tp_e2e"),
        ("first run no text           vs  released no text", first[s], "C0", rel[s], "C0", "tp_e2e"),
        ("sentence run with sentence  vs  first run with bind", sen[s], "C1", first[s], "C4", "tp_e2e"),
        ("sentence run no text        vs  first run no text", sen[s], "C0", first[s], "C0", "tp_e2e"),
        ("DETECTION F1: sentence run no text vs released no text", sen[s], "C0", rel[s], "C0", "tp_det"),
        ("DETECTION F1: first run no text    vs released no text", first[s], "C0", rel[s], "C0", "tp_det"),
    ]:
        a, b, d, lo, hi = paired(fa, ca, fb, cb, key)
        print(f"  {s:10s} {label:58s} {a:5.1f} {b:5.1f}  {d:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]")
def table(path):
    rows = {r["id"]: r for r in csv.DictReader(open(path)) if r["id"] != "mean"}
    return rows
metrics = ["psnr", "ssim", "lpips", "dists", "niqe", "maniqa", "musiq", "clipiqa"]
print("\nIMAGE QUALITY, mean per-image difference A-B [95 %]")
for s in rel:
    for label, pa, pb in [
        ("sentence run, sentence  minus  released, sentence", f"{R}/iqa_unit/sentence_step_5000/{s}/sentence.csv", f"{R}/iqa_unit/released_weights/{s}/sentence.csv"),
        ("sentence run, no text   minus  released, no text", f"{R}/iqa_unit/sentence_step_5000/{s}/no_text.csv", f"{R}/iqa_unit/released_weights/{s}/no_text.csv"),
        ("sentence run: sentence  minus  no text", f"{R}/iqa_unit/sentence_step_5000/{s}/sentence.csv", f"{R}/iqa_unit/sentence_step_5000/{s}/no_text.csv"),
    ]:
        A, Bt = table(pa), table(pb)
        ids = sorted(A); assert ids == sorted(Bt)
        out = []
        for m in metrics:
            d = np.array([float(A[i][m]) - float(Bt[i][m]) for i in ids])
            idx = rng.integers(0, len(d), size=(B, len(d)))
            lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
            out.append(f"{m} {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
        print(f"  {s:10s} {label}\n      " + "\n      ".join(out))
