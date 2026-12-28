"""The readable summary (Markdown) of the tables of word_table.summarize. No files, no GPU."""
from conventions import SPOTTER_NAMES, STRATA

READER_NAMES = {"parseq": "PARSeq", "trocr": "TrOCR"}
GROUP_NAMES = {
    "all": "all words", "hinted": "hinted", "unhinted": "unhinted",
    "unhinted_in_partially_guided_images": "unhinted, in images with a hinted word",
    "hinted_right_string": "hinted with the right string", "hinted_wrong_string": "hinted with a wrong string",
    "not_conditionable": "not conditionable"}


def table(header, lines):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(map(str, line)) + " |" for line in lines]) + "\n"


def percent(value):
    return "-" if value is None else "%.1f" % (100 * value)


def with_words(row):
    return "-" if row is None or not row["words"] else "%.1f (%d/%d)" % (100 * row["value"], row["hits"], row["words"])


def decibel(value, digits=2):
    return "-" if value is None else value if isinstance(value, str) else "%.*f" % (digits, value)


def text(title, notes, names, totals, result, pairs):
    """`totals` is {condition: word_table.totals}."""
    parts = ["# %s\n" % title, "\n".join("- " + note for note in notes) + "\n"]
    parts.append("## Whole conditions, official scores without lexicon\n")
    lines = []
    for name in names:
        for spotter, label in SPOTTER_NAMES.items():
            count, score = totals[name][spotter]["totals"], totals[name][spotter]["scores"]
            lines.append([name, label, count["tp_e2e"], count["tp_det"], count["det"]] + [
                percent(score[task][key]) for task in ("detection", "e2e") for key in ("precision", "recall", "f1")])
    parts.append(table(["condition", "spotter", "words read exactly", "words detected", "detections", "detection P", "R", "F1",
                        "end-to-end P", "R", "F1"], lines))

    index = {(r["hints_of"], r["group"], r["size"], r["condition"], r["metric"]): r for r in result["words"]}
    parts.append("## Fixed crops on all scorable words, % correct\n")
    lines = [[name, READER_NAMES[reader]] + [with_words(index.get(("", "all", size, name, reader + "_correct"))) for size in ("all sizes",) + STRATA]
             for name in names for reader in READER_NAMES]
    parts.append(table(["condition", "recognizer", "all sizes", *STRATA], lines))

    metrics = [("trocr_correct", "TrOCR correct"), ("parseq_correct", "PARSeq correct"), ("testr_exact", "TESTR exact"),
               ("testr_detected", "TESTR detected"), ("abcnetv2_exact", "ABCNet v2 exact")]
    for entry in result["hint_assignments"]:
        hints_of = entry["hints_of"]
        parts.append("## Words grouped by the hints of %s\n" % ", ".join(entry["conditions"]))
        parts.append("The groups are fixed by these hints; every condition is evaluated on the same words. Recall only: "
                     "a detection belongs to no word, so there is no precision per group. Crops count scorable words, spotters all.\n")
        used = [group for group in GROUP_NAMES if group != "all" and index[hints_of, group, "all sizes", names[0], "testr_exact"]["words"]]
        parts.append("Groups without a word: %s.\n" % (", ".join(GROUP_NAMES[g] for g in GROUP_NAMES if g != "all" and g not in used) or "none"))
        lines = [[GROUP_NAMES[group], name] + [with_words(index.get((hints_of, group, "all sizes", name, key))) for key, _ in metrics]
                 for group in used for name in names]
        parts.append(table(["group", "condition"] + [label for _, label in metrics], lines))
        lines = [[GROUP_NAMES[group], name] + [with_words(index.get((hints_of, group, size, name, "trocr_correct"))) for size in STRATA]
                 for group in ("hinted", "unhinted") if group in used for name in names]
        parts.append("By word size, TrOCR correct:\n")
        parts.append(table(["group", "condition", *STRATA], lines))
        wrong = [[name] + [with_words(index.get((hints_of, "hinted_wrong_string", "all sizes", name, "%s_%s" % (reader, key))))
                           for reader in ("trocr", "parseq") for key in ("correct", "reads_hint")] for name in names]
        if "hinted_wrong_string" not in used:
            continue
        parts.append("Scorable words with a wrong hint string: what the crop reads as\n")
        parts.append(table(["condition", "TrOCR: ground truth", "TrOCR: the hint string", "PARSeq: ground truth", "PARSeq: the hint string"], wrong))

    parts.append("## Background\n")
    parts.append("Outside the union of all ground-truth polygons. Invariance: against the no-text restoration. "
                 "Fidelity: against the clean image. PSNR in dB; the image mean is capped at 100 per image. "
                 "LPIPS (isolated) counts only changes outside the text.\n")
    found = {(r["condition"], r["against"], r["metric"]): r["value"] for r in result["background"]}
    keys = [("psnr_out_image_mean", 2), ("psnr_out_pooled", 2), ("lpips_out_isolated", 4), ("lpips_out", 4)]
    parts.append(table(["condition"] + [kind + ": " + label for kind in ("invariance", "fidelity") for label in (
        "PSNR image mean", "PSNR pooled", "LPIPS isolated", "LPIPS")], [
            [name] + [decibel(found.get((name, against, key)), digits) for against in ("no_text", "clean") for key, digits in keys]
            for name in names]))

    parts.append("## Differences between conditions\n")
    parts.append("First minus second, 95 % percentile interval of a paired bootstrap over images; `*`: the interval excludes 0. "
                 "Percentage points, except PSNR (dB) and LPIPS. All other groups, sizes and metrics: differences.csv.\n")
    selected = [("", "all", "testr_exact"), ("", "all", "testr_detected"), ("", "all", "abcnetv2_exact"), ("", "", "testr_e2e_none_F1"),
                ("", "", "testr_det_F1"), ("", "", "abcnetv2_e2e_none_F1"), ("", "all", "trocr_correct"), ("", "all", "parseq_correct")]
    for first, second in pairs:
        rows = [r for r in result["differences"] if (r["first_condition"], r["second_condition"]) == (first, second)]
        lines = []
        for r in rows:
            whole = ("", r["group"], r["metric"]) in selected and not r["hints_of"]
            grouped = r["hints_of"] and r["metric"] in ("trocr_correct", "parseq_correct", "testr_exact", "testr_detected", "trocr_reads_hint", "parseq_reads_hint")
            outside = r["metric"] in ("psnr_out_image_mean", "psnr_out_pooled", "lpips_out_isolated")
            if r["size"] not in ("", "all sizes") or not (whole or grouped or outside) or r["difference"] is None:
                continue
            scale, digits = (1, 4 if "lpips" in r["metric"] else 2) if outside else (100, 1)
            show = [decibel(v if v is None or isinstance(v, str) else scale * v, digits) for v in (
                r["first"], r["second"], r["difference"], r["ci_low"], r["ci_high"])]
            where = GROUP_NAMES.get(r["group"], "outside the text, against " + r["against"] if outside else "whole condition")
            if r["hints_of"]:
                where += " (hints of %s)" % r["hints_of"]
            lines.append([where, r["metric"], show[0], show[1], "%s [%s, %s]%s" % (*show[2:], " *" if r["interval_excludes_0"] else "")])
        parts.append("### %s minus %s\n" % (first, second))
        parts.append(table(["words", "metric", "first", "second", "difference"], lines))
    return "\n".join(parts)
