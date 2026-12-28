"""Tables of the step-3,000 diagnostic from scored words (CPU, no model).

A predicted word below a confidence threshold becomes "no reading": it no longer counts as a prediction or as a hit, but
its region stays a located region. The matching of regions to true words is that of the unfiltered answer at every
threshold, so the number of matched regions never changes. Text rule: "official"; regions: scoring.match.
Thresholds are chosen and reported on the same 64 development images: the numbers are optimistic.
"""

import math

import paths  # first: it puts this tree on the path

import numpy as np

import scoring

SCORES = {  # name in the tables: field of a word, sign; higher is more confident
    "mean log-probability of the text tokens (primary)": ("text_mean_log_probability", 1),
    "minimum log-probability of the text tokens": ("text_minimum_log_probability", 1),
    "negative mean entropy of the text tokens": ("text_mean_entropy", -1),
}
PRIMARY = next(iter(SCORES))
PRECISION_BARS = (0.75, 0.85)
SMALL = set(scoring.conventions().STRATA[:3])  # below 32 px


def value(word, name):
    field, sign = SCORES[name]
    return sign * word[field]


def scored(rows, predictions, confidence):
    """([every predicted word with its confidence and its fate], cell numbers). confidence: {id: words of scored_words}."""
    matches, counted = scoring.match(rows, predictions)
    words = []
    for row in rows:
        name = row["id"]
        truth_of = {found[0]: (index, found[1]) for index, found in enumerate(matches[name]) if found is not None}
        for index, (word, own) in enumerate(zip(predictions[name]["words"], confidence[name], strict=True)):
            truth, correct = truth_of.get(index, (None, False))
            instance = None if truth is None else row["instances"][truth]
            side, size = (None, None) if instance is None else scoring.size_of(instance["polygon"])
            words.append({
                "id": name, "index": index, **own, "polygon": word["polygon"],
                "predicted_height": None if word["polygon"] is None else scoring.size_of(word["polygon"])[0],
                "region_counts": index in counted[name], "matched": truth is not None, "correct": bool(correct),
                "true_index": truth, "true_text": instance and instance["text"], "true_height": side, "true_size": size,
            })  # fmt: skip
    result = scoring.score(rows, predictions)
    table, small = result["localized"]["all"], result["localized"][scoring.BELOW_32]
    cell = {
        "true_words": table["ground_truth"], "true_words_below_32": small["ground_truth"],
        "predictions": table["predictions"], "matched_regions": table["matched"],
        "matched_regions_below_32": small["matched"],
        "read_exactly": table["official"]["exact"], "read_exactly_below_32": small["official"]["exact"],
        "precision": table["official"]["precision"], "recall": table["official"]["recall"],
        "f1": table["official"]["f1"], "recall_below_32": small["official"]["recall"],
        "region_precision": table["detection"]["precision"], "region_recall": table["detection"]["recall"],
        **{key: result["answers"][f"{key}_answers"] for key in ("parsed", "unparseable", "unfinished")},
    }  # fmt: skip
    everything = at_threshold(words, cell, PRIMARY, -math.inf)
    same = ("predictions", "matched_regions", "read_exactly", "read_exactly_below_32", "precision", "recall", "recall_below_32", "f1")
    if any(everything[key] != cell[key] for key in same):
        raise RuntimeError(f"The words do not add up to the scorer's table: {everything}, {cell}")
    return words, cell


def changes(before, after, ids, size="all"):
    """What reading another input changes for the same true words: words read exactly under one of the two only, and the
    change in the number read with a 95 % interval from drawing the images anew. ids: of all images, also those without words."""
    def read(words):
        return {(w["id"], w["true_index"]) for w in words if w["correct"] and (size == "all" or w["true_size"] in SMALL)}

    first, second = read(before), read(after)
    each = np.array([sum(name == i for name, _ in second) - sum(name == i for name, _ in first) for i in ids])
    drawn = each[np.random.default_rng(0).integers(0, len(ids), (2000, len(ids)))].sum(1)
    low, high = np.percentile(drawn, [2.5, 97.5])
    return {"gained": len(second - first), "lost": len(first - second), "change": int(each.sum()), "low": float(low), "high": float(high)}


def at_threshold(words, cell, name, threshold):
    words = [word for word in words if word["region_counts"]]
    kept = [word for word in words if value(word, name) >= threshold]
    exact = sum(word["correct"] for word in kept)
    small = sum(word["correct"] and word["true_size"] in SMALL for word in kept)
    return {
        "threshold": threshold, "predictions": len(kept), "read_exactly": exact,
        **paths.phase1("words").ratios(exact, len(kept), cell["true_words"]),
        "read_exactly_below_32": small,
        "recall_below_32": small / cell["true_words_below_32"] if cell["true_words_below_32"] else 0.0,
        "matched_regions": sum(word["matched"] for word in words),  # of the unfiltered answer, by definition
        "matched_regions_that_keep_a_reading": sum(word["matched"] for word in kept),
    }  # fmt: skip


def sweep(words, cell, name):
    """One line for "keep all" and one for every second percentile of the observed scores."""
    observed = [value(word, name) for word in words if word["region_counts"]]
    lines = [{"score": name, "percentile": "keep all", **at_threshold(words, cell, name, -math.inf)}]
    for percentile in range(2, 101, 2) if observed else ():
        threshold = float(np.percentile(observed, percentile))
        lines.append({"score": name, "percentile": percentile, **at_threshold(words, cell, name, threshold)})
    return lines


def every_threshold(words, cell, name):
    """From the strictest threshold to the loosest, one line per distinct observed score."""
    observed = sorted({value(word, name) for word in words if word["region_counts"]}, reverse=True)
    return [at_threshold(words, cell, name, threshold) for threshold in observed]


def best_points(words, cell, name):
    """{bar: the line of highest recall with at least that precision, over all distinct scores, or None}; of equal
    recall the more precise one."""
    lines = [line for line in every_threshold(words, cell, name) if line["read_exactly"]]
    return {
        bar: max((line for line in lines if line["precision"] >= bar), key=lambda x: (x["recall"], x["precision"]), default=None)
        for bar in PRECISION_BARS
    }


def area(words, cell, name):
    """Area under the precision-recall curve as average precision: the sum over the thresholds of the gain in recall
    times the precision there. It cannot exceed the recall of "keep all"; the last number is the share of that."""
    total, before = 0.0, 0.0
    for line in every_threshold(words, cell, name):
        total, before = total + (line["recall"] - before) * line["precision"], line["recall"]
    return {"area": total, "largest_possible": before, "share_of_the_largest": total / before if before else None}


def calibration(words, name):
    """The words in ten groups of equal size (as far as possible) from the least to the most confident."""
    words = sorted((word for word in words if word["region_counts"]), key=lambda word: value(word, name))
    lines = []
    for number, part in enumerate(np.array_split(np.arange(len(words)), min(10, len(words))) if words else (), 1):
        part = [words[i] for i in part]
        lines.append({
            "score": name, "group": number, "words": len(part), "lowest": value(part[0], name), "highest": value(part[-1], name),
            "mean_word_geometric_token_probability": float(np.mean([math.exp(word["text_mean_log_probability"]) for word in part])),
            "correct": sum(word["correct"] for word in part), "share_correct": sum(word["correct"] for word in part) / len(part),
            "share_on_a_true_word": sum(word["matched"] for word in part) / len(part),
        })  # fmt: skip
    return lines


def samples(words, count=30, errors=20):
    """(highest-confidence errors, lowest-confidence correct words), together at most count; either fills up for the other."""
    words = sorted((word for word in words if word["region_counts"]), key=lambda word: value(word, PRIMARY))
    wrong, right = [word for word in reversed(words) if not word["correct"]], [word for word in words if word["correct"]]
    few = min(len(right), max(count - errors, count - len(wrong)))
    return wrong[: count - few], right[:few]


# ---------------------------------------------------------------- text


def percent(number):
    return "-" if number is None else f"{100 * number:.1f}"


def lines_of(header, body):
    def clean(cell):
        return str(cell).replace("|", "\\|").replace("\n", " ")

    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *("| " + " | ".join(map(clean, r)) + " |" for r in body), ""]


SWEEP_HEADER = ["threshold", "predictions kept", "read exactly", "precision %", "recall %", "recall below 32 px %", "F1 %",
                "matched regions (unfiltered)", "matched regions that keep a reading"]  # fmt: skip


def sweep_cells(line):
    threshold = "keep all" if line["threshold"] == -math.inf else f"{line['threshold']:.3f}"
    return [threshold, line["predictions"], line["read_exactly"], percent(line["precision"]), percent(line["recall"]),
            percent(line["recall_below_32"]), percent(line["f1"]), line["matched_regions"], line["matched_regions_that_keep_a_reading"]]  # fmt: skip


def confidence_section(title, words, cell, full):
    """The part of summary.md about one cell. full: with the sweep and the calibration, not only the best points."""
    out, body = [f"### {title}", ""], []
    for name in SCORES:
        found = area(words, cell, name)
        for bar, line in best_points(words, cell, name).items():
            cells = sweep_cells(line) if line else ["no threshold reaches it", *["-"] * (len(SWEEP_HEADER) - 1)]
            body.append([name, f"at least {100 * bar:.0f} %", *cells, f"{found['area']:.4f} of at most {found['largest_possible']:.4f}"])
    out += lines_of(["confidence score", "precision wanted", *SWEEP_HEADER, "area under precision-recall"], body)
    if full:
        out += [f"Sweep of the {PRIMARY}, every tenth percentile (all steps: sweep.csv):", ""]
        rows = [line for line in sweep(words, cell, PRIMARY) if line["percentile"] == "keep all" or line["percentile"] % 10 == 0]
        out += lines_of(["percentile", *SWEEP_HEADER], [[line["percentile"], *sweep_cells(line)] for line in rows])
        out += ["Calibration, ten groups from the least to the most confident:", ""]
        out += lines_of(["group", "words", "score from", "to", "mean over words of the geometric mean token probability", "correct %", "on a true word %"],
                        [[c["group"], c["words"], f"{c['lowest']:.3f}", f"{c['highest']:.3f}", f"{c['mean_word_geometric_token_probability']:.2f}",
                          percent(c["share_correct"]), percent(c["share_on_a_true_word"])] for c in calibration(words, PRIMARY)])  # fmt: skip
    return out


def sample_section(title, words):
    wrong, right = samples(words)

    def body(part):
        for word in part:
            height = f"{word['true_height']:.0f}" if word["matched"] else f"{word['predicted_height']:.0f} (its own box)"
            yield [word["id"], word["true_text"] if word["matched"] else "(no true word there)", word["text"], height,
                   f"{word['text_mean_log_probability']:.3f}", f"{word['text_minimum_log_probability']:.3f}"]  # fmt: skip

    header = ["image", "true word", "read as", "height px", "mean log-probability", "minimum"]
    return [f"### {title}", "", f"Most confident errors ({len(wrong)}):", "", *lines_of(header, body(wrong)),
            f"Least confident correct words ({len(right)}):", "", *lines_of(header, body(right))]  # fmt: skip
