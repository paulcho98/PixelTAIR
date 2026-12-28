"""Scores of neutral predictions on manifest rows, by word size (CPU, no model).

Matching of regions: Phase-1's rule, score_localized.match_image (greedy, overlap above 0.5), run in the TESTR
environment by score_words.localized. A matched word is read exactly under one of three text rules:
    official     that of the same scorer: case-insensitive, one edge punctuation mark of the truth may be missing
    normalized   equal after evalcommon.normalize_text (the crop-score rule)
    raw          the same string
A ground-truth word of which normalize_text leaves nothing cannot be scored under "normalized". As in Phase 1
(words.count_words, recognizers.scorable) that rule leaves it out; the prediction matched to it is left out as well. Every
other prediction stays in its precision, also one that is itself empty under the rule: it is a wrong prediction. Each rule
therefore has its own ground_truth, predictions and matched, and says how many words it excluded.
Word size: evalcommon.short_side, the short side of the minimum-area rectangle around the polygon in the 512 frame, in
the strata of scripts/phase2/evaluation/conventions.py. A matched prediction counts in the stratum of its ground-truth
word, a false prediction (matched to nothing) in the stratum of its own region.
"""

import functools
import importlib
import sys

import paths

RULES = ("official", "normalized", "raw")
EMPTY = {  # what precision and F1 do with a prediction that is empty under the text rule, e.g. "&" under the normalized one
    "localized": "counting predictions that are empty under the rule as wrong",
    "string": "leaving out predictions that are empty under the rule",
}
CONVENTIONS = {
    "localized": {
        "official": "Phase-1's scorer: case-insensitive, one edge punctuation mark of the truth may be missing; every prediction counts",
        "normalized": "equal after evalcommon.normalize_text; true words that are empty under it, and the predictions matched to "
        f"them, are left out; precision and F1 {EMPTY['localized']}",
        "raw": f"the same string; precision and F1 {EMPTY['localized']}",
    },
    "string": f"multisets per image, no places; true words that are empty under the rule are left out; precision and f1 "
    f"{EMPTY['string']} (precision_counting_empty and f1_counting_empty count them as wrong)",
}
BELOW_32 = "below 32 px"  # the sum of the first three strata


@functools.lru_cache(maxsize=None)
def conventions():
    folder = str(paths.TREE / "scripts/phase2/evaluation")
    path = list(sys.path)
    sys.path.append(folder)
    try:
        return importlib.import_module("conventions")
    finally:
        sys.path[:] = path


def common():
    return paths.phase1("shared").evalcommon


def size_of(polygon):
    """(short side in px, name of the stratum)"""
    side = common().short_side(polygon)
    return side, conventions().stratum(side)


def scorable(text):
    """Whether the normalized rule can score this ground-truth word at all."""
    return bool(common().normalize_text(text))


def same(rule, truth, found, official):
    if rule == "official":
        return official
    if rule == "normalized":
        return scorable(truth) and common().normalize_text(truth) == common().normalize_text(found)
    return truth == found


def match(rows, predictions):
    """({id: [None or (index of the predicted word, official text match)] per instance}, {id: indexes that count}).

    match_image counts regions after dropping the invalid ones. Each word is therefore also sent alone, as an image
    without ground truth, which says whether its region counts; that turns match_image's numbers into indexes here.
    """
    asked, single = dict(predictions), {}
    for row in rows:
        for index, word in enumerate(predictions[row["id"]]["words"]):
            if word["polygon"] is not None:
                name = f"word {index} of {row['id']}"
                single[row["id"], index] = name
                asked[name] = {"id": name, "status": "parsed", "words": [word]}
    alone = [{"id": name, "instances": []} for name in single.values()]
    result = paths.phase1("score_words").localized([*rows, *alone], asked, False)
    matches, counted = {}, {}
    for row in rows:
        name = row["id"]
        words = range(len(predictions[name]["words"]))
        counted[name] = [k for k in words if (name, k) in single and result["per_image"][single[name, k]]["det"]]
        if len(counted[name]) != result["per_image"][name]["det"]:
            raise RuntimeError(f"{name}: the scorer counted other regions together than one by one")
        matches[name] = [None] * len(row["instances"])
        for truth, index, exact in result["matches"][name]:
            matches[name][truth] = (counted[name][index], bool(exact))
    return matches, counted


def table(words, false):
    """Counts and rates of ground-truth words and false predictions, for one text rule after another."""
    truth, matched = len(words), sum(word["matched"] for word in words)
    result = {
        "ground_truth": truth,
        "predictions": matched + len(false),
        "matched": matched,
        "false_predictions": len(false),
        "detection": paths.phase1("words").ratios(matched, matched + len(false), truth),
    }
    for rule in RULES:
        used = [word for word in words if rule != "normalized" or word["scorable"]]
        exact, found = sum(word[rule] for word in used), sum(word["matched"] for word in used)
        result[rule] = {
            "ground_truth": len(used),
            "ground_truth_excluded": truth - len(used),
            "predictions": found + len(false),
            "predictions_excluded": matched - found,
            "exact": exact,
            "matched_but_misread": found - exact,
            **paths.phase1("words").ratios(exact, found + len(false), len(used)),
        }
    return result


def by_size(function, words, false=()):
    """{"all" and every stratum: function(words of it, false predictions of it)}"""
    strata = conventions().STRATA
    chosen = {"all": strata, **{name: (name,) for name in strata}, BELOW_32: strata[:3]}
    return {
        name: function([w for w in words if w["size"] in part], [f for f in false if f["size"] in part])
        for name, part in chosen.items()
    }


def string_recall(rows, predictions, words):
    """Recall by string on the given words, as a lower and an upper bound (words.subset_string_recall)."""
    subset = {(word["id"], word["index"]) for word in words}
    return paths.phase1("words").subset_string_recall(rows, predictions, subset)


def score(rows, predictions):
    """rows: of the manifest; predictions: {id: prediction} of exactly these ids."""
    neutral = paths.phase1("words")
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids) or set(ids) != set(predictions):
        raise ValueError("The predictions are not those of the rows")
    for name, value in predictions.items():
        neutral.check_prediction(value, name)
    matches, counted = match(rows, predictions)
    words, false = [], []
    for row in rows:
        name, taken = row["id"], set()
        for index, instance in enumerate(row["instances"]):
            side, size = size_of(instance["polygon"])
            found = matches[name][index]
            entry = {"id": name, "index": index, "text": instance["text"], "short_side": round(side, 3), "size": size,
                     "scorable": scorable(instance["text"]), "matched": found is not None, "read_as": None}  # fmt: skip
            if found is not None:
                taken.add(found[0])
                entry["read_as"] = predictions[name]["words"][found[0]]["text"]
            for rule in RULES:
                entry[rule] = found is not None and same(rule, instance["text"], entry["read_as"], found[1])
            words.append(entry)
        for index in counted[name]:
            if index not in taken:
                word = predictions[name]["words"][index]
                side, size = size_of(word["polygon"])
                false.append({"id": name, "text": word["text"], "short_side": round(side, 3), "size": size})
    answers = neutral.answer_statistics(predictions)
    return {
        "images": len(rows),
        "conventions": CONVENTIONS,
        "answers": answers,  # parsed, unparseable, unfinished; words, words without a region
        "predicted_words_whose_region_does_not_count": answers["words"] - sum(map(len, counted.values())),
        "string": neutral.string_scores(rows, predictions),
        "string_recall_by_size": by_size(lambda part, _: string_recall(rows, predictions, part), words),
        "localized": by_size(table, words, false),
        "words": words,
        "false_predictions": false,
    }
