"""The per-word table, the groups of words, the metrics and their paired bootstrap. No GPU, no files.

A condition is a dict: `outcomes` {spotter: result of official_outcomes.py}, `words` {id: entries of
crop_readings.py} or None, `places` {id: result of hint_places.py}, `against` {reference: {id: errors}} or None.
The words are those of the manifest, in its order, in every condition.

Every metric is a ratio of two sums over images (scripts/eval/effects.py: Metric); a bootstrap replicate draws
images with replacement, the same images for all conditions and metrics, so every difference is paired.
"""
import numpy as np

import conditioning
import conventions
from conventions import SPOTTERS, STRATA, common

import effects

READERS = ("parseq", "trocr")


# ---------------------------------------------------------------- hints

def hint_status(truth, hint):
    """`none`, `right` or `wrong`. Right: equal after evalcommon.normalize_text (case-insensitive, letters and
    digits only), the rule by which readings are judged. A truth that is empty under it, like "&", cannot be
    judged so; it needs the same string up to case and outer spaces."""
    if hint is None:
        return "none"
    if common.normalize_text(truth):
        return "right" if common.normalize_text(truth) == common.normalize_text(hint) else "wrong"
    return "right" if truth.strip().lower() == hint.strip().lower() else "wrong"


def reads(word, reader, text):
    """Whether a finished reading equals `text` after normalization; an empty `text` is never read."""
    if word[reader] is None or (reader == "trocr" and not word["trocr_finished"]):
        return False
    wanted = common.normalize_text(text)
    return bool(wanted) and common.normalize_text(word[reader]) == wanted


# ---------------------------------------------------------------- the table

def table_rows(name, rows, condition):
    """One dict per ground-truth word, in the order of the manifest. `hint_status` and `hint_text` say what was
    given at the place of the word; `group` puts a word that is not conditionable aside, whatever lies there."""
    table, conditionable = [], conditioning.conditionable(rows)
    for row in rows:
        for index, instance in enumerate(row["instances"]):
            text, side = instance["text"], common.short_side(instance["polygon"])
            place = condition["places"][row["id"]][index]
            hint = None if place is None else place[1]
            can = conditionable[row["id"]][index]
            entry = {"condition": name, "id": row["id"], "instance_index": index, "text": text,
                     "short_side": round(side, 3), "size": conventions.stratum(side),
                     "conditionable": can, "scorable": None if condition["words"] is None else condition["words"][row["id"]][index]["scorable"],
                     "group": "not_conditionable" if not can else "unhinted" if hint is None else "hinted",
                      "hint_status": hint_status(text, hint), "hint_text": hint}
            for spotter in SPOTTERS:
                found = condition["outcomes"][spotter]["words"][row["id"]][index]
                entry.update({spotter + "_detected": bool(found["detected"]), spotter + "_exact": bool(found["exact"]),
                              spotter + "_text": found["text"]})
            if condition["words"] is not None:
                word = condition["words"][row["id"]][index]
                for reader in READERS:
                    entry[reader + "_reading"] = word[reader]
                    entry[reader + "_correct"] = reads(word, reader, text) if word["read"] else None
                    entry[reader + "_reads_hint"] = reads(word, reader, hint) if hint is not None and word["read"] else None
                entry["trocr_finished"] = word["trocr_finished"]
            table.append(entry)
    return table


def totals(table, per_image):
    """Totals and scores counted from the per-word table; the number of detections is per image."""
    result = {}
    for spotter in SPOTTERS:
        counts = {"gt": len(table), "det": sum(image["det"] for image in per_image[spotter].values()),
                  "tp_det": sum(row[spotter + "_detected"] for row in table),
                  "tp_e2e": sum(row[spotter + "_exact"] for row in table)}
        scores = {}
        for task, key in (("detection", "tp_det"), ("e2e", "tp_e2e")):
            precision = counts[key] / counts["det"] if counts["det"] else 0.0
            recall = counts[key] / counts["gt"] if counts["gt"] else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            scores[task] = {"precision": precision, "recall": recall, "f1": f1}
        result[spotter] = {"totals": counts, "scores": scores}
    return result


def check_totals(name, table, outcomes, official):
    """The table must add up to the official score files: `official` is {spotter: results.none of the file}."""
    found = totals(table, {spotter: outcomes[spotter]["per_image"] for spotter in SPOTTERS})
    for spotter in SPOTTERS:
        saved = official[spotter]
        per_image = {}
        for row in table:
            counts = per_image.setdefault(row["id"], [0, 0, 0])
            for n, value in enumerate((1, row[spotter + "_detected"], row[spotter + "_exact"])):
                counts[n] += value
        expected = {i: [c["gt"], c["tp_det"], c["tp_e2e"]] for i, c in saved["per_image"].items()}
        zero = [i for i, counts in expected.items() if i not in per_image and counts != [0, 0, 0]]
        wrong = [i for i, counts in per_image.items() if expected.get(i) != counts]
        same = found[spotter]["totals"] == saved["totals"] and all(
            abs(found[spotter]["scores"][task][key] - saved["scores"][task][key]) < 1e-12
            for task in ("detection", "e2e") for key in ("precision", "recall", "f1"))
        if zero or wrong or not same:
            raise SystemExit("%s, %s: the per-word table gives %s, the official score file %s (images: %s)" % (
                name, spotter, found[spotter]["totals"], saved["totals"], (zero + wrong)[:5]))
    return found


# ---------------------------------------------------------------- groups and metrics

def group_masks(status, conditionable, image):
    """{group: mask over the words} for one assignment of hints. Words that are not conditionable are a group of
    their own and in no other. A partially guided image has at least one hinted and one unhinted word."""
    status, conditionable, image = np.asarray(status), np.asarray(conditionable, dtype=bool), np.asarray(image)
    hinted, unhinted = conditionable & (status != "none"), conditionable & (status == "none")
    return {"hinted": hinted, "unhinted": unhinted,
            "unhinted_in_partially_guided_images": unhinted & np.isin(image, image[hinted]),
            "hinted_right_string": hinted & (status == "right"), "hinted_wrong_string": hinted & (status == "wrong"),
            "not_conditionable": ~conditionable}


class Words:
    """The words of one set as arrays, and per condition what each metric counts."""

    def __init__(self, rows, conditions):
        self.rows, self.ids = rows, [row["id"] for row in rows]
        self.tables = {name: table_rows(name, rows, condition) for name, condition in conditions.items()}
        self.conditions = conditions
        first = next(iter(self.tables.values()))
        number = {image_id: n for n, image_id in enumerate(self.ids)}
        self.image = np.array([number[row["id"]] for row in first])
        self.size = np.array([row["size"] for row in first])
        self.conditionable = np.array([row["conditionable"] for row in first])
        self.scorable = np.array([bool(row["scorable"]) for row in first])
        for name, table in self.tables.items():
            if conditions[name]["words"] is not None and [row["scorable"] for row in table] != self.scorable.tolist():
                raise SystemExit("%s: other words are scorable than in the first condition" % name)

    def hints(self, name):
        """The assignment of hints of a condition, comparable: [(status, string), ...]."""
        return [(row["hint_status"], row["hint_text"]) for row in self.tables[name]]

    def assignments(self):
        """[(name, conditions that share it, hints)]: every different assignment of hints once, named after its
        first condition. A condition without any hint makes no groups."""
        found = []
        for name in self.tables:
            hints = self.hints(name)
            if all(status == "none" for status, _ in hints):
                continue
            for entry in found:
                if entry[2] == hints:
                    entry[1].append(name)
                    break
            else:
                found.append((name, [name], hints))
        return found

    def ratio(self, hit, counted):
        """effects.Metric over images of the words `hit` among the words `counted`."""
        images = len(self.ids)
        return effects.Metric(np.bincount(self.image[counted & hit], minlength=images),
                              np.bincount(self.image[counted], minlength=images))

    def word_metrics(self, name, mask, hints=None):
        """{metric: Metric} of a condition on the words of `mask`. With `hints` (the strings of an assignment)
        also how often the recognizers read the hint string. Spotters count over all words, crops over the
        scorable ones."""
        table, metrics = self.tables[name], {}
        for spotter in SPOTTERS:
            for key in ("exact", "detected"):
                metrics["%s_%s" % (spotter, key)] = self.ratio(np.array([row["%s_%s" % (spotter, key)] for row in table]), mask)
        if self.conditions[name]["words"] is None:
            return metrics
        for reader in READERS:
            correct = np.array([bool(row.get(reader + "_correct")) for row in table])
            metrics[reader + "_correct"] = self.ratio(correct, mask & self.scorable)
        if hints is not None:
            entries = [word for row in self.rows for word in self.conditions[name]["words"][row["id"]]]
            for reader in READERS:
                hit = np.array([hint is not None and reads(word, reader, hint) for word, (_, hint) in zip(entries, hints)])
                metrics[reader + "_reads_hint"] = self.ratio(hit, mask & self.scorable)
        return metrics

    def condition_metrics(self, name):
        """Detection and end-to-end P, R, F1 of both spotters, without lexicon."""
        metrics = {}
        for spotter in SPOTTERS:
            scores = {"results": {"none": {"per_image": self.conditions[name]["outcomes"][spotter]["per_image"]}}}
            metrics.update(effects.spotting_metrics(scores, self.ids, spotter))
        return metrics

    def background_metrics(self, name):
        """{(reference, metric): Metric} outside and inside the text."""
        metrics = {}
        for reference, per_image in (self.conditions[name]["against"] or {}).items():
            metrics.update({(reference, key): metric for key, metric in background_metrics([per_image[i] for i in self.ids]).items()})
        return metrics


class PooledPsnr(effects.Metric):
    """PSNR in dB of the squared error pooled over the images (and over the images drawn in a replicate)."""

    def value(self, weights=None):
        if weights is None:
            weights = np.ones((1, len(self.numerator)))
            return float(self.value(weights)[0])
        return effects.psnr(super().value(weights))


def background_metrics(images):
    """As effects.background_rows: PSNR per image capped at 100 dB and averaged over the images that have the
    region; PSNR of the pooled error; mean LPIPS."""
    metrics = {}
    for region in ("out", "in"):
        error = np.array([v[region]["squared_error"] for v in images], dtype=np.float64)
        count = np.array([v[region]["values"] for v in images], dtype=np.float64)
        exists = count > 0
        single = np.minimum(effects.psnr(error / np.where(exists, count, 1)), effects.PSNR_CAP)
        metrics["psnr_%s_image_mean" % region] = effects.Metric(np.where(exists, single, 0), exists)
        metrics["psnr_%s_pooled" % region] = PooledPsnr(error, count)
    for key in ("lpips_out", "lpips_out_isolated", "lpips_in"):
        values = [v[key] for v in images]
        metrics[key] = effects.Metric([v or 0.0 for v in values], [v is not None for v in values], False)
    return metrics


# ---------------------------------------------------------------- tables with intervals

def finite(value):
    """JSON and CSV value: None for an undefined number, "inf" for exact equality of images."""
    value = float(value)
    return None if np.isnan(value) else "inf" if value == np.inf else "-inf" if value == -np.inf else value


def estimate(metric, weights):
    low, high, _ = effects.interval(metric.value(weights))
    return {"value": finite(metric.value()), "ci_low": finite(low), "ci_high": finite(high)}


def difference(a, b, weights):
    """a - b on the same drawn images."""
    with np.errstate(invalid="ignore"):
        point, draws = a.value() - b.value(), a.value(weights) - b.value(weights)
    low, high, undefined = effects.interval(draws)
    known = np.isfinite(low) and np.isfinite(high)
    return {"first": finite(a.value()), "second": finite(b.value()), "difference": finite(point), "ci_low": finite(low),
            "ci_high": finite(high), "interval_excludes_0": bool(low > 0 or high < 0) if known else None,
            "undefined_replicates": undefined}


def counts(metric):
    return {"hits": int(metric.numerator.sum()), "words": int(metric.denominator.sum())}


def scopes(words, hints):
    """[(group, size, mask, hints or None)]: every group whole and by size. The hint strings go only with the
    words that got a wrong one."""
    if hints is None:
        masks = {"all": np.ones(len(words.image), dtype=bool)}
    else:
        masks = group_masks([status for status, _ in hints], words.conditionable, words.image)
    return [(group, size, mask if size == "all sizes" else mask & (words.size == size),
             hints if group == "hinted_wrong_string" else None)
            for group, mask in masks.items() for size in ("all sizes",) + STRATA]


def summarize(words, pairs, replicates=effects.REPLICATES, seed=effects.SEED):
    """All tables, as lists of flat dicts."""
    weights = effects.bootstrap_weights(len(words.ids), replicates, seed)
    assignments = words.assignments()
    result = {"conditions": [], "words": [], "background": [], "differences": [],
              "hint_assignments": [{"hints_of": name, "conditions": shared} for name, shared, _ in assignments]}
    for name in words.tables:
        for key, metric in words.condition_metrics(name).items():
            result["conditions"].append({"condition": name, "metric": key, **estimate(metric, weights)})
        for (reference, key), metric in words.background_metrics(name).items():
            result["background"].append({"condition": name, "against": reference, "metric": key, **estimate(metric, weights)})
    for hints_of, _, hints in [("", [], None)] + assignments:
        for group, size, mask, strings in scopes(words, hints):
            for name in words.tables:
                for key, metric in words.word_metrics(name, mask, strings).items():
                    result["words"].append({"hints_of": hints_of, "group": group, "size": size, "condition": name,
                                            "metric": key, **counts(metric), **estimate(metric, weights)})

    def add(first, second, metrics, others, **where):
        for key in metrics:
            if key in others:
                against, metric = key if isinstance(key, tuple) else ("", key)
                label = {"first_condition": first, "second_condition": second, "hints_of": "", "group": "", "size": "", "against": against}
                result["differences"].append({**label, **where, "metric": metric, **difference(metrics[key], others[key], weights)})

    for first, second in pairs:
        add(first, second, words.condition_metrics(first), words.condition_metrics(second))
        add(first, second, words.background_metrics(first), words.background_metrics(second))
        own = [entry for entry in assignments if first in entry[1] or second in entry[1]]
        for hints_of, _, hints in [("", [], None)] + own:
            for group, size, mask, strings in scopes(words, hints):
                add(first, second, words.word_metrics(first, mask, strings), words.word_metrics(second, mask, strings),
                    hints_of=hints_of, group=group, size=size)
    return result
