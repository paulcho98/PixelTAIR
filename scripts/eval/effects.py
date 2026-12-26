"""Effects, cell values, comparison with C0 and shuffled-string check, with paired image
bootstraps (CPU). Started by run_eval.py as the last stage.

Every metric is a ratio of two sums over images (precision = TP / detections, F1 = 2 TP /
(detections + ground truth), accuracy = correct / words, CER = edits / characters, pooled MSE
= squared error / values, capped PSNR and LPIPS = plain mean over the images where the region
exists). A bootstrap replicate draws images with replacement and recomputes the ratios for all
cells on the same draw, so every difference is paired. Intervals are 2.5 and 97.5 percentiles.

Only files written by this invocation are accepted, and each is checked field by field against
the manifest before anything is aggregated. A production report needs all stages and both
spotters. A smoke report uses the stages that ran and is always marked INCOMPLETE.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path

import numpy as np

import background
import crops
import evalcommon as common

SEED = 20261223
REPLICATES = 10000
PSNR_CAP = 100.0
STAGES = ("score", "crops", "background")  # the stages whose results are read here
REPORTS = ("effects.csv", "cells.csv", "background.csv", "shuffle.csv", "effects.md")
BACKGROUND_NOTE = """Each row compares a cell directly with C0 (no row is a difference of two
similarities), with the same paired image bootstrap. For C1 and C2 these rows are the text
effect on the image. "in" is the union of the ground-truth polygons, "out" the rest.
psnr_*_capped100: mean over images of the PSNR, set to 100 dB for identical regions and
clipped at 100 dB otherwise; `identical` and `clipped` count those images, `no_region` those
without a pixel in the region, which are left out. psnr_*_pooled: PSNR of the squared error
pooled over all images, which has no cap and is the sensitivity check; its interval is that of
the pooled MSE with transformed endpoints, "inf" meaning exact equality.
lpips_in and lpips_out are regional averages of one LPIPS map whose receptive field crosses the
region border, so lpips_out also reacts to changes that are confined to the text;
lpips_out_isolated replaces the text region by C0 first and reacts to outside changes only.
"""


class Metric:
    """Per-image numerator and denominator; `empty` is the value of 0/0."""

    def __init__(self, numerator, denominator, higher_is_better=True, empty=np.nan):
        self.numerator = np.asarray(numerator, dtype=np.float64)
        self.denominator = np.asarray(denominator, dtype=np.float64)
        self.higher_is_better = higher_is_better
        self.empty = empty

    def value(self, weights=None):
        """Point value, or one value per row of `weights` (replicates x images)."""
        if weights is None:
            weights = np.ones((1, len(self.numerator)))
            return float(self.value(weights)[0])
        top, bottom = weights @ self.numerator, weights @ self.denominator
        return np.where(bottom > 0, top / np.where(bottom > 0, bottom, 1), self.empty)


def bootstrap_weights(images, replicates=REPLICATES, seed=SEED):
    """How often each image is drawn, per replicate."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(images, np.full(images, 1 / images), size=replicates).astype(np.float64)


def interval(values):
    """95% percentile interval and the share of undefined replicates."""
    defined = values[np.isfinite(values)]
    undefined = 1 - len(defined) / len(values)
    if not len(defined):
        return np.nan, np.nan, undefined
    low, high = np.percentile(defined, [2.5, 97.5])
    return float(low), float(high), undefined


# ---------------------------------------------------------------- loading

def is_count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def check_scores(result, experiment, path):
    """Both lexicon modes, every image, and counts that fit the manifest and each other."""
    if set(result["results"]) != {"none", "full"}:
        raise ValueError("%s: modes %s, expected none and full" % (path, sorted(result["results"])))
    for mode, value in result["results"].items():
        common.require_same_ids(experiment.ids, value["per_image"], "manifest", "%s (%s)" % (path, mode))
        for row in experiment.rows:
            counts, where = value["per_image"][row["id"]], "%s: %s, %s" % (path, mode, row["id"])
            if set(counts) != {"gt", "det", "tp_det", "tp_e2e"} or not all(map(is_count, counts.values())):
                raise ValueError("%s: bad counts %s" % (where, counts))
            if counts["gt"] != len(row["instances"]):
                raise ValueError("%s: %d ground-truth instances, the manifest has %d" % (
                    where, counts["gt"], len(row["instances"])))
            if not counts["tp_e2e"] <= counts["tp_det"] <= min(counts["gt"], counts["det"]):
                raise ValueError("%s: impossible counts %s" % (where, counts))


def check_crops(result, experiment, path):
    """Exactly the scored instances of the manifest, with everything derived from the reading
    recomputed: index, reference, size bin, correctness, edits and length."""
    common.require_same_ids(experiment.ids, result["per_image"], "manifest", str(path))
    readings = {}
    for image_id in experiment.ids:
        readings[image_id] = [item.get("reading") for item in result["per_image"][image_id]]
        if not all(isinstance(reading, str) for reading in readings[image_id]):
            raise ValueError("%s: %s has an entry without a reading" % (path, image_id))
    selected, _ = crops.select_instances(experiment.rows)
    expected = crops.cell_items(experiment.rows, selected, readings)
    for image_id in experiment.ids:
        if result["per_image"][image_id] != expected[image_id]:
            raise ValueError("%s: entries of %s are not those of the manifest" % (path, image_id))


def check_background(result, experiment, path, region_values):
    """Both regions with their exact size, and LPIPS wherever the region exists."""
    common.require_same_ids(experiment.ids, result["per_image"], "manifest", str(path))
    missing = result["lpips_missing"]
    if missing and not experiment.smoke:
        raise ValueError("%s has no LPIPS: %s" % (path, missing))
    lpips = {} if missing else {"lpips_in": "in", "lpips_out": "out", "lpips_out_isolated": "out"}
    for image_id, value in result["per_image"].items():
        where = "%s: %s" % (path, image_id)
        if set(value) != {"in", "out"} | set(lpips):
            raise ValueError("%s has the fields %s" % (where, sorted(value)))
        for region in ("in", "out"):
            error = value[region]
            if set(error) != {"squared_error", "values"} or not all(map(is_count, error.values())):
                raise ValueError("%s: bad %s region %s" % (where, region, error))
            if error["values"] != region_values[image_id][region]:
                raise ValueError("%s: %s region has %d values, the manifest gives %d" % (
                    where, region, error["values"], region_values[image_id][region]))
        for key, region in lpips.items():
            exists = value[region]["values"] > 0
            number = isinstance(value[key], float) and math.isfinite(value[key])
            if number != exists or (not exists and value[key] is not None):
                raise ValueError("%s: %s is %r" % (where, key, value[key]))


def spotting_metrics(scores, ids, spotter):
    metrics = {}
    for mode, result in scores["results"].items():
        counts = {k: np.array([result["per_image"][i][k] for i in ids], dtype=np.float64)
                  for k in ("gt", "det", "tp_det", "tp_e2e")}
        for task, key in (("det", "tp_det"), ("e2e_" + mode, "tp_e2e")):
            if task == "det" and mode != "none":
                continue  # detection does not depend on the lexicon
            for name, top, bottom in (
                ("P", counts[key], counts["det"]),
                ("R", counts[key], counts["gt"]),
                ("F1", 2 * counts[key], counts["det"] + counts["gt"]),
            ):
                metrics["%s_%s_%s" % (spotter, task, name)] = Metric(top, bottom, empty=0.0)
    return metrics


def crop_metrics(result, ids):
    metrics = {}
    for label in ("all",) + common.SIZE_BINS:
        chosen = [[w for w in result["per_image"][i] if label in ("all", w["bin"])] for i in ids]
        words, characters = [len(c) for c in chosen], [sum(w["length"] for w in c) for c in chosen]
        metrics["crop_acc_" + label] = Metric([sum(w["correct"] for w in c) for c in chosen], words)
        metrics["crop_cer_" + label] = Metric([sum(w["edits"] for w in c) for c in chosen], characters, False)
    return metrics


def psnr(mse):
    """Of a number or an array; infinite for identical images."""
    with np.errstate(divide="ignore"):
        return 10 * np.log10(255.0 ** 2 / np.asarray(mse, dtype=np.float64))


def background_rows(cell, comparison, ids, weights):
    """Direct comparison of one cell with C0."""
    images = [comparison["per_image"][i] for i in ids]
    rows = []

    def add(name, better, point, bounds, exists, identical="", clipped=""):
        low, high, undefined = bounds
        rows.append({"comparison": "%s vs C0" % cell, "metric": name, "better": better, "value": point,
                     "ci_low": low, "ci_high": high, "images": int(exists.sum()), "no_region": int((~exists).sum()),
                     "identical": identical, "clipped": clipped, "undefined_replicates": undefined})

    for region in ("in", "out"):
        error = np.array([v[region]["squared_error"] for v in images], dtype=np.float64)
        count = np.array([v[region]["values"] for v in images], dtype=np.float64)
        exists = count > 0
        single = psnr(error / np.where(exists, count, 1))
        identical = int((exists & (error == 0)).sum())
        capped = Metric(np.where(exists, np.minimum(single, PSNR_CAP), 0), exists)
        add("psnr_%s_capped100" % region, "higher", capped.value(), interval(capped.value(weights)), exists,
            identical, int((exists & (error > 0) & (single > PSNR_CAP)).sum()))
        pooled = Metric(error, count, False)
        low, high, undefined = interval(pooled.value(weights))
        add("psnr_%s_pooled" % region, "higher", float(psnr(pooled.value())),
            (float(psnr(high)), float(psnr(low)), undefined), exists, identical)
    for key in ("lpips_in", "lpips_out", "lpips_out_isolated"):
        if key in images[0]:
            values = [v[key] for v in images]
            exists = np.array([v is not None for v in values])
            metric = Metric([v or 0.0 for v in values], exists, False)
            add(key, "lower", metric.value(), interval(metric.value(weights)), exists)
    return rows


# ---------------------------------------------------------------- tables

def cell_rows(cells, weights):
    rows = []
    for cell, metrics in cells.items():
        for name, metric in metrics.items():
            low, high, undefined = interval(metric.value(weights))
            rows.append({"cell": cell, "metric": name, "value": metric.value(), "ci_low": low, "ci_high": high,
                         "images": int((metric.denominator > 0).sum()), "denominator": int(metric.denominator.sum()),
                         "undefined_replicates": undefined})
    return rows


def effect_rows(cells, weights, effects=common.EFFECTS):
    """`images` have a non-zero denominator in at least one of the two cells; the denominators
    are the sums of words, characters, detections, ... behind the two values."""
    rows = []
    for effect, treated, reference in effects:
        if treated not in cells or reference not in cells:
            continue
        for name in cells[treated]:
            a, b = cells[treated][name], cells[reference].get(name)
            if b is None:
                raise ValueError("%s has no %s" % (reference, name))
            low, high, undefined = interval(a.value(weights) - b.value(weights))
            defined = math.isfinite(low) and math.isfinite(high)
            rows.append({
                "effect": effect, "contrast": "%s-%s" % (treated, reference), "metric": name,
                "better": "higher" if a.higher_is_better else "lower",
                "treated": a.value(), "reference": b.value(), "difference": a.value() - b.value(),
                "ci_low": low, "ci_high": high,
                "ci_excludes_0": bool(low > 0 or high < 0) if defined else "undefined",
                "images": int(((a.denominator > 0) | (b.denominator > 0)).sum()),
                "treated_denominator": int(a.denominator.sum()), "reference_denominator": int(b.denominator.sum()),
                "undefined_replicates": undefined,
            })
    return rows


def shuffle_rows(experiment, shuffled, bound, replicates=REPLICATES, seed=SEED):
    """Boxes of C5 that were given another string than their own (after normalization):
    how often the reading is the given (wrong) string or the true one, in C5 and in C4.
    The given strings are those preflight.py verified in this invocation, by image and
    instance index. Both strings must be non-empty after normalization: boxes with such a true
    string are not in the crop results at all, boxes given such a string are skipped here."""
    per_image, given_empty = [], 0
    common.require_same_ids(experiment.ids, experiment.given, "manifest", "strings given in C5")
    for row in experiment.rows:
        given = experiment.given[row["id"]]
        items, others = shuffled["per_image"][row["id"]], bound["per_image"][row["id"]]
        if len(given) != len(row["instances"]) or [i["index"] for i in items] != [i["index"] for i in others]:
            raise ValueError("%s: C4, C5 and the given strings are not aligned" % row["id"])
        counts = np.zeros(5)
        for item, other in zip(items, others):
            if given[item["index"]] is None:
                continue
            wrong = common.normalize_text(given[item["index"]])
            true = common.normalize_text(row["instances"][item["index"]]["text"])
            if wrong == true:
                continue
            if not wrong:
                given_empty += 1
                continue
            readings = [common.normalize_text(x["reading"]) for x in (item, other)]
            counts += [1, readings[0] == wrong, readings[0] == true, readings[1] == wrong, readings[1] == true]
        if counts[0]:
            per_image.append(counts)
    summary = {"images": len(per_image), "boxes": int(sum(c[0] for c in per_image)),
               "boxes_given_unscorable_string": given_empty}
    if not per_image:
        return [], summary
    data = np.array(per_image)
    weights = bootstrap_weights(len(data), replicates, seed)
    rows = []
    for name, c5, c4 in (("reads the shuffled-in string", 1, 3), ("reads the true string", 2, 4)):
        a, b = Metric(data[:, c5], data[:, 0]), Metric(data[:, c4], data[:, 0])
        for label, point, draws in (
            ("C5", a.value(), a.value(weights)),
            ("C4", b.value(), b.value(weights)),
            ("C5-C4", a.value() - b.value(), a.value(weights) - b.value(weights)),
        ):
            low, high, _ = interval(draws)
            rows.append({"outcome": name, "cell": label, "rate": point, "ci_low": low, "ci_high": high})
    return rows, summary


def to_csv(rows):
    out = io.StringIO()
    if rows:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return out.getvalue()


def to_markdown(rows):
    if not rows:
        return "(no rows)\n"

    def show(value):
        if isinstance(value, float):
            return "undefined" if math.isnan(value) else "%.4f" % value
        return str(value)

    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    lines += ["| " + " | ".join(show(v) for v in row.values()) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def header(experiment, replicates):
    run, data = experiment.run, experiment.data
    level = "" if experiment.level is None else ", level %d" % experiment.level
    kind = {key: "released" if data[key]["released"] else "NOT THE RELEASED ONE" for key in ("weights", "base_model")}
    return ["**WARNING: %s**\n" % warning for warning in common.provenance_warnings(data)] + [
        "Dataset: %s%s, %d images\n" % (experiment.dataset, level, len(experiment.rows)),
        "Weights: %s (%s, %s)\n" % (run["weights_sha256"], kind["weights"], run["weights"]),
        "Base model: %s (%s, %s)\n" % (run["base_model_sha256"], kind["base_model"], run["base_model"]),
        "Manifest: %s (%s)\n" % (data["manifest_sha256"], data["manifest"]),
        "Runner code: %s, seed %d\n" % (run["code_sha256"], run["seed"]),
        "Evaluation code: %s, run %s\n" % (data["harness_code"], experiment.run_id),
        "%d bootstrap replicates over images, seed %d, 95%% percentile intervals.\n" % (replicates, SEED),
    ]


def report(experiment, folder, cells, stages=STAGES, spotters=common.SPOTTERS, replicates=REPLICATES):
    """Read and check the results of `stages`, then write all tables."""
    folder, incomplete = Path(folder), []
    if experiment.external:
        raise ValueError("effects need predictions of the oracle runner")
    incomplete += ["no %s stage" % stage for stage in STAGES if stage not in stages]
    incomplete += ["no %s" % spotter for spotter in common.SPOTTERS if spotter not in spotters]
    if incomplete and not experiment.smoke:
        raise ValueError("a production report needs all results: %s" % ", ".join(incomplete))
    left = [name for name in REPORTS if (folder / name).exists()]
    if left:
        raise FileExistsError("%s already holds %s" % (folder, ", ".join(left)))

    ids, weights = experiment.ids, bootstrap_weights(len(experiment.ids), replicates)
    metrics, readings, direct, information = {}, {}, [], {}

    def load(name, stage, cell, spotter=None):
        path = folder / name / (cell + ".json")
        result = common.read_artifact(path, experiment.run_id, stage, cell, spotter)
        information.setdefault(name, []).append(result["information"])
        return result, path

    region_values = {}
    if "background" in stages:
        for row in experiment.rows:
            mask = background.text_mask([instance["polygon"] for instance in row["instances"]])
            region_values[row["id"]] = {"in": 3 * int(mask.sum()), "out": 3 * int((~mask).sum())}
    for cell in cells:
        metrics[cell] = {}
        if "score" in stages:
            for spotter in spotters:
                result, path = load("scores/" + spotter, "score", cell, spotter)
                check_scores(result, experiment, path)
                metrics[cell].update(spotting_metrics(result, ids, spotter))
        if "crops" in stages:
            readings[cell], path = load("crops", "crops", cell)
            check_crops(readings[cell], experiment, path)
            metrics[cell].update(crop_metrics(readings[cell], ids))
        if "background" in stages and cell != "C0":
            result, path = load("background", "background", cell)
            check_background(result, experiment, path, region_values)
            direct += background_rows(cell, result, ids, weights)
            if result["lpips_missing"]:
                incomplete.append("%s without LPIPS (%s)" % (cell, result["lpips_missing"]))

    status = "INCOMPLETE" if experiment.smoke else "complete"
    tables = {"effects": effect_rows(metrics, weights), "cells": cell_rows(metrics, weights), "background": direct}
    parts = ["# Effects\n"]
    if experiment.smoke:
        parts.append("**INCOMPLETE: smoke run%s**\n" % "".join("; " + reason for reason in incomplete))
    parts += header(experiment, replicates)
    if experiment.dataset == "realtext" and "testr" in spotters:
        parts.append("testr_e2e_full uses the October lexicon (808 words), like ABCNet v2; earlier TESTR Full "
                     "scores on Real-Text used the July one (943 words) and are not comparable.\n")
    notes = ["not computed (cells not requested): %s (%s-%s)" % e for e in common.EFFECTS if not {e[1], e[2]} <= set(cells)]
    if notes:
        parts.append("\n".join("- " + note for note in notes) + "\n")
    parts += [to_markdown(tables["effects"]), "# Comparison with C0\n", BACKGROUND_NOTE, to_markdown(direct),
              "# Cells\n", to_markdown(tables["cells"])]
    if common.SHUFFLED_CELL in readings and "C4" in readings:
        tables["shuffle"], summary = shuffle_rows(experiment, readings[common.SHUFFLED_CELL], readings["C4"], replicates)
        parts += ["# Shuffled strings (C5) against C4\n",
                  "%(images)d shuffled images, %(boxes)d boxes given another string; "
                  "%(boxes_given_unscorable_string)d more boxes skipped (given string empty after normalization).\n" % summary,
                  to_markdown(tables["shuffle"])]
    parts.append("# Versions and hashes (information only)\n")
    for name, found in information.items():
        for value in {json.dumps(v, sort_keys=True): v for v in found}.values():
            parts.append("%s\n\n%s\n" % (name, "\n".join("- %s: %s" % pair for pair in value.items())))
    for name, rows in tables.items():
        common.write_text(folder / (name + ".csv"), to_csv([dict(row, status=status) for row in rows]))
    common.write_text(folder / "effects.md", "\n".join(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--output", required=True, help="output folder of run_eval.py")
    parser.add_argument("--cells", nargs="+", choices=common.CELLS, required=True)
    parser.add_argument("--stages", nargs="+", choices=STAGES, required=True)
    parser.add_argument("--spotters", nargs="+", choices=common.SPOTTERS, required=True)
    args = parser.parse_args()
    report(common.Experiment(args.experiment, args.run_id), args.output, args.cells, args.stages, args.spotters)
    print("wrote %s" % (Path(args.output) / "effects.md"))


if __name__ == "__main__":
    main()
