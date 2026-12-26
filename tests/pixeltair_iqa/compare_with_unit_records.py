"""Acceptance check: do the scores of scripts/iqa/unit_iqa.py equal UniT's own records?

    python tests/pixeltair_iqa/compare_with_unit_records.py --scores OUT.csv --test-set realtext

Compares a score file of UniT's saved outputs with the "Full" column of the per-image records
(four decimals) and with the means in metric_reagg.csv, which are means of those four-decimal
values; ours are rounded the same way before averaging. Exits with 1 if a metric misses.
Standard library only; reads the UniT folders and writes nothing.
"""
import argparse
import csv
import math
import re
import sys
from decimal import Decimal
from pathlib import Path

RECORDS = Path("/work/DiT4SR/result_val/agentic_v2/headline_qwen3")
RUN = "hl3__agentctx"
METRICS = ("psnr", "ssim", "lpips", "dists", "niqe", "musiq", "maniqa", "clipiqa")
TOLERANCE = Decimal("0.001")
SHARE = 0.99


def read_record(path):
    """{metric: value of the Full column}, the first number of every table row."""
    rows = re.findall(r"^(\w+)\s*\|\s*(-?[\d.]+)\s*\|", path.read_text(), re.MULTILINE)
    return {name.lower(): float(value) for name, value in rows}


def read_scores(path):
    """({id: row of texts}, mean row), after checking the file against itself."""
    with open(path, newline="") as file:
        *rows, mean = csv.DictReader(file)
    if mean["id"] != "mean":
        sys.exit(f"{path}: the last row is not the mean")
    scores = {row["id"]: row for row in rows}
    if len(scores) != len(rows):
        sys.exit(f"{path} names an image more than once")
    for metric in METRICS:  # as unit_iqa.py computes it; the file has every digit of the floats
        if float(mean[metric]) != math.fsum(float(row[metric]) for row in rows) / len(rows):
            sys.exit(f"{path}: the mean row is not the mean of the images: {metric}")
    return scores, mean


def unit_mean(values):
    """The mean as reaggregate_img_metrics.py:59-81 computes and writes it.

    A plain running sum, because the sixth decimal can depend on how the floats are added
    (the built-in sum compensates rounding errors since Python 3.12).
    """
    total = 0.0
    for value in values:
        total += value
    return f"{total / len(values):.6f}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--test-set", required=True, choices=["realtext", "satext_lv2"])
    args = parser.parse_args(argv)

    scores, mean = read_scores(args.scores)
    folder = RECORDS / args.test_set / RUN / "final_img_metric"
    # in the order of the sorted file names, in which UniT adds the values up
    records = {Path(name).stem: read_record(folder / name)
               for name in sorted(path.name for path in folder.glob("*.txt"))}
    if set(scores) != set(records):
        sys.exit("the scores and the records name different images")
    with open(RECORDS / "metric_reagg.csv", newline="") as file:
        wanted = (args.test_set, RUN, "Full")
        recorded_mean = {row["metric"].lower(): row["mean"] for row in csv.DictReader(file)
                         if (row["dataset"], row["run"], row["column"]) == wanted}

    print(f"{args.test_set}: {len(scores)} images")
    print("metric   record mean  tool, rounded   means  tool, unrounded"
          "  share within 0.001  largest difference (image)")
    passed = True
    for metric in METRICS:
        # Exact: the digits of the score file minus the four decimals of the record (str gives
        # those back). The tool's value is not rounded here, that would hide up to 0.00005.
        difference = {i: abs(Decimal(scores[i][metric]) - Decimal(str(records[i][metric])))
                      for i in records}
        share = sum(d <= TOLERANCE for d in difference.values()) / len(difference)
        worst = max(difference, key=difference.get)
        theirs = recorded_mean[metric]
        if unit_mean([record[metric] for record in records.values()]) != theirs:
            sys.exit(f"metric_reagg.csv is not the mean of the records: {metric}")
        ours = unit_mean([float(f"{float(scores[i][metric]):.4f}") for i in records])
        equal = ours == theirs
        passed &= equal and share >= SHARE
        print(f"{metric:8} {theirs:>11} {ours:>14}  {'equal' if equal else 'DIFFER':>6}"
              f"  {float(mean[metric]):15.6f}"
              f"  {share:18.2%}  {difference[worst]:18.6f} ({worst})")
    print("PASSED" if passed else "FAILED")
    sys.exit(not passed)


if __name__ == "__main__":
    main()
