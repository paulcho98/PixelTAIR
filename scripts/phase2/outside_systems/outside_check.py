"""Only the check of image folders of the registry; writes no result (CPU).

    python outside_check.py [--row ROW ...] [--test-set SET ...]        default: every row and test set

Prints one line per folder; exit code 4 if any folder would be refused. The scoring makes the same check again.
"""
import sys

sys.dont_write_bytecode = True  # before anything is imported
import outside_setup as setup  # isort: skip  first: folders and paths

import argparse

import outside_images
import startup  # p1
from outside_setup import study
from study import layout


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("--row", nargs="+", choices=list(setup.REGISTRY), default=list(setup.REGISTRY))
    parser.add_argument("--test-set", nargs="+", choices=list(study.TEST_SETS), default=list(study.TEST_SETS))
    args = parser.parse_args()
    startup.no_card()
    refused = 0
    for test_set in args.test_set:
        scope = study.Scope(test_set)
        for row in args.row:
            entry = setup.REGISTRY[row]
            if test_set not in entry["images"]:
                print("%-42s %-11s no images registered" % (row, test_set), flush=True)
                continue
            report = outside_images.check(entry, scope)
            refused += bool(report["problems"])
            print("%-42s %-11s %s: %s of %d images, %s 512x512 RGB, side files %s, names %s, files %s %s" % (
                row, test_set, "REFUSED" if report["problems"] else "accepted", report.get("found_images", 0),
                report["expected_images"], report["format"], report["side_files"] or "none",
                report.get("names_sha256", "-")[:12], report.get("files_sha256", "-")[:12], "; ".join(report["problems"])), flush=True)
    return 4 if refused else 0


if __name__ == "__main__":
    layout.finish("OUTSIDE_SYSTEMS_CHECK", main)
