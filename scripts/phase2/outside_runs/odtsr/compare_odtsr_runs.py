"""Compares two COMPLETED runs of run_odtsr.py pixel by pixel (CPU; NumPy and Pillow).

    TREE=<frozen tree> python compare_odtsr_runs.py order    FOLDER OTHER_FOLDER
        one setting restored in two different orders: every image has to be identical
    TREE=<frozen tree> python compare_odtsr_runs.py settings FOLDER OTHER_FOLDER
        two settings on the same images: an image whose prompts differ has to differ, one with equal prompts to be identical

Refused, with exit code 2 (the rules of dit4sr_unit/compare_images.py, whose class Run is used): a run of any other tree
than TREE, a run without COMPLETE.json, files that do not agree with it, runs of different images; for `order`, runs made
from different things or restored in the same order; for `settings`, the same setting twice or any difference beyond
the setting and its prompts. Exit code 0: as expected for every image, otherwise 1.
Says that a prompt has an effect, not that the effect is a good one."""
import math
import os
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import odtsr_common as common  # noqa: E402
from compare_images import Run, difference, refuse  # noqa: E402  of dit4sr_unit


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ("order", "settings"):
        refuse("usage: compare_odtsr_runs.py order|settings FOLDER OTHER_FOLDER")
    tree = Path(os.environ.get("TREE") or "/no_tree_given").resolve()
    if not (tree / "FROZEN_FILES.sha256").is_file():
        refuse("give the frozen tree that is checked: TREE=...")
    kind, (one, other) = sys.argv[1], (Run(Path(folder).resolve()) for folder in sys.argv[2:])
    for run in (one, other):
        run.require_tree(tree)
    if one.folder == other.folder:
        refuse("the same folder twice")
    if set(one.hashes) != set(other.hashes):
        refuse("the two sides have different images: %s" % sorted(set(one.hashes) ^ set(other.hashes))[:4])
    apart = {key for key in set(one.made_from) | set(other.made_from) if one.made_from.get(key) != other.made_from.get(key)}
    if kind == "order" and apart:
        refuse("the runs were made from different things: %s" % ", ".join(sorted(apart)))
    if kind == "settings":
        first, second = one.made_from["setting"], other.made_from["setting"]
        apart_settings = {key for key in set(first) | set(second) if first.get(key) != second.get(key)}
        if apart != {"setting", "prompt_list_sha256"} or not {"name", "prompt"} <= apart_settings <= {"name", "title", "prompt", "sources", "notes"}:
            refuse("not two settings that differ in their prompt only: %s; %s" % (sorted(apart), sorted(apart_settings)))
    images = {name: (one.read(name), other.read(name)) for name in sorted(one.hashes)}
    orders = [sorted(images, key=lambda name: (images[name][side][1]["session"], images[name][side][1]["number_in_session"])) for side in (0, 1)]
    if kind == "order" and orders[0] == orders[1]:
        refuse("both runs restored the images in the same order")
    as_expected, ratios, prompts_apart = 0, [], 0
    for name, ((image, record), (second, second_record)) in images.items():
        found = difference(image, second)
        differs = record["prompt"] != second_record["prompt"]
        prompts_apart += differs
        as_expected += (found["pixels_that_differ"] > 0) == differs
        ratios.append(found["psnr"])
        print("%s: prompts %s, %d pixels differ, at most by %d, PSNR %.1f" % (
            name, "differ" if differs else "equal", found["pixels_that_differ"], found["largest_difference"], found["psnr"]))
    if kind == "settings" and not prompts_apart:
        refuse("no image has different prompts")
    print("COMPARE_ODTSR_RUNS %s images=%d prompts_that_differ=%d as_expected=%d identical=%d lowest_psnr=%.1f median_psnr=%.1f" % (
        kind, len(images), prompts_apart, as_expected, sum(map(math.isinf, ratios)), min(ratios), statistics.median(ratios)))
    raise SystemExit(0 if as_expected == len(images) else 1)


if __name__ == "__main__":
    main()
