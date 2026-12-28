"""Does the ground-truth sentence reach the image? Two COMPLETED runs of one tree and test set that differ only in it (CPU).

    TREE=<frozen tree> python compare_settings.py FOLDER_WITHOUT_SENTENCE FOLDER_WITH_SENTENCE

Every image of both folders is verified as in ../dit4sr_unit/compare_images.py, whose class Run is used unchanged.
Refused, with exit code 2: an incomplete or changed folder, another tree, other images, weights, code or environment,
settings that differ in more than the sentence, or a prompt that is not the sentence followed by the other prompt.
Last line: COMPARE_SETTINGS images=N changed=M ... ; exit code 0 only if every image whose prompt differs has other pixels
and every image whose prompt is the same has the same pixels. It says that the prompt has an effect, not that it helps.
(Order of images, or an interruption: ../dit4sr_unit/compare_images.py FOLDER --with OTHER_FOLDER.)
"""
import argparse
import os
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import hypir_common as common  # noqa: E402

from compare_images import Run, difference, refuse  # noqa: E402  ../dit4sr_unit

WORDING = {"name", "title", "sources", "notes"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("without", type=Path)
    parser.add_argument("given", type=Path)
    args = parser.parse_args()
    tree = Path(os.environ.get("TREE") or "/no_tree_given").resolve()
    if not (tree / "FROZEN_FILES.sha256").is_file():
        refuse("give the frozen tree that is checked: TREE=...")
    runs = [Run(folder.resolve()) for folder in (args.without, args.given)]
    for run in runs:
        run.require_tree(tree)
    first, second = (run.made_from for run in runs)
    apart = {key for key in set(first) | set(second) if first.get(key) != second.get(key)}
    if apart != {"setting", "prompt_list_sha256"} or set(runs[0].hashes) != set(runs[1].hashes):
        refuse("the runs do not differ in setting and prompts alone: %s" % sorted(apart))
    one, other = first["setting"], second["setting"]
    if {key for key in set(one) | set(other) if one.get(key) != other.get(key)} - WORDING != {"prompt"} or \
            dict(one["prompt"], ground_truth_sentence=True) != other["prompt"] or one["prompt"]["ground_truth_sentence"]:
        refuse("the settings differ in more than the sentence: %s, %s" % (one["name"], other["name"]))
    listed = []
    for made_from in (first, second):
        rows, sha256 = common.read_rows(tree / "prompts", made_from["setting"]["name"], made_from["test_set"])
        if sha256 != made_from["prompt_list_sha256"]:
            refuse("the run was made from another prompt list than the tree has")
        listed.append({row["id"]: row for row in rows[:made_from["images"]]})
    if any(set(rows) != set(runs[0].hashes) for rows in listed):
        refuse("the runs have other images than the prompt lists")
    wrong = changed = same_prompt = 0
    ratios = []
    for name in listed[0]:
        (image, record), (reference, second_record) = runs[0].read(name), runs[1].read(name)
        row = listed[1][name]
        if record["prompt"] != listed[0][name]["prompt"] or second_record["prompt"] != row["prompt"] or \
                row["prompt"] != " ".join(part for part in (row["sentence"], record["prompt"]) if part):
            refuse("%s: the prompts are not those of the lists, or differ in more than the sentence" % name)
        found = difference(image, reference)
        differs = found["pixels_that_differ"] > 0
        changed += differs
        same_prompt += not row["sentence"]
        wrong += differs != bool(row["sentence"])
        ratios.append(found["psnr"])
        print("%s: %d pixels differ, at most by %d, PSNR %.1f; %s" % (
            name, found["pixels_that_differ"], found["largest_difference"], found["psnr"], row["sentence"] or "no sentence"))
    print("COMPARE_SETTINGS images=%d changed=%d without_a_sentence=%d not_as_expected=%d median_psnr=%.1f" % (
        len(ratios), changed, same_prompt, wrong, statistics.median(ratios)))
    raise SystemExit(1 if wrong else 0)


if __name__ == "__main__":
    main()
