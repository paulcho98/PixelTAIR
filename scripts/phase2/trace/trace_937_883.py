"""Where 937 words read by the native reader become 883 words read by TESTR (CPU, finished Phase-1 files only).

    cd ScaleSR-p2; export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 TMPDIR=...
    nice -n 19 SCALESR_PYTHON scripts/phase2/trace/trace_937_883.py --output FOLDER

Run read_fixed_crops.py with the same --output before: it makes the PARSeq readings of the output that Phase 1 did not save.
Writes FOLDER/words.csv (one row per ground-truth word of Real-Text), summary.md and run.json. Stops, before
anything is written, unless 937, 883, 837 / 1,037, the 1,407 given words and the score files are reproduced.

Every "read" and "detected" comes from the official scorer through Phase-1 code: the spotters through
ves_audit/official_matching.py (which compares with the score file image by image) and the native reader through
native_reader/score_localized.py. Both need a spotter's python, so this file starts itself again as a worker
(--worker) for the former, and score_localized.py for the latter.
"""
import sys

sys.dont_write_bytecode = True  # before anything of Phase 1 is imported

import argparse
import csv
import hashlib
import json
import os
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

PHASE1 = Path("/work/ScaleSR-p1")
RUNS = Path("/work/pixeltair_runs")
READER = RUNS / "phase1/native_reader"
READING = READER / "reading/no_text_ocr_loss"
READER_SCORE = READER / "scores/native_no_text_ocr_loss"
HARD = READER / "hard_strings/native_no_text_ocr_loss"
MANIFEST = RUNS / "manifests/realtext.jsonl"
# name: (evaluation folder, cell on disk)
EVALUATIONS = {
    "preview": (RUNS / "trained_scores/no_text_ocr_loss/step-5000/eval/realtext", "C0"),
    "output": (HARD / "eval", "C4"),
}
SPOTTER_PYTHON = {
    "testr": "/envs/conda/TESTR_tair/bin/python",
    "abcnetv2": "/envs/conda/abcnet_tair/bin/python",
}
GRID = (16, 16)
SIZES = ("below 16", "16-24", "24-32", "32-48", "48 and above")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def folder_sha256(folder):
    """One digest over the names and contents of the JSON files of a folder."""
    lines = ["%s %s\n" % (sha256(path), path.name) for path in sorted(Path(folder).glob("*.json"))]
    return {"path": str(folder), "json_files": len(lines), "sha256_of_names_and_contents": hashlib.sha256("".join(lines).encode()).hexdigest()}


def phase1_modules():
    """{file: sha256} of every Phase-1 file imported by this process."""
    files = {str(Path(m.__file__).resolve()) for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
    return {name: sha256(name) for name in sorted(files) if name.startswith(str(PHASE1) + "/")}


def fixed_crops(folder, rows):
    """({view: {(id, index): reading of the harness's fixed-crop score}}, validation): the output as read by
    read_fixed_crops.py on the CPU, and the preview as Phase 1 saved it."""
    names = [Path(folder) / ("parseq_fixed_crops_%s.json" % name) for name in ("output", "validation")]
    require(all(name.is_file() for name in names), "run read_fixed_crops.py --output %s first" % folder)
    made, validation = (json.loads(name.read_text()) for name in names)
    require(made["validation_sha256"] == sha256(names[1]) and made["script_sha256"] == sha256(Path(__file__).parent / "read_fixed_crops.py")
            and made["experiment_sha256"] == sha256(EVALUATIONS["output"][0] / "experiment.json")
            and validation["different_readings"] <= validation["limit_of_different_readings"], "the fixed-crop readings are stale or not validated")
    evaluation, cell = EVALUATIONS["preview"]
    views = {"preview": json.loads((evaluation / "crops" / (cell + ".json")).read_text())["per_image"], "output": made["per_image"]}
    wanted = {(row["id"], k): item["text"] for row in rows for k, item in enumerate(row["instances"])}
    views = {view: {(name, item["index"]): item for name, items in per_image.items() for item in items} for view, per_image in views.items()}
    for view, found in views.items():
        require({key: item["text"] for key, item in found.items()} == wanted, "the fixed-crop readings of the %s have other words" % view)
    return views, validation


def require(condition, message):
    if not condition:
        raise SystemExit("STOPPED, nothing written: " + message)


# ---------------------------------------------------------------- worker, in the python of a spotter


def worker(spotter, target):
    sys.path.insert(0, str(PHASE1 / "scripts/phase1/ves_audit"))
    import official_matching as matching

    matching.SPOTTER = spotter  # as osediff_eval/official_words.py of Phase 1 does
    result = {}
    for name, (folder, cell) in EVALUATIONS.items():
        rows, found, official = matching.evaluated_instances(folder, cell)  # raises unless equal to the score file
        result[name] = {
            "rows": [[row["id"], row["instances"]] for row in rows],
            "words": {row["id"]: [found[row["id"], k] for k in range(len(row["instances"]))] for row in rows},
            "totals": official["totals"],
        }
    Path(target).write_text(json.dumps({"evaluations": result, "phase1": phase1_modules()}))


def spotter_environment():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME") and not k.startswith("EVAL_")}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4")
    return env


def call(command, work):
    done = subprocess.run([str(part) for part in command], cwd=work, env=spotter_environment(), capture_output=True, text=True)
    require(done.returncode == 0, "%s failed:\n%s\n%s" % (command[1], done.stdout[-1500:], done.stderr[-4000:]))


# ---------------------------------------------------------------- the reader's words


def fates(words, conditioning, eligible_text, polygon_cells):
    """What choose_words of native_reader/predicted_manifest.py did with each word: (fate, number among the given).

    A repeated word (same string and polygon) carries the number of its first copy.
    """
    result, first, given = [], {}, 0
    for word in words:
        if word["polygon"] is None:
            result.append(("no region", None))
            continue
        key = word["text"], tuple(map(tuple, word["polygon"]))
        if key in first:
            result.append(("repeated", first[key]))
            continue
        if not eligible_text(word["text"]) or not polygon_cells(word["polygon"], GRID, conditioning["dilate"]).any():
            fate = "not eligible", None
        elif given == conditioning["max_instances"]:
            fate = "over the 32-word limit", None
        else:
            fate, given = ("given", given), given + 1
        first[key] = fate[1]
        result.append(fate)
    return result


NO_WORD_HERE = "not output (the answer has no word at this place)"
RESERVED = "a given word is at this place, reserved for another ground-truth word"


def candidates(instances, words, pairs, status, same, mask):
    """Per ground-truth word: (index of the reader word that stands for it or None, how it was found, reserved word or None).

    A reader word that is the exact official pair of a ground-truth word, or was selected as the right string of one, is
    reserved: it is no candidate for another word. The third value is the reserved word that covers this place most.
    """
    truth = [mask(item["polygon"]) for item in instances]
    regions = [None if word["polygon"] is None else mask(word["polygon"]) for word in words]
    exact = {t: d for t, d, right in pairs if right}
    paired = {t: d for t, d, right in pairs if not right}
    taken = set(exact.values())
    found = {t: (d, "read and in place") for t, d in exact.items()}

    def shared_part(t, d):
        if regions[d] is None:
            return 0.0
        smaller = min(truth[t].sum(), regions[d].sum())
        return float((truth[t] & regions[d]).sum() / smaller) if smaller else 0.0

    def best(t, allowed, least):
        parts = [(shared_part(t, d), -d) for d in allowed]
        parts = [part for part in parts if part[0] >= least]
        return -max(parts)[1] if parts else None

    waiting = [t for t in range(len(instances)) if t not in found]
    right = {t: [d for d, word in enumerate(words) if same(instances[t]["text"], word["text"])] for t in waiting}
    for least, name in ((0.5, "right string at the place, not matched"), (0.0, "right string elsewhere")):
        for t in waiting:
            if t in found or (least == 0.0 and place(t, paired, words, taken, best) is not None):
                continue
            d = best(t, [d for d in right[t] if d not in taken], least)
            if d is not None:
                found[t] = d, name
                taken.add(d)
    reserved = {t: best(t, sorted(taken), 0.5) for t in waiting}
    for t in waiting:
        if t not in found:
            d = place(t, paired, words, taken, best)
            if d is not None:
                found[t] = d, "other string at the place"
            elif status != "parsed":
                found[t] = None, "answer " + status
            else:
                found[t] = None, NO_WORD_HERE if reserved[t] is None else RESERVED
    return [(*found[t], reserved.get(t) if found[t][0] != reserved.get(t) else None) for t in range(len(instances))]


def place(t, paired, words, taken, best):
    """A reader word with another string at the place: the official pair, else the largest shared part."""
    if t in paired and paired[t] not in taken:
        return paired[t]
    return best(t, [d for d in range(len(words)) if d not in taken], 0.5)


# ---------------------------------------------------------------- tables


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(v) for v in row) + " |" for row in rows])


def number(rows, **wanted):
    return sum(all(row[key] == value for key, value in wanted.items()) for row in rows)


def by_group(rows, key, groups, columns, total="total"):
    """One line per group and a total line; columns are (title, condition)."""
    parts = [(name, [r for r in rows if r[key] == name]) for name in groups]
    require(sum(len(part) for _, part in parts) == len(rows), "a table does not cover its words: " + key)
    return [[name, *(sum(map(test, part)) for _, test in columns)] for name, part in [*parts, (total, rows)]]


NOT_GIVEN = ("no region", "repeated", "not eligible", "over the 32-word limit")
CLASS_C = "(c) not read by TESTR; given, box binds the wrong cells"
CLASS_D_READABLE = "(d) given, localized, not read by TESTR; fixed crop correct: spotter miss"
CLASS_D_WRONG = "(d) given, localized, not read by TESTR; fixed crop wrong: restoration loss"
CLASS_E = "(e) read by TESTR, whatever was given"
NOT_READ = "(b) not read by TESTR; no given candidate: "
CLASS_D = (CLASS_D_READABLE, CLASS_D_WRONG)
NO_WORD = (NO_WORD_HERE, RESERVED, "answer unparseable", "answer unfinished")


def outcome(row):
    """The one class of a word in the output: (e) first, then (b), (c), (d)."""
    if row["output_testr_exact"]:
        return CLASS_E
    if not row["given"]:
        return NOT_READ + row["not_given_reason"]
    if row["mislocalized"]:
        return CLASS_C
    return CLASS_D_READABLE if row["output_parseq_fixed_crop_correct"] else CLASS_D_WRONG


def letters(text):
    """normalize_text of scripts/eval/evalcommon.py, the rule of the fixed-crop score: letters and digits only."""
    return "".join(c for c in (text or "").lower() if c.isascii() and c.isalnum())


EVIDENCE = ("ABCNet v2 reads it exactly (TESTR does not)", "neither is exact, a spotter has the letters and digits right (only punctuation differs)",
            "neither has even the letters and digits right")


def evidence(row):
    """What the two spotters say about a word that TESTR does not read exactly in the output."""
    truth = letters(row["ground_truth"])
    if row["output_abcnetv2_exact"]:
        return EVIDENCE[0]
    if truth and truth in (letters(row["output_testr_read"]), letters(row["output_abcnetv2_read"])):
        return EVIDENCE[1]
    return EVIDENCE[2]


def outside_status(row):
    if row["given"]:
        return "given, " + row["candidate_found_as"]
    if row["candidate_text"] is not None:
        return "not given (%s), %s" % (row["not_given_reason"], row["candidate_found_as"])
    return "no candidate: " + row["not_given_reason"]


def summary(result, counts, totals, validation, images_given):
    for r in result:
        r["final_outcome"] = outcome(r)
        r["testr_does_not_read_it_on_the_preview"] = not r["preview_testr_exact"]
    inside = [r for r in result if r["native_exact_in_place"]]
    outside = [dict(r, status=outside_status(r)) for r in result if not r["native_exact_in_place"]]
    given = [r for r in inside if r["given"]]
    lost = [r for r in inside if not r["output_testr_exact"]]
    unread = [dict(r, evidence=evidence(r)) for r in inside if r["final_outcome"] in CLASS_D]
    order = sorted({r["status"] for r in outside})

    def read(r):
        return r["output_testr_exact"]

    def before(r):
        return r["preview_testr_exact"]

    def crop(r):
        return r["output_parseq_fixed_crop_correct"]

    def crop_before(r):
        return r["preview_parseq_fixed_crop_correct"]

    def present(r):
        return r["right_string_among_the_given_words_of_the_image"]

    def every(r):
        return True

    def heads(first, columns):
        return [first, *(title for title, _ in columns)]

    main_columns = [("words", every), ("TESTR reads it on the preview", before), ("(a) TESTR does not read it on the preview", lambda r: not before(r)),
                    ("its given candidate has the right string", lambda r: r["given"] and r["candidate_string_right"]),
                    ("the right string is among the image's given words", present), ("fixed crop correct in the output", crop)]
    after = [("words", every), ("read by TESTR in the output", read), ("of these also read by TESTR on the preview", lambda r: read(r) and before(r)),
             ("of these not read by TESTR on the preview", lambda r: read(r) and not before(r))]
    split = [("words", every), ("fixed crop correct (spotter miss)", crop), ("fixed crop wrong (restoration loss)", lambda r: not crop(r)),
             ("TESTR detects it", lambda r: r["output_testr_detected"]), ("TESTR had read it on the preview", before)]
    sizes = [("words", every), ("(a) TESTR does not read it on the preview", lambda r: not before(r)),
             *((name, lambda r, name=name: r["final_outcome"] == name) for name in (CLASS_C, *CLASS_D, CLASS_E))]
    groups_inside = [NOT_READ + name for name in NOT_GIVEN] + [CLASS_C, *CLASS_D, CLASS_E]
    groups_outside = [NOT_READ + name for name in (*NO_WORD, *NOT_GIVEN)] + [CLASS_C, *CLASS_D, CLASS_E]

    kept, gained = sum(map(read, inside)), sum(map(read, outside))
    require(kept + gained == 883 and 937 - len(lost) + gained == 883, "the bridge from 937 to 883 does not add up")
    a = [r for r in inside if not before(r)]
    lost_a = sum(not before(r) for r in lost)
    readable, wrong_crop = [r for r in unread if crop(r)], [r for r in unread if not crop(r)]
    e_words = [r for r in inside if r["final_outcome"] == CLASS_E]
    new_loss = sum(map(crop_before, wrong_crop))
    same_marks = sum(r["output_parseq_fixed_crop_read"].lower() == r["ground_truth"].lower() for r in readable)
    spelled = sum(letters(r["preview_testr_read"]) == letters(r["ground_truth"]) for r in a)
    change = Counter((before(r), read(r)) for r in result)
    crops_change = Counter((crop_before(r), crop(r)) for r in unread)
    right = [r for r in outside if r["given"] and r["candidate_string_right"]]
    other = [r for r in outside if read(r) and r["candidate_text"] is not None and not r["candidate_string_right"]]
    unaided = [r for r in outside if read(r) and not r["given"]]
    empty = [r for r in unaided if r["id"] not in images_given]
    boxes = []
    for name, test in (
        ("binds exactly the word's cells", lambda c, o: c == 1 and o == 1),
        ("binds all of the word's cells and others", lambda c, o: c == 1 and o < 1),
        ("misses some of the word's cells, at least half covered", lambda c, o: 0.5 <= c < 1),
        ("covers less than half of the word's cells", lambda c, o: c < 0.5),
    ):
        part = [r for r in given if test(r["share_of_word_cells_covered"], r["share_of_box_cells_on_word"])]
        boxes.append([name, len(part), sum(map(read, part)), "%.1f %%" % (100 * sum(map(read, part)) / len(part)) if part else ""])
    require(sum(line[1] for line in boxes) == len(given), "the table of boxes does not cover the given words")
    wrong = [r for r in given if r["mislocalized"]]
    blocks = [
        "# Where the native reader's 937 words go: per-word trace to 883",
        "**All %d words were given to the model; with the same evaluator (TESTR) on both sides the count goes from %d to %d.**" % (
            len(given), change[True, True] + change[True, False], change[True, True] + change[False, True]),
        "Real-Text, 847 images, 1,857 ground-truth words. \"Preview\": the `no_text_ocr_loss` restoration. \"Output\": the `bind_ocr_loss` restoration "
        "of the raw low-quality image, given the words that the native reader read on the preview. \"Read\": exact under the official matching without lexicon. "
        "\"Fixed crop\": PARSeq on the crop at the ground-truth polygon, correct if letters and digits agree.",
        "## Answer",
        "Changing the evaluator on the same preview takes 937 to 837 (%d words only the native reader reads, %d only TESTR); with TESTR on both sides the count then goes UP, from 837 to 883 "
        "(%d gained, %d lost). So the net gap of 54 comes from comparing two evaluators, not from a net loss between preview and output. By word: 937 - %d + %d words outside the 937 = 883." % (
            len(a), sum(map(before, outside)), change[False, True], change[True, False], len(lost), gained),
        "Neither the selection of the words nor their boxes explains the gap: no word is dropped, and of the %d boxes that bind wrong cells %d are read all the same. "
        "TESTR misses %d of the 937 in the output; it had not read %d of them on the preview either, so for those it cannot show a loss." % (len(wrong), sum(map(read, wrong)), len(lost), lost_a),
        "Of the %d words given, localized and not read by TESTR, the fixed crop is correct for %d (counted as spotter miss) and wrong for %d (counted as restoration loss). "
        "Of those %d, the fixed crop was correct on the preview for %d; for the other %d it is wrong on both images, so they are not shown to be lost between preview and output." % (
            len(unread), len(readable), len(wrong_crop), len(wrong_crop), new_loss, len(wrong_crop) - new_loss),
        "**What stays open.** PARSeq is a third evaluator, not the native reader: on the %d of the 937 words that TESTR reads (class e) its fixed crop is wrong for %d. It is not neutral either: `bind_ocr_loss` was trained with an OCR loss on this same frozen PARSeq, "
        "so its output may be easier to read for PARSeq than for others; neither spotter reads %d of the %d words with a correct crop exactly, and for %d of these neither gets even the letters and digits right "
        "(the other %d of the %d ABCNet v2 reads exactly). "
        "The measurement that would close this is the native reader on the output, the same evaluator as in 937. It needs a GPU and was not made." % (
            len(e_words), sum(not crop(r) for r in e_words), len(readable) - number(readable, evidence=EVIDENCE[0]), len(readable),
            number(readable, evidence=EVIDENCE[2]), number(readable, evidence=EVIDENCE[0]), len(readable)),
        "**Caveats.** A correct PARSeq crop shows that this recognizer recognizes the word; it shows neither that a person can read it nor, where the crop is wrong, that the restoration caused the loss. "
        "A word without an official match is not always badly placed: the official matching is one-to-one and greedy, so a region above intersection over union 0.5 can be left out "
        "(for example `1180/`, 0.856).",
        "## Acceptance (the script stops if one differs)",
        table(["quantity", "found", "expected"], [[name, *pair] for name, pair in counts.items()]),
        "Also reproduced: the four spotter score files (TESTR and ABCNet v2, preview and output) image by image, the reader's score and matches, and the given words of every "
        "image against `predicted.jsonl` and against the restoration's own records. The reader's 1,770 words: %d given, %d not eligible, %d repeated, %d without region, %d over the 32-word limit." % (
            totals["used"], totals["not_eligible"], totals["repeated"], totals["without_region"], totals["over_the_limit"]),
        "Fixed-crop readings of the output were made for this trace on the CPU (`read_fixed_crops.py`). Validation on the `bind_ocr_loss` restorations with ground-truth words, whose GPU readings are saved: "
        "%d of %d readings differ, %d of the correct flags differ (correct: GPU %d, CPU %d). The preview's readings are those saved by Phase 1 (GPU)." % (
            validation["different_readings"], validation["words"], validation["different_correct_flags"], validation["correct_saved_gpu"], validation["correct_cpu"]),
        "## The 937 words: final outcome in the output",
        "Precedence: a word that TESTR reads in the output is (e), whatever was given; the others are (b), else (c), else (d). The rows add up to 937. (a) is a separate flag about the preview.",
        table(heads("final outcome", main_columns), by_group(inside, "final_outcome", groups_inside, main_columns)),
        "Of the %d boxes that bind wrong cells, %d belong to words that TESTR reads all the same: those are in (e), the other %d in (c)." % (
            len(wrong), sum(map(read, wrong)), len(wrong) - sum(map(read, wrong))),
        "Of the %d words of (a), TESTR has the letters and digits right on the preview for %d and ABCNet v2 reads %d exactly there; %d are read by TESTR in the output." % (
            len(a), spelled, number(a, preview_abcnetv2_exact=True), sum(map(read, a))),
        "### (d), %d words: fixed crop against what the spotters read in the output" % len(unread),
        table(heads("", split), by_group(unread, "evidence", EVIDENCE, split)),
        "The fixed-crop rule ignores punctuation. In %d of the %d correct crops PARSeq's reading also has the punctuation of the ground truth; in the others a mark may be missing in the image." % (same_marks, len(readable)),
        "### (d): the same fixed crop on the preview and in the output",
        table(["fixed crop", "words"], [["correct on both", crops_change[True, True]], ["correct on the preview only", crops_change[True, False]],
                                        ["correct in the output only", crops_change[False, True]], ["wrong on both", crops_change[False, False]], ["total", len(unread)]]),
        "### The cells that the given box binds",
        table(["the given box", "words", "read by TESTR in the output", "share"], boxes),
        "### By word size (short side, px)",
        table(heads("size", sizes), by_group(inside, "size", SIZES, sizes)),
        "## The %d words outside the 937: final outcome in the output" % len(outside),
        "Same classes and precedence; the rows add up to %d. \"Given\" here means that the word's candidate (rules below) was given; often it is another string, "
        "and then \"restoration loss\" is the wrong name: the model was given other text at this place (column \"its given candidate has the right string\")." % len(outside),
        table(heads("final outcome", main_columns), by_group(outside, "final_outcome", groups_outside, main_columns)),
        "Class (e) holds %d words without a given candidate: %d of them lie in %d images without any given word, and at the place of %d a given word is reserved for another ground-truth word. It also holds %d words whose given box binds wrong cells." % (
            len(unaided), len(empty), len({r["id"] for r in empty}), sum(r["not_given_reason"] == RESERVED for r in unaided), sum(read(r) and r["mislocalized"] for r in outside)),
        "By the candidate of the word:",
        table(heads("candidate", after), by_group(outside, "status", order, after)),
        "Under the assignment rule %d of them have a given candidate with the right string, without an exact official match; %d of these are read in the output. "
        "Counted by presence, whatever the place, the right string is among the image's given words for %d, of which %d are read; a string that is there for another word with the same text counts too. "
        "Of the %d candidates with another string whose word is read in the output, %d contain the word plus extra characters (`ORIGINAL` for `GINAL`, `-2` for `2`)." % (
            len(right), sum(map(read, right)), sum(map(present, outside)), sum(present(r) and read(r) for r in outside), len(other), sum(r["ground_truth"].lower() in r["candidate_text"].lower() for r in other)),
        "## The same evaluator on both sides: TESTR, all 1,857 words",
        table(["", "words"], [["read on the preview and in the output", change[True, True]], ["read on the preview only", change[True, False]],
                              ["read in the output only", change[False, True]], ["read on neither", change[False, False]], ["total", sum(change.values())]]),
        "## Rules defined here",
        "- Right string: equal under the official TESTR rule (case-insensitive, one punctuation mark at either end of the truth may be missing), through Phase-1's `same_text`.\n"
        "- Region of a word at the place of a ground-truth word: the two regions, filled in whole pixels, share at least half of the smaller one.\n"
        "- Candidate of a ground-truth word, first that applies: the reader word that the official matching pairs with it exactly; a right string at the place that is no other word's exact pair, used once; "
        "the reader word with another string that the official matching pairs with it, else the one at the place with the largest shared part; a right string elsewhere in the image, used once; none.\n"
        "- Reserved: a reader word that is the exact official pair of a ground-truth word, or was selected as the right string of one, is not available as a candidate with another string for any other word.\n"
        "- Reasons without a candidate: \"not output\" if no word of the answer is at the place; \"reserved\" if the only words there are reserved (all of them were given to the model); "
        "or the answer as a whole was unparseable or unfinished.\n"
        "- Right string by presence: any given word of the image (`predicted.jsonl`) equals the ground truth under the rule for right strings.\n"
        "- Cells: the 32-px cells that a polygon touches, by the model's own `polygon_cells`; the word's cells come from the ground-truth polygon.\n"
        "- Box that binds the wrong cells: it covers less than half of the word's cells, or less than half of its own cells are the word's.\n"
        "- Fixed crop correct: the harness's rule and code (`scripts/eval/crops.py`), equal after keeping lower-cased ASCII letters and digits.\n"
        "- Only punctuation differs: equal under that same rule. This does not say who is wrong: the mark may be missing in the image.\n"
        "- Size: short side of the smallest rotated rectangle around the ground-truth polygon, as in the harness; bins are closed on the left.",
    ]
    return "\n\n".join(blocks) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", choices=SPOTTER_PYTHON, help=argparse.SUPPRESS)
    parser.add_argument("--target", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker, args.target)
    require(args.output is not None, "--output is needed")
    inputs = input_digests()

    sys.path.insert(0, str(PHASE1 / "scripts/phase1/native_reader"))
    import shared  # puts scripts/eval and the root of ScaleSR-p1 first on the path
    import cv2
    import numpy as np
    import protocol
    import score_localized
    import words as reader_words
    from predicted_manifest import choose_words
    from scalesr.instances import eligible_text, polygon_cells

    cv2.setNumThreads(4)
    common = shared.evalcommon
    require(str(Path(sys.modules["scalesr.instances"].__file__)).startswith(str(PHASE1)), "scalesr is not that of Phase 1")

    rows = shared.read_rows(MANIFEST)
    ids = [row["id"] for row in rows]
    raw = {i: common.read_json(READING / "raw" / (i + ".json")) for i in ids}
    predictions = {i: protocol.prediction(i, raw[i]) for i in ids}
    require(predictions == reader_words.read_predictions(READING / "words", ids), "the parsed answers differ from the saved words")
    saved_score = common.read_json(READER_SCORE / "scores.json")
    hard_score = common.read_json(HARD / "scores.json")
    digest = common.digest([predictions[i] for i in ids])
    for name, value in (("reader score", saved_score), ("hard-string run", hard_score)):
        require(value["source"]["predictions_sha256"] == digest, "the %s was made from other reader words" % name)

    crop_reads, validation = fixed_crops(args.output, rows)
    with tempfile.TemporaryDirectory(prefix="trace_937_883_") as work:
        work = Path(work)
        request = {"official": True, "rows": [{"id": r["id"], "instances": r["instances"]} for r in rows],
                   "words": {i: predictions[i]["words"] for i in ids}}
        common.write_json(work / "request.json", request)
        program = PHASE1 / "scripts/phase1/native_reader/score_localized.py"
        call([SPOTTER_PYTHON["testr"], program, "--request", work / "request.json", "--output", work / "native.json"], work)
        native = common.read_json(work / "native.json")
        spotted, imported = {}, {}
        for spotter, python in SPOTTER_PYTHON.items():
            call([python, Path(__file__).resolve(), "--worker", spotter, "--target", work / (spotter + ".json")], work)
            found = common.read_json(work / (spotter + ".json"))
            spotted[spotter], imported["official matching, " + spotter] = found["evaluations"], found["phase1"]

    # acceptance: the native reader's score, the spotters' score files, the given words
    saved_matches = common.read_json(READER_SCORE / "matches.json")
    require(native["totals"] == saved_score["localized"]["totals"] and native["scores"] == saved_score["localized"]["scores"],
            "native reader: recomputed %s, saved %s" % (native["totals"], saved_score["localized"]["totals"]))
    require(native["matches"] == saved_matches["matches"] and native["per_image"] == saved_matches["per_image"],
            "native reader: the matches differ from the saved ones")
    for spotter, evaluations in spotted.items():
        for name, value in evaluations.items():
            require(value["rows"] == [[r["id"], r["instances"]] for r in rows], "%s %s was scored on other rows" % (spotter, name))
        require(evaluations["output"]["totals"] == hard_score["scores"][spotter]["totals"], "scores.json of the hard strings, " + spotter)
    conditioning = common.read_json(HARD / "restored/C4" / (ids[0] + ".json"))["text"]
    given_rows = shared.read_rows(HARD / "predicted.jsonl")
    require([r["id"] for r in given_rows] == ids, "predicted.jsonl has other images")
    totals, fate = Counter(), {}
    for row, given in zip(rows, given_rows):
        found = predictions[row["id"]]["words"]
        require(all(w.get("score") is None for w in found), "the reader's words have scores, their order would change")
        kept, counts = choose_words(found, conditioning)
        fate[row["id"]] = fates(found, conditioning, eligible_text, polygon_cells)
        mine = [{"text": w["text"], "polygon": w["polygon"]} for w, f in zip(found, fate[row["id"]]) if f[0] == "given"]
        mine_counts = Counter(f[0] for f in fate[row["id"]])
        names = {"without_region": "no region", "repeated": "repeated", "not_eligible": "not eligible",
                 "over_the_limit": "over the 32-word limit", "used": "given"}
        require(mine == kept == given["instances"] and all(counts[k] == mine_counts[v] for k, v in names.items()),
                "%s: the given words are not those of predicted.jsonl" % row["id"])
        record = common.read_json(HARD / "restored/C4" / (row["id"] + ".json"))
        require(record["instances"] == kept and record["text"] == conditioning, "%s was restored from other words" % row["id"])
        totals.update(counts)
        # score_localized.py numbers the valid regions: the numbers are those of the words only if all are valid
        require(native["per_image"][row["id"]]["det"] == len(found), "%s: a region of the reader is not valid" % row["id"])
    require(all(totals[key] == hard_score["conditioning"][key] for key in totals), "the counts of given words differ: %s" % dict(totals))

    def same(truth, text):
        return score_localized.same_text(score_localized.unquoted(truth), score_localized.as_scored(score_localized.submitted(text)))

    def mask(polygon):
        canvas = np.zeros((512, 512), np.uint8)
        cv2.fillPoly(canvas, [np.floor(np.asarray(polygon, float)).astype(np.int32)], 1)
        return canvas.astype(bool)

    result, given_instances = [], {r["id"]: r["instances"] for r in given_rows}
    for row in rows:
        i, answer = row["id"], predictions[row["id"]]
        pairs = {t: (d, right) for t, d, right in native["matches"][i]}
        chosen = candidates(row["instances"], answer["words"], native["matches"][i], answer["status"], same, mask)
        for k, (item, (index, how, reserved)) in enumerate(zip(row["instances"], chosen)):
            side = common.short_side(item["polygon"])
            size = SIZES[sum(side >= edge for edge in (16, 24, 32, 48))]
            require(reserved is None or fate[i][reserved][1] is not None, "%s: a reserved word was not given" % i)
            word = {"text": None, "polygon": None} if index is None else answer["words"][index]
            reason, position = (how, None) if index is None else fate[i][index]
            is_given = position is not None  # a repeated word is in the model's input through its first copy
            cells = polygon_cells(item["polygon"], GRID)
            bound = polygon_cells(word["polygon"], GRID, conditioning["dilate"]) if is_given else np.zeros_like(cells)
            both = int((cells & bound).sum())
            covered, own = both / int(cells.sum()), both / int(bound.sum()) if is_given else None
            views = {(name, s): spotted[s][name]["words"][i][k] for s in SPOTTER_PYTHON for name in EVALUATIONS}
            result.append({
                "id": i, "instance_index": k, "ground_truth": item["text"], "short_side_px": round(side, 3), "size": size,
                "native_exact_in_place": bool(pairs.get(k, (0, False))[1]), "native_detected": k in pairs,
                "candidate_text": word["text"], "candidate_found_as": how,
                "candidate_string_right": index is not None and same(item["text"], word["text"]),
                "right_string_among_the_given_words_of_the_image": any(same(item["text"], g["text"]) for g in given_instances[i]),
                "reserved_given_word_at_the_place": None if reserved is None else answer["words"][reserved]["text"],
                "given": is_given, "given_position": position, "not_given_reason": None if is_given else reason,
                "word_cells": int(cells.sum()), "box_cells": int(bound.sum()) if is_given else None, "shared_cells": both if is_given else None,
                "share_of_word_cells_covered": round(covered, 4) if is_given else None,
                "share_of_box_cells_on_word": round(own, 4) if is_given else None,
                "mislocalized": is_given and (covered < 0.5 or own < 0.5),
                **{"%s_%s_%s" % (name, s, key): views[name, s][field] for s in SPOTTER_PYTHON for name in EVALUATIONS
                   for key, field in (("detected", "detected"), ("exact", "exact"), ("read", "text"))},
                **{"%s_parseq_fixed_crop_%s" % (view, key): kind(found[i, k][field]) for view, found in crop_reads.items()
                   for key, field, kind in (("correct", "correct", bool), ("read", "reading", str))},
            })
    counts = {
        "ground-truth words": (len(result), 1857), "images": (len(rows), 847),
        "native reader, exact and in place on the preview": (number(result, native_exact_in_place=True), 937),
        "TESTR, exact on the preview": (number(result, preview_testr_exact=True), 837),
        "TESTR, detected on the preview": (number(result, preview_testr_detected=True), 1037),
        "words given to the model": (totals["used"], 1407),
        "TESTR, exact in the output": (number(result, output_testr_exact=True), 883),
        "ABCNet v2, exact on the preview": (number(result, preview_abcnetv2_exact=True), 841),
        "ABCNet v2, exact in the output": (number(result, output_abcnetv2_exact=True), 875),
    }
    for name, (found, expected) in counts.items():
        require(found == expected, "%s: %d, expected %d" % (name, found, expected))
    require(input_digests() == inputs, "an input changed meanwhile")

    text = summary(result, counts, totals, validation, {r["id"] for r in given_rows if r["instances"]})
    imported["this process"] = phase1_modules()
    imported["reader score"] = {str(p): sha256(p) for p in [program, *(PHASE1 / "scripts/eval" / n for n in ("evalcommon.py", "official.py", "score_spotting.py"))]}
    args.output.mkdir(parents=True, exist_ok=True)
    with open(args.output / "words.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    (args.output / "summary.md").write_text(text, encoding="utf-8")
    record = {
        "script": {"path": str(Path(__file__).resolve()), "sha256": sha256(__file__)}, "python": sys.executable,
        "acceptance": {name: {"found": f, "expected": e} for name, (f, e) in counts.items()},
        "native_reader_totals": native["totals"],
        "spotter_totals_equal_to_the_score_files": {s: {n: v["totals"] for n, v in e.items()} for s, e in spotted.items()},
        "conditioning": dict(totals),
        "fixed_crop_readings": {p.name: sha256(p) for p in sorted(args.output.glob("parseq_fixed_crops_*.json"))}, "inputs": inputs, "phase1_files_imported": imported,
        "outputs": {name: sha256(args.output / name) for name in ("words.csv", "summary.md")},
    }
    (args.output / "run.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(text)


def input_digests():
    files = [MANIFEST, READING.parent / "run.json", READING / "COMPLETE", HARD / "predicted.jsonl", HARD / "scores.json", HARD / "run.json",
             READER_SCORE / "scores.json", READER_SCORE / "matches.json"]
    folders = [READING / "raw", READING / "words", HARD / "restored/C4"]
    files.append(EVALUATIONS["preview"][0] / "crops" / (EVALUATIONS["preview"][1] + ".json"))
    for folder, cell in EVALUATIONS.values():
        files += [folder / "experiment.json", folder / "RUN_ID", *(folder / "scores" / s / (cell + ".json") for s in SPOTTER_PYTHON)]
        folders += [folder / "spotting" / s / cell for s in SPOTTER_PYTHON]
    return {"files": {str(path): sha256(path) for path in files}, "folders": [folder_sha256(folder) for folder in folders]}


if __name__ == "__main__":
    main()
