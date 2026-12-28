"""The words given to the model in every condition of the Stage-A checkpoints, one set at a time (CPU).

    python build_conditions.py --set realtext [--output FOLDER]        default FOLDER: phase2/evaluation/conditions/SET

Built once and used for every checkpoint. Only CONDITIONABLE words (conditioning.py) are ever given:
  complete_oracle           every conditionable word, its own string
  no_text                   nothing
  partial_oracle_half       a conditionable word if share(salt, "hinted", id, index) < 0.5
  native_reader_candidates  Real-Text only: Phase 1's frozen words of the native reader (predicted.jsonl)
  noisy_strings             every conditionable word; if share(salt, "corrupted", id, index) < 0.3 one letter or
                            digit is replaced by another of its class (small letter, capital, digit)
share(...) is the first 8 bytes of the sha256 of the joined arguments, as a fraction of 2^64: no state, no
order. The replaced character is a letter or digit and becomes a different one, so the corrupted string always
differs from the truth under normalize_text; a word without letters and digits is never corrupted.

FOLDER/<condition>/manifest.jsonl  input of scripts/oracle_text.py, cell C4: the rows of the ground-truth manifest,
                                   with the given words as instances
FOLDER/<condition>/hints.jsonl     the same words with the index of their ground-truth word (not for the reader's)
FOLDER/summary.json                salt, hashes, counts. Written last.
An existing folder is compared with what would be written; it is never changed.
"""
import argparse
import hashlib
import json
import string
import sys
from pathlib import Path

import conditioning
import conventions
from conventions import RUNS, STRATA, common

SALT = "pixeltair-phase2-stage-a-conditions-1"
HINTED, CORRUPTED = 0.5, 0.3
READER_WORDS = RUNS / "phase1/native_reader/hard_strings/native_low_quality/predicted.jsonl"
READER_WORDS_SHA256 = "f274e728ea9806c72bc9585929e0587e349776ca77a332425c655dcceb9f7806"
CLASSES = (string.ascii_lowercase, string.ascii_uppercase, string.digits)
OUTPUT = RUNS / "phase2/evaluation/conditions"


def number(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()[:8], "big")


def share(*parts):
    return number(*parts) / 2 ** 64


def corrupted(text, *key):
    """`text` with one letter or digit replaced by another of its class; None if it has none."""
    places = [n for n, char in enumerate(text) if any(char in known for known in CLASSES)]
    if not places:
        return None
    place = places[number(*key, "place") % len(places)]
    others = next(known for known in CLASSES if text[place] in known).replace(text[place], "")
    return text[:place] + others[number(*key, "character") % len(others)] + text[place + 1:]


def given_words(rows, salt=SALT):
    """{condition: {id: [{"text", "polygon", "instance_index"}, ...]}} of the ground-truth-derived conditions."""
    can = conditioning.conditionable(rows)
    found = {name: {row["id"]: [] for row in rows} for name in ("complete_oracle", "no_text", "partial_oracle_half", "noisy_strings")}
    for row in rows:
        for index, instance in enumerate(row["instances"]):
            if not can[row["id"]][index]:
                continue
            word, key = {"text": instance["text"], "polygon": instance["polygon"], "instance_index": index}, (row["id"], index)
            found["complete_oracle"][row["id"]].append(word)
            if share(salt, "hinted", *key) < HINTED:
                found["partial_oracle_half"][row["id"]].append(word)
            other = corrupted(instance["text"], salt, "corrupted", *key) if share(salt, "corrupted", *key) < CORRUPTED else None
            found["noisy_strings"][row["id"]].append(word if other is None else dict(word, text=other))
    return found


def lines(rows, words, with_index):
    """The JSON lines of the manifest or, with the index, of the hints."""
    result = []
    for row in rows:
        items = [{key: word[key] for key in ("text", "polygon", "instance_index") if key in word and (with_index or key != "instance_index")}
                 for word in words[row["id"]]]
        result.append(dict({"id": row["id"]} if with_index else row, instances=items))
    return "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in result)


def count(rows, words):
    """Words by group and size; `given` counts the instances the model gets."""
    can, sizes = conditioning.conditionable(rows), {}
    total = {"images": len(rows), "given": sum(map(len, words.values())), "images_without_given_words": sum(not w for w in words.values())}
    if any("instance_index" not in word for given in words.values() for word in given):
        return total  # a reader's words: their places are found by the matching, in score_conditions.py
    partial = wrong = no_character = 0
    for row in rows:
        given, groups = {word["instance_index"]: word["text"] for word in words[row["id"]]}, []
        for index, instance in enumerate(row["instances"]):
            group = "not_conditionable" if not can[row["id"]][index] else "hinted" if index in given else "unhinted"
            groups.append(group)
            wrong += index in given and given[index] != instance["text"]
            no_character += index in given and corrupted(instance["text"], "") is None
            size = conventions.stratum(common.short_side(instance["polygon"]))
            sizes.setdefault(size, dict.fromkeys(("hinted", "unhinted", "not_conditionable"), 0))[group] += 1
        partial += "hinted" in groups and "unhinted" in groups
    total.update({group: sum(size[group] for size in sizes.values()) for group in ("hinted", "unhinted", "not_conditionable")})
    return dict(total, partially_guided_images=partial, hinted_with_a_wrong_string=wrong,
                hinted_without_letters_or_digits=no_character, by_size={size: sizes[size] for size in STRATA if size in sizes})


def build(name, salt=SALT):
    """{relative path: text} of everything but the summary, and the summary."""
    path = conventions.MANIFESTS[name][0]
    data = path.read_bytes()
    rows = common.parse_manifest(data, str(path))
    conditions = given_words(rows, salt)
    if name == "realtext":
        reader = READER_WORDS.read_bytes()
        if hashlib.sha256(reader).hexdigest() != READER_WORDS_SHA256:
            raise SystemExit("%s is not the frozen file" % READER_WORDS)
        found = common.parse_manifest(reader, str(READER_WORDS))
        if [dict(row, instances=None) for row in found] != [dict(row, instances=None) for row in rows]:
            raise SystemExit("the reader's words belong to other images")
        conditions["native_reader_candidates"] = {row["id"]: row["instances"] for row in found}
    files, summary = {}, {"set": name, "salt": salt, "manifest": str(path), "manifest_sha256": hashlib.sha256(data).hexdigest(), "conditions": {}}
    for condition, words in conditions.items():
        for row in rows:  # what is written is what the model will be conditioned on
            if conditioning.selected(words[row["id"]]) != list(range(len(words[row["id"]]))):
                raise SystemExit("%s, %s: the model would not use all given words" % (condition, row["id"]))
        texts = {"manifest.jsonl": lines(rows, words, False), "hints.jsonl": lines(rows, words, True)}
        files.update({"%s/%s" % (condition, file): text for file, text in texts.items()})
        summary["conditions"][condition] = dict(count(rows, words), files={
            file: hashlib.sha256(text.encode("utf-8")).hexdigest() for file, text in texts.items()})
    return files, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=conventions.MANIFESTS, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    folder = (args.output or OUTPUT / args.set).resolve()
    files, summary = build(args.set)
    if (folder / "summary.json").is_file():
        if common.read_json(folder / "summary.json") != summary or any((folder / name).read_text(encoding="utf-8") != text for name, text in files.items()):
            raise SystemExit("%s holds other conditions; they are fixed for all checkpoints and not rewritten" % folder)
        print("built before, identical: %s" % folder)
    else:
        for name, text in files.items():
            common.write_text(folder / name, text)
        common.write_json(folder / "summary.json", summary, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
