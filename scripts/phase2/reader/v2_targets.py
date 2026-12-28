"""Training answers that do not ask for letters which the reader's input does not show. No model.

    python v2_targets.py --set training --input low_quality      token statistics of the three rules (CPU) -> SET/targets_<input>.json
                                                                 and, for a set with severities, the readable words of each

RULES (labels.target makes the boxes, their order and the text format; nothing of that changes):
    all_words           labels.target itself: every annotated word (the first reader run)
    abstain_unreadable  every word keeps its entry and box; one that is not readable in the input gets "text_content": ""
    drop_unreadable     the entry is left out; the others keep the order that they have among all words; [] if none is left
A crop that labels.target quarantines stays quarantined under every rule.

The parser and the scorer (Phase-1 protocol.entry_words, scoring.py) make NO word of an entry with an empty text: it is
neither a wrong prediction nor a found region. After training with abstain_unreadable, scoring's detection counts
therefore only the boxes with text; answer_words() below gives the abstentions, by_readability() the recall on the words
that the input shows.
"""

import argparse
import json
import statistics

import paths  # first: it puts this tree on the path

import labels
import v2_common as common

ALL, ABSTAIN, DROP = RULES = ("all_words", "abstain_unreadable", "drop_unreadable")


def target(instances, rule, readable=None):
    """labels.Target. readable: one bool per instance in the order of the instances; not needed for all_words."""
    if rule not in RULES:
        raise ValueError(f"Not a target rule: {rule}")
    base = labels.target(instances)
    if rule == ALL or base.quarantine is not None:
        return base
    if readable is None or len(readable) != len(instances):
        raise ValueError("One readability label per instance is needed")
    if any("index" in item for item in instances):
        raise ValueError("Instances of a set carry no index: their place in the list is it")
    if rule == ABSTAIN:
        records = [{**record, "text": record["text"] if readable[record["index"]] else ""} for record in base.records]
    else:
        records = [record for record in base.records if readable[record["index"]]]
    return labels.Target(labels.serialize(records), records, None)


def answer_words(record):
    """(entries with text, boxes in thousandths of the entries without) of a raw reading; None if it does not parse."""
    protocol = paths.phase1("protocol")
    if protocol.parse_answer(record)["status"] != "parsed":
        return None
    entries = protocol.entries_of(record["answer"])
    return [e for e in entries if e["text_content"].strip()], [e["bbox_2d"] for e in entries if not e["text_content"].strip()]


def by_readability(scores, readable):
    """Recall of scoring.score() on the words that are readable in the input, and on the others.

    readable: {id: [bool per instance]}, e.g. DevelopmentPanel.readable (v2_data.py).
    """
    result = {}
    for name, wanted in (("readable", True), ("not_readable", False)):
        words = [word for word in scores["words"] if readable[word["id"]][word["index"]] == wanted]
        result[name] = {"words": len(words), "matched": sum(w["matched"] for w in words), "read": sum(w["official"] for w in words)}
    return result


def token_statistics(crops, tokenizer):
    """crops: [(instances, readable)] -> {rule: lengths and shares of the token kinds of forward.answer_tokens}."""
    import forward

    table = {}
    for rule in RULES:
        lengths, kinds, empty, abstained, words, skipped = [], dict.fromkeys(forward.KINDS, 0), 0, 0, 0, 0
        for instances, readable in crops:
            made = target(instances, rule, readable)
            if made.answer is None:
                skipped += 1
                continue
            _, found = forward.answer_tokens(tokenizer, made.answer)
            for kind in found:
                kinds[kind] += 1
            kinds["syntax"] += 1  # the end token
            lengths.append(len(found) + 1)
            empty += made.answer == labels.EMPTY
            abstained += sum(not record["text"] for record in made.records)
            words += len(made.records)
        total = sum(lengths)
        table[rule] = {
            "crops": len(lengths), "quarantined": skipped, "entries": words, "entries_with_empty_text": abstained,
            "answers_without_an_entry": empty, "tokens": total, "mean_tokens": round(total / len(lengths), 1),
            "median_tokens": statistics.median(lengths), "longest": max(lengths),
            "tokens_by_kind": kinds, "share_by_kind": {kind: round(n / total, 4) for kind, n in kinds.items()},
        }  # fmt: skip
    return table


def readable_by_severity(rows, readings):
    """{severity: {word size: [words, readable words]}, "images": ..., "images_without_a_readable_word": ...}; {} without severities."""
    table = {}
    for row in rows:
        if "severity" not in row:
            return {}
        empty = {"images": 0, "images_without_a_readable_word": 0, **{size: [0, 0] for size in ("all", *common.sizes())}}
        part, labels_of = table.setdefault(row["severity"], empty), [word["readable"] for word in readings[row["id"]]["words"]]
        part["images"] += 1
        part["images_without_a_readable_word"] += not any(labels_of)
        for word, readable in zip(row["instances"], labels_of, strict=True):
            for size in ("all", common.size_of(word)):
                part[size][0] += 1
                part[size][1] += readable
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", required=True)
    parser.add_argument("--input", choices=common.INPUTS, required=True)
    args = parser.parse_args()
    from transformers import Qwen2TokenizerFast

    images = common.ImageSet(common.FOLDER / args.set)
    record, readings = images.product(f"readings_{args.input}")
    crops = [(row["instances"], [word["readable"] for word in readings[row["id"]]["words"]]) for row in images.rows]
    table = token_statistics(crops, Qwen2TokenizerFast.from_pretrained(paths.BASE_MODEL, local_files_only=True))
    result = {"readings_sha256": record["sha256"], "rules": table}
    severities = readable_by_severity(images.rows, readings)
    if severities:
        result["words_and_readable_words_by_severity"] = severities
    common.write_json(images.folder / f"targets_{args.input}.json", result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
