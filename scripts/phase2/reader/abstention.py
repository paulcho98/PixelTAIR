"""Validation numbers of reader version 2, whose answer may keep a box and leave its text empty (an abstention). CPU.

The parser makes no word of such an entry, so scoring.score sees neither a prediction nor a region. Here the answers are
scored a second time with the text ABSTAINED in those entries: then every answered box is matched, by the same rule and
in the order of the answer. No annotated word is ABSTAINED, so nothing is read by it.
"""

import paths  # first: it puts this tree on the path

import scoring
import v2_targets

ABSTAINED = "<abstained>"


def all_boxes(name, record):
    """The prediction of a raw reading with a word for every entry, abstentions included."""
    protocol = paths.phase1("protocol")
    parsed = protocol.parse_answer(record)
    found = []
    for entry in protocol.entries_of(record["answer"]) if parsed["status"] == "parsed" else ():
        empty = not entry["text_content"].strip()
        found += protocol.entry_words({**entry, "text_content": ABSTAINED} if empty else entry)
    return {"id": name, "status": parsed["status"], "words": found}


def share(part, whole):
    return part / whole if whole else 0.0


def numbers(rows, records, scores, readable):
    """{name: number}, for all words and below 32 px. scores: scoring.score of the same answers; readable: {id: [bool]}.

    boxes_answered, boxes_located     every answered box; how many true words one of them (text or not) covers
    written_precision, recall         the official precision and recall of scores: predictions with text, all true words
    readable_words, recall_readable   true words that this arm's input shows, and the share of them that is read
    recall_not_readable               the same for the others: reading what is labelled unreadable
    abstentions                       on_readable: missed readings, on_unreadable: right, on_no_word: no true word there
    """
    boxes = scoring.score(rows, {row["id"]: all_boxes(row["id"], records[row["id"]]) for row in rows})
    result, below = {}, scoring.conventions().STRATA[:3]
    for size, title in (("all", "all"), (scoring.BELOW_32, "below_32")):
        def of_size(items):
            return [item for item in items if size == "all" or item["size"] in below]  # noqa: B023

        every, plain = boxes["localized"][size], scores["localized"][size]["official"]
        split = v2_targets.by_readability({"words": of_size(scores["words"])}, readable)
        held = [word for word in of_size(boxes["words"]) if word["read_as"] == ABSTAINED]
        seen = sum(readable[word["id"]][word["index"]] for word in held)
        nowhere = sum(word["text"] == ABSTAINED for word in of_size(boxes["false_predictions"]))
        found = {
            "boxes_answered": every["predictions"],
            "boxes_located": every["matched"],
            "boxes_located_share_of_words": share(every["matched"], every["ground_truth"]),
            "written_predictions": plain["predictions"],
            "written_precision": plain["precision"],
            "recall": plain["recall"],
            "readable_words": split["readable"]["words"],
            "recall_readable": share(split["readable"]["read"], split["readable"]["words"]),
            "recall_not_readable": share(split["not_readable"]["read"], split["not_readable"]["words"]),
            "abstentions": len(held) + nowhere,
            "abstentions_on_readable": seen,
            "abstentions_on_unreadable": len(held) - seen,
            "abstentions_on_no_word": nowhere,
        }
        result.update({f"{name}_{title}": value for name, value in found.items()})
    return result
