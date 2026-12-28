"""The training answer of a crop: word boxes, their order and the text the reader must write. Pure CPU, no model.

Everything after word_box works on integer thousandths of the image, the numbers that the answer shows: the order is a
function of the boxes in the answer and, only for boxes that tie in every geometric key, of the annotation index.
"""

import json
import math
import unicodedata
from statistics import median
from typing import NamedTuple, Optional

import numpy as np

VERSION = "geometric_v1"
FRAME = 512
EMPTY = "[]"
MIN_OVERLAP = 0.5
WHITE_SPACE = "white space in a transcript"
CONTROL = "control character or line break in a transcript"
NO_TRANSCRIPT = "empty transcript"
SURROGATE = "unpaired surrogate in a transcript"
INVALID_BOX = "box without area on the image"


class Target(NamedTuple):
    answer: Optional[str]  # None if the crop is quarantined
    records: list  # [{"box": [x1, y1, x2, y2] in thousandths, "text", "index" in the annotation file}] in answer order
    quarantine: Optional[str]  # the reasons, sorted and joined with "; "


def word_box(polygon):
    """(x1, y1, x2, y2) in thousandths of the 512x512 frame, rounded outward and clipped; None without area.

    Polygons are float32, so 1000 * x / 512 is exact in float64 and a corner on a grid line is not moved.
    """
    points = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    if not len(points) or not np.isfinite(points).all():
        return None
    low, high = 1000 * points.min(0) / FRAME, 1000 * points.max(0) / FRAME
    x1, y1 = (min(max(math.floor(value), 0), 1000) for value in low)
    x2, y2 = (min(max(math.ceil(value), 0), 1000) for value in high)
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def lines(boxes, ids=None):
    """The lines of the handoff's rule 5.2 from top to bottom, each a list of indexes from left to right.

    A box joins the line with the greatest vertical overlap (in thousandths, with the line's median top and bottom)
    among those where that overlap is at least half of the smaller of the two heights; the earliest line wins a tie.
    ids: the annotation index of each box, the last tie-breaker (default: its position in the list).
    """
    ids = range(len(boxes)) if ids is None else ids
    if len(ids) != len(boxes) or len(set(ids)) != len(boxes):
        raise ValueError("Every box needs an annotation index of its own")

    def middle(index):
        return boxes[index][1] + boxes[index][3]  # twice the vertical centre: an integer

    found = []
    for index in sorted(range(len(boxes)), key=lambda i: (middle(i), boxes[i][0], ids[i])):
        _, top, _, bottom = boxes[index]
        best, most = None, 0
        for line in found:
            line_top = median(boxes[i][1] for i in line)
            line_bottom = median(boxes[i][3] for i in line)
            overlap = min(bottom, line_bottom) - max(top, line_top)
            if overlap >= MIN_OVERLAP * min(bottom - top, line_bottom - line_top) and overlap > most:
                best, most = line, overlap
        if best is None:
            found.append([index])
        else:
            best.append(index)
    found.sort(key=lambda line: (median(map(middle, line)), min(boxes[i][0] for i in line)))
    return [sorted(line, key=lambda i: (boxes[i][0], middle(i), ids[i])) for line in found]


def order(boxes, ids=None):
    """The positions of the boxes in the order of the answer; ids as in lines."""
    return [index for line in lines(boxes, ids) for index in line]


def serialize(records):
    """The answer text in the original reader's own form; records are written in the order given."""
    if not records:
        return EMPTY
    entries = (
        '\t{"bbox_2d": [%s], "text_content": %s}'
        % (", ".join(str(int(value)) for value in record["box"]), json.dumps(record["text"], ensure_ascii=False))
        for record in records
    )
    return "```json\n[\n" + ",\n".join(entries) + "\n]\n```"


def transcript_problem(text):
    """Why the parser of the answers could not give this transcript back as one unchanged word; None if it can."""
    categories = {unicodedata.category(char) for char in text}
    if categories & {"Cc", "Zl", "Zp"}:
        return CONTROL
    if "Cs" in categories:
        return SURROGATE
    if text.split() == [text]:
        return None
    return WHITE_SPACE if text.strip() else NO_TRANSCRIPT


def target(instances):
    """The Target of a crop's instances ({"text", "polygon"}). One unusable instance quarantines the whole crop.

    An instance's annotation index is its "index" if it has one, else its position in the list, which is that of the
    annotation file for SATextDataset.instances. Whoever reorders or filters the list must attach "index" to all first.
    Transcripts are never changed: white space at the ends, which the parser would drop, quarantines too.
    """
    boxes = [word_box(item["polygon"]) for item in instances]
    problems = {transcript_problem(item["text"]) for item in instances} - {None}
    if None in boxes:
        problems.add(INVALID_BOX)
    if problems:
        return Target(None, [], "; ".join(sorted(problems)))
    given = ["index" in item for item in instances]
    if any(given) and not all(given):
        raise ValueError("Either every instance carries its annotation index or none does")
    ids = [item["index"] for item in instances] if any(given) else list(range(len(instances)))
    records = [{"box": list(boxes[i]), "text": instances[i]["text"], "index": ids[i]} for i in order(boxes, ids)]
    return Target(serialize(records), records, None)
