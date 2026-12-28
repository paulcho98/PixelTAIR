import itertools
import json
import random

import labels
import numpy as np
import paths

RAW = paths.STORED_READINGS / "raw.jsonl"


def polygon(x1, y1, x2, y2):
    """16 points on the outline of a box in the 512 frame, as SA-Text has them."""
    top = [[x, y1] for x in np.linspace(x1, x2, 8)]
    bottom = [[x, y2] for x in np.linspace(x2, x1, 8)]
    return np.array(top + bottom, dtype=np.float32)


def instance(text, *box):
    return {"text": text, "polygon": polygon(*box)}


def parse(answer):
    protocol = paths.phase1("protocol")
    return protocol.parse_answer({"finished": True, "answer": protocol.PROMPT["answer_prefix"] + answer})


def check_round_trip(target):
    words, parsed = paths.phase1("words"), parse(target.answer)
    assert parsed["status"] == "parsed", parsed
    expected = []
    for record in target.records:
        (x0, y0), (x1, y1) = words.to_frame([record["box"][:2], record["box"][2:]], None, "thousandths")
        expected.append({"text": record["text"], "polygon": words.box_polygon(x0, y0, x1, y1)})
    assert parsed["words"] == expected
    return parsed


def test_word_box_rounds_outward_and_clips():
    assert labels.word_box(polygon(0, 0, 512, 512)) == (0, 0, 1000, 1000)
    assert labels.word_box(polygon(64, 128, 256, 384)) == (125, 250, 500, 750)  # on the grid: not moved
    assert labels.word_box(polygon(64.1, 128.1, 256.1, 384.1)) == (125, 250, 501, 751)
    assert labels.word_box(polygon(-20, 500, 30, 530)) == (0, 976, 59, 1000)
    rotated = [[100, 50], [150, 100], [100, 150], [50, 100]]
    assert labels.word_box(rotated) == (97, 97, 293, 293)


def test_word_box_without_area():
    for box in ((64, 10, 64, 40), (-30, 10, -5, 40), (520, 10, 560, 40), (10, 512, 40, 540)):
        assert labels.word_box(polygon(*box)) is None, box
    assert labels.word_box([[float("nan"), 1], [2, 3]]) is None
    # The rule of the plan judges the rounded box: a line off the grid gets the thousandth it lies in.
    assert labels.word_box(polygon(64.1, 10, 64.1, 40)) == (125, 19, 126, 79)


def test_order_of_lines():
    boxes = [(500, 210, 800, 290), (100, 600, 300, 700), (100, 200, 300, 280), (10, 50, 90, 90)]
    assert labels.order(boxes) == [3, 2, 0, 1]
    assert labels.lines(boxes) == [[3], [2, 0], [1]]
    assert labels.order([]) == []


def test_order_threshold_is_half_of_the_smaller_height():
    assert labels.lines([(0, 0, 10, 100), (20, 50, 30, 150)]) == [[0, 1]]  # exactly 0.5
    assert labels.lines([(0, 0, 10, 100), (20, 51, 30, 151)]) == [[0], [1]]
    assert labels.lines([(50, 0, 60, 200), (20, 80, 30, 120)]) == [[1, 0]]  # the small one lies inside


def test_order_uses_the_median_and_not_the_union():
    # A staircase: with an expanding union (0 to 160) the last box would overlap by 60 of 100 and join.
    boxes = [(0, 0, 10, 100), (20, 30, 30, 130), (40, 60, 50, 160), (60, 100, 70, 200)]
    assert labels.lines(boxes) == [[0, 1, 2], [3]]  # median 30 to 130: overlap 30


def test_order_greatest_overlap_and_first_line_on_a_tie():
    # In the order of the centres: 100, 170, then the tall box at 180.
    boxes = [(0, 60, 10, 140), (0, 140, 10, 200), (20, 100, 30, 260)]
    assert labels.lines(boxes) == [[0], [1, 2]]  # 40 of 80 with the first, 60 of 60 with the second
    boxes = [(0, 0, 10, 40), (0, 40, 10, 80), (20, 0, 30, 160)]  # 40 with both: the earlier line
    assert labels.lines(boxes) == [[0, 2], [1]]


def test_order_vertical_text():
    boxes = [(100, 300, 140, 400), (100, 100, 140, 200), (100, 200, 140, 300), (400, 100, 900, 400)]
    # One character per box, stacked, beside a tall word that overlaps the first two alike: it joins the upper one.
    assert labels.lines(boxes) == [[1, 3], [2], [0]]
    assert labels.lines([(100, 100, 140, 900), (200, 100, 240, 900)]) == [[0, 1]]  # two columns: left to right


def test_order_does_not_depend_on_the_annotation_order():
    rng = random.Random(0)
    for _ in range(300):
        boxes = set()
        for _ in range(rng.randint(1, 25)):
            x, y = rng.randint(0, 900), rng.randint(0, 900)
            boxes.add((x, y, x + rng.randint(1, 100), y + rng.randint(1, 100)))
        # No two boxes tie in both geometric keys, the vertical centre and x-min.
        boxes = list({(y1 + y2, x1): (x1, y1, x2, y2) for x1, y1, x2, y2 in boxes}.values())
        expected = [boxes[i] for i in labels.order(boxes)]
        for _ in range(3):
            rng.shuffle(boxes)
            assert [boxes[i] for i in labels.order(boxes)] == expected


def test_order_ties_go_to_the_annotation_index():
    same = (100, 100, 200, 200)
    assert labels.order([same, same, (10, 100, 50, 200)]) == [2, 0, 1]
    pair = [instance("A", 10, 10, 60, 60), instance("B", 10, 10, 60, 60)]
    assert [r["text"] for r in labels.target(pair).records] == ["A", "B"]
    assert [r["text"] for r in labels.target(pair[::-1]).records] == ["B", "A"]  # the documented exception
    # Equal centre and x-min but another size is a tie too: the rule has no further geometric key.
    assert labels.order([(0, 10, 50, 30), (0, 0, 50, 40)]) == [0, 1]
    assert labels.order([(0, 0, 50, 40), (0, 10, 50, 30)]) == [0, 1]


def test_annotation_index_travels_with_the_instance():
    items = [
        instance("MARY'S", 100, 100, 200, 150),
        instance("MARY", 100, 100, 180, 150),  # ties with the one above in centre and x-min
        instance("LEFT", 10, 100, 60, 150),
        instance("BELOW", 10, 300, 60, 350),
    ]
    numbered = [{**item, "index": i} for i, item in enumerate(items)]
    expected = labels.target(items)
    assert [r["index"] for r in expected.records] == [2, 0, 1, 3]
    for permuted in itertools.permutations(numbered):
        assert labels.target(permuted) == expected
    subset = labels.target([numbered[3], numbered[1], numbered[0]])
    assert [r["index"] for r in subset.records] == [0, 1, 3]
    boxes = [labels.word_box(item["polygon"]) for item in items]
    assert labels.order(boxes[:2], [7, 3]) == [1, 0]
    for bad in ([numbered[0], items[1]], [numbered[0], numbered[0]]):
        try:
            labels.target(bad)
        except ValueError:
            continue
        raise AssertionError("accepted missing or repeated indexes")


def test_annotation_index_random_with_ties():
    rng = random.Random(1)
    for _ in range(200):
        items = []
        for i in range(rng.randint(2, 15)):  # a coarse grid: many ties
            x, y = 40 * rng.randint(0, 3), 40 * rng.randint(0, 3)
            items.append({**instance(f"W{i}", x, y, x + rng.choice((20, 60)), y + 30), "index": i})
        answer = labels.target(items).answer
        rng.shuffle(items)
        assert labels.target(items).answer == answer


def test_serialize_form():
    records = [{"box": (100, 200, 300, 280), "text": "PARK"}, {"box": [500, 200, 800, 280], "text": 'a"\\é'}]
    assert labels.serialize(records) == (
        '```json\n[\n\t{"bbox_2d": [100, 200, 300, 280], "text_content": "PARK"},\n'
        '\t{"bbox_2d": [500, 200, 800, 280], "text_content": "a\\"\\\\é"}\n]\n```'
    )
    assert labels.serialize([]) == "[]"


def test_serialize_reproduces_the_stored_answers():
    protocol = paths.phase1("protocol")
    same, other, empty = 0, [], 0
    for line in RAW.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if protocol.parse_answer(record)["status"] != "parsed":
            continue
        entries = protocol.entries_of(record["answer"])
        records = [{"box": entry["bbox_2d"], "text": entry["text_content"]} for entry in entries]
        stored = record["answer"].removeprefix(protocol.PROMPT["answer_prefix"])
        if stored != labels.serialize(records):
            other.append(stored)
        elif records:
            same += 1
        else:
            empty += 1
    assert (same, empty, other) == (264, 89, [])


def test_target_round_trip():
    texts = ["PARK", "PARK", 'say"hi"', "C:\\temp", "Sōbu", "総武本線", "7・8", "</b>", "[1,2]", "```", "😀", "e\u0301", "&"]
    items = [instance(t, 10 + 30 * i, 20 + 37 * (i % 5), 35 + 30 * i, 50 + 37 * (i % 5)) for i, t in enumerate(texts)]
    target = labels.target(items)
    assert target.quarantine is None and len(target.records) == len(texts)
    assert sorted(r["text"] for r in target.records) == sorted(texts)  # both PARK stay
    for record in target.records:
        assert record["text"] == texts[record["index"]]
        assert tuple(record["box"]) == labels.word_box(items[record["index"]]["polygon"])
    check_round_trip(target)
    for text in texts:  # each alone, too
        check_round_trip(labels.target([instance(text, 10, 10, 100, 60)]))


def test_target_without_instances():
    target = labels.target([])
    assert target == ("[]", [], None) and check_round_trip(target)["words"] == []


def test_target_quarantine():
    good = instance("GOOD", 10, 10, 60, 60)
    cases = {
        "Hotel Red": labels.WHITE_SPACE,
        " Hotel": labels.WHITE_SPACE,
        "Hotel ": labels.WHITE_SPACE,
        "a\u3000b": labels.WHITE_SPACE,
        "a\u00a0b": labels.WHITE_SPACE,
        "R\nN": labels.CONTROL,
        "a\tb": labels.CONTROL,
        "a\u2028b": labels.CONTROL,
        "a\u0000": labels.CONTROL,
        "": labels.NO_TRANSCRIPT,
        "  ": labels.NO_TRANSCRIPT,
        "\ud800": labels.SURROGATE,
    }
    for text, reason in cases.items():
        assert labels.target([good, instance(text, 70, 10, 99, 60)]) == (None, [], reason), repr(text)
    outside = instance("OUT", 600, 10, 700, 60)
    assert labels.target([good, outside]) == (None, [], labels.INVALID_BOX)
    both = labels.target([instance("a b", 600, 10, 700, 60)]).quarantine
    assert labels.WHITE_SPACE in both and labels.INVALID_BOX in both
