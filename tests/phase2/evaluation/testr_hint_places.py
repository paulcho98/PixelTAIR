"""The place of a reader's candidate, in the environment of the official rule."""
import hint_places


def box(x, y, w=100, h=30):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def places(words, hints):
    rows = [{"id": "a", "instances": [{"text": text, "polygon": polygon} for text, polygon in words]}]
    return hint_places.reader_places(rows, {"a": [{"text": text, "polygon": polygon} for text, polygon in hints]}, False)["a"]


def test_overlap_must_be_above_half():
    # shift 33 of 100: IoU 67/133 = 0.504; shift 34: 66/134 = 0.493
    assert places([("A", box(0, 0))], [("A", box(33, 0))]) == [[0, "A"]]
    assert places([("A", box(0, 0))], [("A", box(34, 0))]) == [None]


def test_string_does_not_matter_for_the_place():
    assert places([("A", box(0, 0))], [("B", box(0, 0))]) == [[0, "B"]]


def test_a_candidate_belongs_to_one_word_and_the_first_word_takes_the_first():
    words = [("A", box(0, 0)), ("B", box(5, 0))]
    assert places(words, [("B", box(0, 0))]) == [[0, "B"], None]
    assert places(words, [("X", box(0, 0)), ("Y", box(0, 0))]) == [[0, "X"], [1, "Y"]]


def test_an_invalid_region_keeps_the_numbers_of_the_others():
    bow = [[0, 0], [100, 30], [100, 0], [0, 30]]
    assert places([("A", box(0, 0))], [("BAD", bow), ("A", box(0, 0))]) == [[1, "A"]]


def test_indexed_hints_go_to_their_word():
    rows = [{"id": "a", "instances": [{"text": "A", "polygon": box(0, 0)}, {"text": "B", "polygon": box(0, 0)}]}]
    found = hint_places.indexed_places(rows, {"a": [{"text": "C", "polygon": box(0, 0), "instance_index": 1}]})
    assert found == {"a": [None, [0, "C"]]}
