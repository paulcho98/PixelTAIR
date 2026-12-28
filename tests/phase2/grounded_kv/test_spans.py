import copy
import json
import random

import donors
import frozen
import spans
from helpers import PREFIX, chosen, raises, record, tokenizer


def words_of(answer):
    value = record("x", answer)
    return value, spans.answer_words(value, tokenizer(), frozen.phase1()["protocol"])


def decoded(value, tokens):
    return [tokenizer().decode([value["token_ids"][k]]) for k in tokens]


def test_frozen_set():
    """All 847 answers rebuild the frozen file; the counts are those of the amended spec."""
    rows = frozen.read_lines(frozen.CANDIDATES)
    records = frozen.load_records([row["id"] for row in rows])
    found, report = spans.extract(rows, records, tokenizer())
    spans.require_all(report)
    assert report["tokens"] == {"quoted": 4421, "word": 2112}
    assert report["word_spans_that_hold_neighbouring_characters"] == 72
    assert report["tokens_of_two_candidates"] == {"quoted": [], "word": []} and not report["spans_with_a_gap"]
    assert sum(len(words) for words in found.values()) == 1216
    raises(lambda: spans.require_all({**report, "candidates": 1215}), "Expected 847")


def test_both_rules():
    value, words = words_of('```json\n[\n\t{"bbox_2d": [117, 690, 782, 802], "text_content": "24 HOURS"}\n]\n```')
    first, second = words
    assert decoded(value, first["spans"]["word"]) == ["2", "4"]
    assert decoded(value, first["spans"]["quoted"]) == [' "', "2", "4"]
    assert decoded(value, second["spans"]["word"]) == [" H", "OURS"]
    assert decoded(value, second["spans"]["quoted"]) == [" H", "OURS", '"}\n']
    value, words = words_of('[{"bbox_2d": [1, 2, 300, 400], "text_content": "a b c"}]')
    assert [(w["first_in_entry"], w["last_in_entry"]) for w in words] == [(True, False), (False, False), (False, True)]
    assert words[1]["spans"]["quoted"] == words[1]["spans"]["word"]
    # A neighbour that is no candidate does not make a word the first of its entry.
    value, words = words_of('[{"bbox_2d": [1, 2, 300, 400], "text_content": "\\u4e2d OPEN"}]')
    kept = spans.candidates(value, chosen(value), tokenizer())
    assert [w["text"] for w in kept] == ["OPEN"] and not kept[0]["first_in_entry"]
    assert '"' not in decoded(value, kept[0]["spans"]["quoted"])[0]


def test_escapes():
    texts = ['say "hi"', "a\\b", "tab\there", "caf\u00e9 \U0001f600x", "a/b", " lead and trail ", "\u4e2d\u6587 OPEN"]
    entries = [{"bbox_2d": [10, 10 * k, 900, 10 * k + 9], "text_content": t} for k, t in enumerate(texts)]
    for ascii_only in (True, False):
        for indent in (None, 1):
            answer = json.dumps(entries, ensure_ascii=ascii_only, indent=indent)
            for wrapped in (answer, f"```json\n{answer}\n```", f" \n```\n{answer.replace('/', chr(92) + '/')}```"):
                value, words = words_of(wrapped)
                assert [w["text"] for w in words] == [w for t in texts for w in t.split()]
                assert not [p for w in words if (p := spans.span_problem(w, value["token_ids"], tokenizer()))]
    literal, end = spans.string_literal('"\\ud83d\\ude00\\n"', 0)
    assert [char for char, _, _ in literal] == ["\U0001f600", "\n"] and end == 16


def test_random_answers():
    """Random texts, member order, spacing and escapes; the check of the spans does not use the walk."""
    rng = random.Random(0)
    alphabet = 'abcXYZ019 .,:;"\\/{}[]\'-&\u00e9\u4e2d\U0001f600'
    for _ in range(200):
        entries = []
        for k in range(rng.randint(0, 4)):
            text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))
            entry = [("bbox_2d", [k, k, 500 + k, 600]), ("text_content", text)]
            rng.shuffle(entry)
            entries.append(dict(entry))
        separators = rng.choice([(", ", ": "), (",", ":"), (" ,\n", " : ")])
        value, words = words_of(json.dumps(entries, ensure_ascii=rng.random() < 0.5, separators=separators))
        assert [w["text"] for w in words] == [w for entry in entries for w in entry["text_content"].split()]
        for word in words:
            assert spans.span_problem(word, value["token_ids"], tokenizer()) is None, (value["answer"], word)
            assert set(word["spans"]["word"]) <= set(word["spans"]["quoted"])


def test_wrong_spans_are_found():
    value, words = words_of('[{"bbox_2d": [1, 2, 300, 400], "text_content": "UNBREAKABLE stuff"}]')
    word, ids = words[0], value["token_ids"]
    inside, quoted = word["spans"]["word"], word["spans"]["quoted"]
    assert len(inside) > 1
    for wrong in (
        {"word": inside[1:], "quoted": quoted},
        {"word": inside[:-1], "quoted": quoted},
        {"word": [inside[0] - 1, *inside], "quoted": quoted},
        {"word": inside + [inside[-1] + 1], "quoted": quoted + [inside[-1] + 1]},
        {"word": inside, "quoted": inside},
        {"word": inside, "quoted": quoted + [quoted[-1] + 1]},
        {"word": inside, "quoted": [quoted[0] - 1, *quoted]},
        {"word": [k + 1 for k in inside], "quoted": quoted},
        {"word": [], "quoted": quoted},
    ):
        assert spans.span_problem({**word, "spans": wrong}, ids, tokenizer()), wrong
    assert spans.span_problem({**word, "text": "other"}, ids, tokenizer())


def test_refusals():
    value = record("x", '[{"bbox_2d": [1, 2, 300, 400], "text_content": "OPEN"}]')
    instances = chosen(value)
    assert spans.candidates(value, instances, tokenizer())
    other = copy.deepcopy(instances)
    other[0]["polygon"][0][0] += 1
    for wrong in (other, [], instances * 2):
        raises(lambda wrong=wrong: spans.candidates(value, wrong, tokenizer()), "not those of the frozen file")
    broken = {**value, "token_ids": [1, *value["token_ids"][1:]]}
    raises(lambda: spans.candidates(broken, instances, tokenizer()), "do not spell")
    assert spans.candidates(record("x", "[]"), [], tokenizer()) == []
    assert spans.candidates({**value, "finished": False}, [], tokenizer()) == []
    assert value["answer"].startswith(PREFIX)


def test_repetitions_and_filter():
    texts = ["A", "A", "x" * 26, "\\u4e2d", "B"]
    entries = ", ".join('{"bbox_2d": [1, 2, 300, 400], "text_content": "%s"}' % text for text in texts)
    value = record("x", f"[{entries}]")
    kept = spans.candidates(value, chosen(value), tokenizer())
    assert [(w["text"], w["entry"]) for w in kept] == [("A", 0), ("B", 4)]


def row(name, *texts):
    return {"id": name, "instances": [{"text": text} for text in texts]}


def test_donors():
    rows = [row(f"a_{k}_x4_{j}_crop_0", f"w{k}{j}") for k in range(3) for j in range(3)] + [row("b_1_HR_crop_0")]
    truth = {r["id"]: row(r["id"], "TRUTH" if "a_0" in r["id"] else r["id"]) for r in rows}
    content = {r["id"]: r["id"] for r in rows}
    found = donors.donor_map(rows, truth, str.lower, content)
    assert len(found) == 9 and sorted(found) == sorted(found.values())
    for target, donor in found.items():
        assert donors.photograph(target) != donors.photograph(donor)
    assert found == donors.donor_map(rows, truth, str.lower, content)
    raises(lambda: donors.donor_map(rows[:3], truth, str.lower, content), "No donor permutation")
    same = {r["id"]: row(r["id"], "Same") for r in rows}
    raises(lambda: donors.donor_map(rows, same, str.lower, content), "No donor permutation")
    raises(lambda: donors.donor_map(rows, truth, str.lower, dict.fromkeys(content, 0)), "No donor permutation")


def test_frozen_donors():
    from evalcommon import normalize_text

    rows = frozen.read_lines(frozen.CANDIDATES)
    found = donors.recorded_donors(rows)["donors"]
    truth = {r["id"]: r for r in frozen.read_lines(frozen.TRUTH)}
    given = {r["id"]: r for r in rows}
    assert sorted(found) == sorted(found.values()) == sorted(r["id"] for r in rows if r["instances"])
    texts = {
        name: {normalize_text(i["text"]) for source in (truth, given) for i in source[name]["instances"]}
        for name in found
    }
    for target, donor in found.items():
        assert target.rsplit("_x4", 1)[0] != donor.rsplit("_x4", 1)[0] and not texts[target] & texts[donor]
