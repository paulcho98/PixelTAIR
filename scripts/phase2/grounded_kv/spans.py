"""Which tokens of the reader's recorded answer spell each candidate word (CPU).

    python spans.py [--output DIR]        all 847 images; writes DIR/spans.jsonl and DIR/span_report.json

The recorded token ids are turned into bytes, whose concatenation must be the recorded answer. The answer is walked as
JSON: every character of a text_content literal is known with the stretch of the answer that writes it (one character,
or an escape such as \\" or \\u00e9 or a pair of them). A text is split into words as protocol.entry_words splits it.
Two span rules (spec 2.2), both recorded for every candidate:
  word    every token of which at least one byte belongs to a character of the word (it may hold neighbours too);
  quoted  these, and for the first word of an ENTRY the token that holds the opening quote of its literal, for the
          last word of an entry the token that holds the closing quote. Primary.
First and last refer to the words of the entry as the reader wrote it, whether or not the others are candidates.
Order and filter are those of predicted_manifest.choose_words, and the result must equal predicted.jsonl.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import frozen
from transformers.models.qwen2.tokenization_qwen2 import bytes_to_unicode

from scalesr.instances import select_instances, text_config

GRID = (16, 16)
BYTES = {char: value for value, char in bytes_to_unicode().items()}
RULES = ("quoted", "word")
FENCES = ("```json\n", "```\n")


def token_bytes(tokenizer, ids):
    """The bytes that each token stands for; an added token stands for its name."""
    added, pieces = tokenizer.added_tokens_decoder, []
    for number, name in zip(ids, tokenizer.convert_ids_to_tokens(ids)):
        if number in added:
            pieces.append(added[number].content.encode())
        else:
            pieces.append(bytes(BYTES[char] for char in name))
    return pieces


def string_literal(text, start):
    """([(character, start, stop), ...], end) of the JSON string literal that opens at start."""
    if text[start] != '"':
        raise ValueError(f"No string literal at {start}")
    position, found = start + 1, []

    def unit(at):
        return int(text[at + 2 : at + 6], 16)

    while text[position] != '"':
        stop = position + 1
        if text[position] == "\\":
            stop = position + (6 if text[position + 1] == "u" else 2)
            if text[position + 1] == "u" and 0xD800 <= unit(position) < 0xDC00 and text[stop : stop + 2] == "\\u":
                if 0xDC00 <= unit(stop) < 0xE000:
                    stop += 6
        found.append((json.loads(f'"{text[position:stop]}"'), position, stop))
        position = stop
    return found, position + 1


def text_literals(text):
    """(characters, place of the opening quote, place of the closing quote) of every text_content literal, in order,
    of an answer that the frozen parser accepts."""
    space = " \t\r\n"

    def skip(position):
        while text[position] in space:
            position += 1
        return position

    def expect(position, char):
        if text[position] != char:
            raise ValueError(f"Expected {char!r} at {position}: {text[position : position + 20]!r}")
        return skip(position + 1)

    position, found, decoder = skip(0), [], json.JSONDecoder()
    for fence in FENCES:
        if text.startswith(fence, position):
            position = skip(position + len(fence))
            break
    position = expect(position, "[")
    while text[position] != "]":
        if found:
            position = expect(position, ",")
        position, literal = expect(position, "{"), None
        while True:
            name, position = string_literal(text, position)
            position = expect(skip(position), ":")
            if "".join(char for char, _, _ in name) == "text_content":
                opening = position
                characters, position = string_literal(text, position)
                literal = characters, opening, position - 1
            else:
                _, position = decoder.raw_decode(text, position)
            position = skip(position)
            if text[position] == "}":
                break
            position = expect(position, ",")
        found.append(literal)
        position = skip(position + 1)
    return found


def split_words(literal):
    """[(word, start, stop)]: str.split() of the text, with the stretch of the answer that writes each word."""
    text, position, found = "".join(char for char, _, _ in literal), 0, []
    for word in text.split():
        while text[position].isspace():
            position += 1
        if not text.startswith(word, position):
            raise ValueError(f"The words of {text!r} were not found in order")
        found.append((word, literal[position][1], literal[position + len(word) - 1][2]))
        position += len(word)
    return found


def answer_words(record, tokenizer, protocol):
    """Every word of an answer, as protocol.parse_answer gives them, with literal and token spans."""
    parsed = protocol.parse_answer(record)
    if not parsed["words"]:
        return []
    text = record["answer"].removeprefix(protocol.PROMPT["answer_prefix"])
    pieces = token_bytes(tokenizer, record["token_ids"][:-1])  # a parsed answer ends with the end token
    if b"".join(pieces) != text.encode():
        raise ValueError(f"{record['id']}: the token ids do not spell the recorded answer")
    owner = [index for index, piece in enumerate(pieces) for _ in piece]  # token of every byte
    offsets = [0]
    for char in text:
        offsets.append(offsets[-1] + len(char.encode()))

    def tokens(start, stop):
        return sorted(set(owner[offsets[start] : offsets[stop]]))

    found = []
    for entry, (literal, opening, closing) in enumerate(text_literals(text)):
        words = split_words(literal)
        for number, (word, start, stop) in enumerate(words):
            inside = tokens(start, stop)
            quoted = set(inside)
            if number == 0:
                quoted.update(tokens(opening, opening + 1))
            if number == len(words) - 1:
                quoted.update(tokens(closing, closing + 1))
            found.append(
                {
                    "text": word,
                    "entry": entry,
                    "first_in_entry": number == 0,
                    "last_in_entry": number == len(words) - 1,
                    "literal": text[start:stop],
                    "spans": {"quoted": sorted(quoted), "word": inside},
                }
            )
    if [word["text"] for word in found] != [word["text"] for word in parsed["words"]]:
        raise ValueError(f"{record['id']}: the walked words are not those of the frozen parser")
    return [{**word, "polygon": given["polygon"]} for word, given in zip(found, parsed["words"])]


def choose(found, conditioning):
    """predicted_manifest.choose_words, keeping the tokens: placed, exact repetitions once, eligible, at most 32."""
    unique, seen = [], set()
    for word in found:
        if word["polygon"] is not None:
            key = word["text"], tuple(map(tuple, word["polygon"]))
            if key not in seen:
                seen.add(key)
                unique.append(word)
    return [item for item, _ in select_instances(unique, conditioning, GRID)]


def candidates(record, instances, tokenizer):
    """The used candidates of one image with their spans; raises unless they are exactly `instances`."""
    modules = frozen.phase1()
    conditioning = text_config(frozen.load_oracle().CELLS[frozen.CELL])
    found = answer_words(record, tokenizer, modules["protocol"])
    kept = choose(found, conditioning)
    parsed = modules["protocol"].parse_answer(record)["words"]
    for wanted in (instances, modules["predicted_manifest"].choose_words(parsed, conditioning)[0]):
        if [{"text": word["text"], "polygon": word["polygon"]} for word in kept] != wanted:
            raise ValueError(f"{record['id']}: the candidates are not those of the frozen file")
    for word in kept:
        problem = span_problem(word, record["token_ids"], tokenizer)
        if problem:
            raise ValueError(f"{record['id']}: {word['text']!r}: {problem}")
    return kept


def written(tokens, token_ids, tokenizer):
    return b"".join(token_bytes(tokenizer, [token_ids[index] for index in tokens])).decode(errors="replace")


def span_problem(word, token_ids, tokenizer):
    """U3 without the walk of the answer: the spans, decoded, against the candidate string. None if all is well.

    The interval's text (its literal, unescaped) is the candidate string; the decoded tokens hold the whole interval,
    and under `quoted` also the quotes at the edges of the entry. They may hold neighbouring characters, but no token
    is there without a reason: the first and the last one hold a part of the word or, under `quoted`, a quote.
    """
    inside, quoted = word["spans"]["word"], word["spans"]["quoted"]
    if json.loads(f'"{word["literal"]}"') != word["text"]:
        return "the text of the interval is not the candidate string"
    if not inside or inside != list(range(inside[0], inside[-1] + 1)):
        return "the interval is not covered by consecutive tokens"
    before, literal, after = written(inside, token_ids, tokenizer).partition(word["literal"])
    if not literal:
        return "the tokens do not cover the interval"
    first, last = (len(token_bytes(tokenizer, [token_ids[index]])[0]) for index in (inside[0], inside[-1]))
    if len(before.encode()) >= first or len(after.encode()) >= last:
        return "a token at the edge has no part of the word"
    extra = set(quoted) - set(inside)
    left, right = {i for i in extra if i < inside[0]}, {i for i in extra if i > inside[-1]}
    if not set(inside) <= set(quoted) or extra != left | right or len(left) > 1 or len(right) > 1:
        return "the quoted span is not the word and at most a token on each side"
    if (left and not word["first_in_entry"]) or (right and not word["last_in_entry"]):
        return "a quote belongs to a word inside an entry"
    for wanted, tokens, near in (
        (word["first_in_entry"], left, before),
        (word["last_in_entry"], right, after),
    ):
        if wanted and '"' not in (written(sorted(tokens), token_ids, tokenizer) if tokens else near):
            return "the quote is not covered"
    return None


def extract(rows, records, tokenizer):
    """({id: candidates}, report) of all images."""
    found, sizes = {}, {rule: Counter() for rule in RULES}
    neighbours, shared, gaps = {rule: Counter() for rule in RULES}, {rule: [] for rule in RULES}, []
    escaped, more, places = [], 0, Counter()
    for row in rows:
        record = records[row["id"]]
        kept = found[row["id"]] = candidates(record, row["instances"], tokenizer)
        for rule in RULES:
            owners = Counter(index for word in kept for index in word["spans"][rule])
            shared[rule] += [
                {"id": row["id"], "token": k, "words": [w["text"] for w in kept if k in w["spans"][rule]]}
                for k, count in owners.items()
                if count > 1
            ]
        for word in kept:
            place = {"id": row["id"], "text": word["text"]}
            for rule in RULES:
                tokens = word["spans"][rule]
                sizes[rule][len(tokens)] += 1
                if tokens != list(range(tokens[0], tokens[-1] + 1)):
                    gaps.append({**place, "rule": rule, "tokens": tokens})
                    continue
                before, _, after = written(tokens, record["token_ids"], tokenizer).partition(word["literal"])
                neighbours[rule][f"{before}[word]{after}"] += 1
                more += rule == "word" and bool(before or after)
            places[(word["first_in_entry"], word["last_in_entry"])] += 1
            if word["literal"] != word["text"]:
                escaped.append({**place, "literal": word["literal"]})
    names = {(True, True): "alone", (True, False): "first", (False, False): "inside", (False, True): "last"}
    return found, {
        "images": len(rows),
        "images_with_candidates": sum(bool(words) for words in found.values()),
        "candidates": sum(places.values()),
        "place_in_the_entry": {name: places[key] for key, name in names.items()},
        "tokens": {rule: sum(size * count for size, count in sizes[rule].items()) for rule in RULES},
        "tokens_per_word": {rule: {str(size): sizes[rule][size] for size in sorted(sizes[rule])} for rule in RULES},
        "tokens_of_two_candidates": shared,
        "word_spans_that_hold_neighbouring_characters": more,
        "what_the_spans_write": {rule: dict(neighbours[rule].most_common()) for rule in RULES},
        "spans_with_a_gap": gaps,
        "candidates_with_escapes": escaped,
        "longest_answer_with_candidates": max(
            (len(records[name]["token_ids"]) for name, words in found.items() if words), default=0
        ),
    }


def require_all(report):
    """The totals of Phase-1's cell; anything else means that this is not the frozen set."""
    counts = report["images"], report["candidates"]
    if counts != (frozen.IMAGES, frozen.CANDIDATES_USED):
        raise ValueError(f"Expected {frozen.IMAGES} images and {frozen.CANDIDATES_USED} candidates, found {counts}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=frozen.OUTPUT / "spans")
    args = parser.parse_args()
    rows, tokenizer = frozen.read_lines(frozen.CANDIDATES), frozen.load_tokenizer()
    found, report = extract(rows, frozen.load_records([row["id"] for row in rows]), tokenizer)
    require_all(report)
    template = text_config(frozen.load_oracle().CELLS[frozen.CELL])["template"]
    report["stock_tokens"] = sum(
        len(tokenizer(template.replace("{text}", word["text"]), add_special_tokens=False)["input_ids"])
        for words in found.values()
        for word in words
    )
    args.output.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"id": name, "candidates": words}, ensure_ascii=False) + "\n" for name, words in found.items()]
    frozen.write_atomic(args.output / "spans.jsonl", "".join(lines))
    frozen.write_json(args.output / "span_report.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
