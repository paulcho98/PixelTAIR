"""Confidence of a free-decoded answer: per generated token, and from that per predicted word.

The decoding is the existing one, not a copy: read_with_scores calls reading.read_image and looks on through a forward
hook, as reading.observed does. The hook sees the logits from which token n was chosen (pass n) and changes nothing.
For each token: the log-probability of the token under the softmax of those logits (temperature 1, natural logarithm)
and the entropy (nats) of the whole next-token distribution.

A token belongs to a word's text if it holds at least one character of the word (the quotes around the string, and
the token that ends it, are no characters of the word; a token that holds both, such as '."', counts). It belongs to the
box if it holds a digit of one of the four coordinates. An entry of several words is split as Phase-1's parser splits it:
its words have their own text tokens and share the box tokens.
"""

import codecs
import json
import math
import re

import paths  # first: it puts this tree on the path

import torch

import reading

TOP = 8


def read_with_scores(reader, image, **overrides):
    """The record of reading.read_image plus "scores": log_probability, entropy, second (that of the best other token)."""
    passes = []

    def after(module, inputs, output):
        values = torch.log_softmax(output.logits[0, -1].float(), dim=-1)
        top = values.topk(min(TOP, len(values)))
        passes.append((top.values, top.indices, -torch.special.xlogy(values.exp(), values.exp()).sum()))

    handle = reader.model.language_model.register_forward_hook(after)
    try:
        record = reading.read_image(reader, image, **overrides)
    finally:
        handle.remove()
    tokens = record["token_ids"]
    if len(passes) != len(tokens):
        raise RuntimeError(f"{len(passes)} forward passes for {len(tokens)} tokens: the scores cannot be assigned")
    scores = {"log_probability": [], "entropy": [], "second": []}
    for number, (token, (values, indexes, entropy)) in enumerate(zip(tokens, passes)):
        values, indexes = values.tolist(), indexes.tolist()
        if token not in indexes or values[indexes.index(token)] != values[0]:
            raise RuntimeError(f"Token {number} ({token}) is not the most likely one of its pass: not greedy decoding")
        if not math.isfinite(values[0]) or not math.isfinite(float(entropy)):
            raise RuntimeError(f"The scores of token {number} are not finite")
        scores["log_probability"].append(values[0])
        scores["second"].append(next(v for v, i in zip(values, indexes) if i != token))
        scores["entropy"].append(float(entropy))
    return {**record, "scores": scores}


# ---------------------------------------------------------------- tokens to characters


def token_spans(tokenizer, ids):
    """(text, [(start, stop) in characters of the text] per token). A character whose bytes lie in several tokens
    belongs to each of them."""
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

    byte_of = {char: value for value, char in bytes_to_unicode().items()}
    added = {number: text for text, number in tokenizer.get_added_vocab().items()}
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    text, spans = "", []
    for number, token in zip(ids, tokenizer.convert_ids_to_tokens(ids)):
        data = added[number].encode() if number in added else bytes(byte_of[char] for char in token)
        start = len(text)
        text += decoder.decode(data)
        spans.append((start, len(text) + bool(decoder.getstate()[0])))
    return text + decoder.decode(b"", True), spans


SCAN = re.compile(r'"(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?|[\[\]{}:,]', re.DOTALL)
CHARACTER = re.compile(r"\\u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}|\\u[0-9a-fA-F]{4}|\\.|.", re.DOTALL)


def entry_places(answer, start):
    """For every entry of an answer that Phase-1's parser accepts: (spans of the numbers, span between the quotes)."""
    tokens = [(m.group(), m.start(), m.end()) for m in SCAN.finditer(answer, start)]
    found, position = [], 0
    while position < len(tokens):
        text, begin, end = tokens[position]
        if text == "{":
            found.append({})
        elif text[0] == '"' and tokens[position + 1][0] == ":":
            key, position = json.loads(text), position + 2
            if key == "bbox_2d":
                numbers = []
                while tokens[position][0] != "]":
                    if tokens[position][0] not in ("[", ","):
                        numbers.append(tokens[position][1:])
                    position += 1
                found[-1][key] = numbers
            else:
                found[-1][key] = (tokens[position][1] + 1, tokens[position][2] - 1)
        position += 1
    return [(entry["bbox_2d"], entry["text_content"]) for entry in found]


def part_spans(answer, start, stop):
    """[(word, start, stop in the answer)] of the white-space separated words of a JSON string's inside."""
    characters = []
    for match in CHARACTER.finditer(answer, start, stop):
        for char in json.loads(f'"{match.group()}"'):
            characters.append((char, match.start(), match.end()))
    text = "".join(char for char, _, _ in characters)
    parts, place = [], 0
    for part in text.split():
        first = text.index(part, place)
        place = first + len(part)
        parts.append((part, characters[first][1], characters[place - 1][2]))
    return parts


def mean(values):
    return sum(values) / len(values)


def scored_words(tokenizer, image_id, record):
    """The words of reading.prediction, in the same order, each with its confidence. No words if it is not parsed."""
    predicted = reading.prediction(image_id, record)
    if not predicted["words"]:
        return predicted, []
    prefix = paths.phase1("protocol").PROMPT["answer_prefix"]
    text, spans = token_spans(tokenizer, record["token_ids"][:-1])  # a parsed answer is finished: the last is the end token
    if prefix + text != record["answer"]:
        raise RuntimeError(f"{image_id}: the tokens do not give the answer back")
    scores, found = record["scores"], []

    def holding(pieces):
        """The tokens with a character of one of the pieces."""
        return [n for n, (a, b) in enumerate(spans) if any(a < stop - len(prefix) and b > start - len(prefix) for start, stop in pieces)]

    def of(tokens, kind):
        chance, entropy = ([scores[key][n] for n in tokens] for key in ("log_probability", "entropy"))
        return {f"{kind}_tokens": len(tokens), f"{kind}_mean_log_probability": mean(chance),
                f"{kind}_minimum_log_probability": min(chance), f"{kind}_mean_entropy": mean(entropy),
                f"{kind}_first_log_probability": chance[0]}  # fmt: skip

    for numbers, (start, stop) in entry_places(record["answer"], len(prefix)):
        box = [float(record["answer"][a:b]) for a, b in numbers]
        for part, first, last in part_spans(record["answer"], start, stop):
            found.append({"text": part, "box_in_thousandths": box, **of(holding([(first, last)]), "text"), **of(holding(numbers), "box")})
    if [word["text"] for word in found] != [word["text"] for word in predicted["words"]]:
        raise RuntimeError(f"{image_id}: the words found by place are not those of the parser")
    return predicted, found
