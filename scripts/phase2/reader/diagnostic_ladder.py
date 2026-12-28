"""The true answer, teacher-forced, under five versions of the image: harsh, mild, bicubic_only, clean and blank.

Forward passes only. The target is that of the in-training validation (labels.target of the manifest's words), the loss that
of training (forward.encode, forward.answer_loss); a hook on the head reads the logits of the answer positions, so that
the loss of every single token is known. Their sum must be answer_loss's own.
blank: 512x512 of uniform mid-grey (128): what the model expects of a word from the layout in the target, the words
before it and its own language habits, without any picture of it.
A word's transcript tokens are those forward.answer_tokens calls "transcript" (at least one character of the word).
"""

import paths  # first: it puts this tree on the path

import numpy as np
import torch
from torch.nn import functional

import forward
import labels
import scoring

INPUTS = ("harsh", "mild", "bicubic_only", "clean", "blank")  # of the part input_ladder
PREVIEW = "preview"  # a part of its own (input_ladder_preview), so that finished ladders stay as they are
ORDER = ("harsh", PREVIEW, *INPUTS[1:])  # in the tables
DRAWS = 2000
TITLES = {"harsh": "harsh", "preview": "preview", "mild": "mild", "bicubic_only": "bicubic only", "clean": "clean", "blank": "blank"}


def target_of(row):
    """labels.target of a manifest row, as train.Panel makes it."""
    return labels.target([{"text": item["text"], "polygon": np.asarray(item["polygon"], dtype=np.float32).reshape(16, 2)}
                          for item in row["instances"]])  # fmt: skip


def losses(reader, image, answer):
    """{"mean", "token_ids", "kinds", "loss" and "predicted" per token} of the answer (end token included)."""
    seen = {}
    example = forward.encode(reader, image, answer)
    handle = reader.model.language_model.lm_head.register_forward_hook(lambda module, inputs, output: seen.update(logits=output))
    try:
        with torch.no_grad():
            mean, parts = forward.answer_loss(reader, example)
            logits = seen["logits"].reshape(-1, seen["logits"].shape[-1]).float()
            if len(logits) != len(example.token_ids):
                raise RuntimeError("The head did not see the answer positions only")
            each = functional.cross_entropy(logits, torch.tensor(example.token_ids, device=logits.device), reduction="none").tolist()
    finally:
        handle.remove()
    if abs(sum(each) - sum(parts["loss_sum"].values())) > 1e-6 * max(1, sum(each)):
        raise RuntimeError("The losses per token are not those of answer_loss")
    return {"mean": float(mean), "token_ids": example.token_ids, "kinds": example.kinds, "loss": each, "predicted": parts["predicted"]}


def read_row(reader, row, images, names=INPUTS):
    """images: {input: PIL image}"""
    target = target_of(row)
    if target.answer is None:
        return {"without_target": target.quarantine}
    return {name: losses(reader, images[name], target.answer) for name in names}


# ---------------------------------------------------------------- tables (CPU)


def joined(records, previews):
    """The records of input_ladder with the preview as a sixth input; both must have scored the same tokens."""
    if records.keys() != previews.keys():
        raise RuntimeError("The two parts are not of the same images")
    for name, record in records.items():
        if record.get("without_target") != previews[name].get("without_target"):
            raise RuntimeError(f"{name}: a target in one part only")
        if "without_target" not in record and any(record["harsh"][key] != previews[name][PREVIEW][key] for key in ("token_ids", "kinds")):
            raise RuntimeError(f"{name}: the two parts have other target tokens")
    return {name: {**record, **previews[name]} for name, record in records.items()}


def inputs_in(record):
    return [name for name in ORDER if name in record or f"{name}_loss" in record]


def word_tokens(tokenizer, answer):
    """The transcript tokens of every entry of a target answer, in its order."""
    offsets = tokenizer(answer, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    return [[n for n, (a, b) in enumerate(offsets) if a < match.end(5) and b > match.start(5)] for match in forward.ENTRY.finditer(answer)]


def collect(rows, records, tokenizer):
    """(words, tokens per image, {id: reason} without target). A word: its place, height and per input the summed loss
    of its transcript tokens and whether each of them is the most likely token."""
    words, classes, without = [], [], {}
    for row in rows:
        record = records[row["id"]]
        if "without_target" in record:
            without[row["id"]] = record["without_target"]
            continue
        target = target_of(row)
        places = word_tokens(tokenizer, target.answer)
        kinds, names = record["harsh"]["kinds"], inputs_in(record)
        if sorted(n for place in places for n in place) != [n for n, kind in enumerate(kinds) if kind == "transcript"]:
            raise RuntimeError(f"{row['id']}: the words do not cover the transcript tokens")
        for entry, place in zip(target.records, places, strict=True):
            height, size = scoring.size_of(row["instances"][entry["index"]]["polygon"])
            word = {"id": row["id"], "index": entry["index"], "text": entry["text"], "height": height, "size": size, "tokens": len(place)}
            for name in names:
                part = record[name]
                word[f"{name}_loss"] = sum(part["loss"][n] for n in place)
                word[f"{name}_mean"] = word[f"{name}_loss"] / len(place)
                word[f"{name}_exact"] = all(part["predicted"][n] == part["token_ids"][n] for n in place)
            words.append(word)
        for name in names:
            for kind in forward.KINDS:
                each = [value for value, k in zip(record[name]["loss"], kinds) if k == kind]
                classes.append({"id": row["id"], "input": name, "kind": kind, "loss": sum(each), "tokens": len(each)})
    return words, classes, without


def sizes():
    strata = scoring.conventions().STRATA
    return {"all": strata, scoring.BELOW_32: strata[:3], **{name: (name,) for name in strata}}


def interval(first, second, tokens, ids):
    """(sum(first) - sum(second)) / sum(tokens) with a 95 % interval from drawing the images anew."""
    names = sorted(set(ids))
    if not names:
        return None, None, None
    place = {name: n for n, name in enumerate(names)}
    table = np.zeros((len(names), 2))
    for a, b, count, name in zip(first, second, tokens, ids):
        table[place[name]] += (a - b, count)
    drawn = table[np.random.default_rng(0).integers(0, len(names), (DRAWS, len(names)))].sum(1)
    low, high = np.percentile(drawn[:, 0] / drawn[:, 1], [2.5, 97.5])
    total = table.sum(0)
    return float(total[0] / total[1]), float(low), float(high)


def table(words, classes):
    """[{input, size, words, tokens, transcript_nll, below_blank (with interval), exact, ...}]"""
    lines = []
    for name in inputs_in(words[0]):
        for size, strata in sizes().items():
            part = [word for word in words if word["size"] in strata]
            tokens = sum(word["tokens"] for word in part)
            line = {"input": name, "size": size, "words": len(part), "tokens": tokens}
            line["transcript_nll"] = sum(word[f"{name}_loss"] for word in part) / tokens if tokens else None
            line["below_blank"], line["below_blank_low"], line["below_blank_high"] = interval(
                [w["blank_loss"] for w in part], [w[f"{name}_loss"] for w in part], [w["tokens"] for w in part], [w["id"] for w in part])  # fmt: skip
            line["teacher_forced_exact"] = sum(word[f"{name}_exact"] for word in part) / len(part) if part else None
            for kind in ("coordinate", "syntax"):  # of the whole answer: they have no word height
                own = [c for c in classes if c["input"] == name and c["kind"] == kind] if size == "all" else []
                count = sum(c["tokens"] for c in own)
                line[f"{kind}_nll"] = sum(c["loss"] for c in own) / count if count else None
            lines.append(line)
    for line in lines:
        clean = next(x for x in lines if x["input"] == "clean" and x["size"] == line["size"])
        gap = clean["below_blank"]
        line["share_of_the_way_to_clean"] = line["below_blank"] / gap if gap and gap > 0 else None
    return lines


def compare_models(first, second, name):
    """Transcript loss per token of the first model minus the second on one input, with its interval (same words)."""
    if [(w["id"], w["index"], w["tokens"]) for w in first] != [(w["id"], w["index"], w["tokens"]) for w in second]:
        raise RuntimeError("The two models were not given the same words")
    return interval([w[f"{name}_loss"] for w in first], [w[f"{name}_loss"] for w in second], [w["tokens"] for w in first], [w["id"] for w in first])


def compare_inputs(words, first, second, size="all"):
    """Transcript loss per token under the first input minus that under the second (positive: the second is better)."""
    part = [word for word in words if word["size"] in sizes()[size]]
    return interval([w[f"{first}_loss"] for w in part], [w[f"{second}_loss"] for w in part], [w["tokens"] for w in part], [w["id"] for w in part])


def start_height(lines, name):
    """The smallest height bin from which on the input is above chance (interval above 0) and at least halfway from blank to
    clean, in this and every larger bin with words; None if in no bin."""
    found = None
    for size in reversed(scoring.conventions().STRATA):
        line = next(x for x in lines if x["input"] == name and x["size"] == size)
        if not line["words"]:
            continue
        share = line["share_of_the_way_to_clean"]
        if not line["below_blank_low"] > 0 or share is None or share < 0.5:
            break
        found = size
    return found
