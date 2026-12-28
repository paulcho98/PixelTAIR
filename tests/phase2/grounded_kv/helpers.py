"""The miniature random model of tests/pixeltair, with recorded readings that were written by hand."""

import contextlib
import functools
import json
import tempfile
import types
from pathlib import Path

import arms
import frozen
import numpy as np
import spans
import torch
from forward import narrow_decoder
from PIL import Image
from tiny import build
from transformers import LogitsProcessor

torch.set_num_threads(4)
FOLDER = Path(tempfile.gettempdir())
PREFIX = "<think>\n\n</think>\n\n"
ANSWERS = {
    "Canon_1_x4_1_crop_0": '```json\n[\n\t{"bbox_2d": [100, 60, 700, 200], "text_content": "24 HOURS"},\n'
    '\t{"bbox_2d": [50, 500, 420, 640], "text_content": "a\\"b\\\\c"}\n]\n```',
    "Canon_2_x4_1_crop_0": '[{"text_content": " Caf\\u00e9 OPEN ", "bbox_2d": [300, 300, 900, 420]}]',
    "Canon_3_x4_1_crop_0": "[]",
}


def raises(function, text, kind=(ValueError, RuntimeError, TypeError)):
    try:
        function()
    except kind as error:
        assert text in str(error), error
    else:
        raise AssertionError(f"Expected an error: {text}")


@contextlib.contextmanager
def changed(owner, name, value):
    before = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, before)


def new_folder(name):
    return Path(tempfile.mkdtemp(prefix=f"grounded_kv_{name}_", dir=FOLDER))


tokenizer = functools.lru_cache(maxsize=1)(frozen.load_tokenizer)


def record(name, answer, **more):
    ids = tokenizer()(answer, add_special_tokens=False)["input_ids"] + [tokenizer().convert_tokens_to_ids("<|im_end|>")]
    return {"id": name, "answer": PREFIX + answer, "token_ids": ids, "finished": True, "new_tokens": len(ids),
            "prompt_tokens": 1112, "image_tokens": 1024, "image_size": [1024, 1024], **more}  # fmt: skip


def chosen(value):
    from scalesr.instances import text_config

    modules = frozen.phase1()
    words = modules["protocol"].parse_answer(value)["words"]
    conditioning = text_config(frozen.load_oracle().CELLS["C4"])
    return modules["predicted_manifest"].choose_words(words, conditioning)[0]


@functools.lru_cache(maxsize=1)
def files():
    folder = new_folder("model")
    base, weights = build(folder)
    rows, records, found = [], {}, {}
    low_quality = frozen.phase1()["low_quality_inputs"].low_quality
    for number, (name, answer) in enumerate(ANSWERS.items()):
        pixels = np.random.default_rng(number).integers(0, 256, (16, 16, 3), dtype=np.uint8)
        path = folder / f"{name}.png"
        Image.fromarray(pixels).resize((128, 128)).save(path)
        records[name] = record(name, answer, image_sha256=arms.pixels_sha256(low_quality(path)))
        rows.append({"id": name, "lq": str(path), "hq": str(path), "evaluator_filename": f"{name}.png",
                     "instances": chosen(records[name])})  # fmt: skip
        found[name] = spans.candidates(records[name], rows[-1]["instances"], tokenizer())
    first, second, _ = ANSWERS
    (folder / "candidates.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return types.SimpleNamespace(folder=folder, base=base, weights=weights, rows=rows, records=records,
                                 candidates=found, donors={first: second, second: first}, first=first, second=second)  # fmt: skip


def prober():
    """A fresh model: some tests change it."""
    found = files()
    narrow_decoder()
    pipe, reader = arms.load_pipeline(found.weights, "cpu", found.base)
    rows = {row["id"]: row for row in found.rows}
    return arms.Prober(pipe, reader, rows, dict(found.records), dict(found.candidates), dict(found.donors))


@functools.lru_cache(maxsize=1)
def shared_prober():
    return prober()


def in_float32(value):
    """The understanding layers in float32, so that indexes and masks are compared without rounding noise."""
    language = value.pipe.model.language_model
    language.model.layers.float()
    language.model.norm.float()
    language.lm_head.float()
    for layer in language.model.layers:  # the restoration path's frequencies stay as load_model rounds them
        for module in (layer.self_attn.rotary_emb, layer.self_attn.rotary_emb_hw):
            module.inv_freq = module.inv_freq.to(torch.bfloat16)
    return value


class Forced(LogitsProcessor):
    """Makes generate produce given tokens, and keeps the logits that it saw."""

    def __init__(self, ids):
        self.ids, self.seen = list(ids), []

    def __call__(self, input_ids, scores):
        step = len(self.seen)
        self.seen.append(scores[0].clone())
        result = torch.full_like(scores, -torch.inf)
        result[0, self.ids[step]] = 0
        return result
