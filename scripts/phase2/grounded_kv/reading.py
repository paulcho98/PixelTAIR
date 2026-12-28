"""The reader's recorded answer, teacher-forced through the understanding stream.

Phase-1's NativeReader.read builds the prompt, the pixels, the image features and the indexes and calls
language_model.generate. Here read itself is called, unchanged, and only language_model.generate is replaced for the
duration of the call. So everything before it is the frozen protocol by construction, and the forced pass runs in the
reader's own context: native float32 rotary frequencies, no autocast, inference mode.

Sequence: P prompt tokens (chat template, 1024 image tokens, question, answer prefix), then the n recorded tokens,
the end token included.
1. The prompt as in generate's first step: temporal indexes from get_thw_indexes (text counts up, all image tokens
   share one index), block-causal mask (image tokens see each other), logits of the last position only.
2. All n recorded tokens in one pass on that cache: temporal indexes last + 1 ... last + n, spatial (0, 0), causal
   mask; generate feeds them one by one with the same indexes.
The logits of the last prompt token predict recorded token 0, those of recorded token j predict token j + 1.
"""

import contextlib
from dataclasses import dataclass

import torch
from PIL import Image

GREY = (128, 128, 128)


@dataclass
class ForcedReading:
    record: dict  # what NativeReader.read returned
    first_index: int  # temporal index of recorded token 0
    keys: list  # per layer [heads, n, D], as cached: after the rotary rotation
    values: list
    predicted: list  # the most probable token at each of the n positions
    tied: list  # whether the recorded token has the highest logit, alone or not
    recorded_logits: list  # of the recorded token, and the highest one, at each position
    highest_logits: list
    prompt: list  # per layer (keys, values) of the prompt if asked for, else empty

    def agreement(self):
        wanted = self.record["token_ids"]
        return {
            "positions": len(wanted),
            "agree": sum(a == b for a, b in zip(self.predicted, wanted)),
            "agree_counting_ties": sum(self.tied),
        }


def grey_image():
    return Image.new("RGB", (512, 512), GREY)


@contextlib.contextmanager
def replaced_generate(model, function):
    language = model.language_model
    if "generate" in vars(language):
        raise RuntimeError("generate is replaced already")
    language.generate = function
    try:
        yield
    finally:
        del language.generate


def decoding(protocol):
    return {**protocol.PROMPT, "reader_scale": protocol.reader_scale()}


def forced_mask(prompt, count, device):
    """Additive mask [1, 1, count, prompt + count]: the whole prompt and the answer so far."""
    mask = torch.zeros(1, 1, count, prompt + count, device=device)
    mask[..., prompt:] = torch.full((count, count), -torch.inf, device=device).triu(1)
    return mask


def teacher_forced(reader, image, token_ids, protocol, shift=0, keep_prompt=False):
    """image: the 512x512 image as Phase-1 gave it to the reader. shift is added to every temporal index (U4)."""
    model, found, count = reader.model, {}, len(token_ids)
    language = model.language_model
    if not count or count > protocol.PROMPT["max_new_tokens"]:
        raise ValueError(f"{count} recorded tokens")

    def forced(*, inputs_embeds, indexes, attention_mask, do_sample, **others):
        if do_sample or not bool(attention_mask.all()):
            raise ValueError("Not the frozen protocol")
        prompt, device = inputs_embeds.shape[1], inputs_embeds.device
        indexes = indexes.clone()
        indexes[0] += shift
        last = int(indexes[0].max())
        if int(indexes[0, -1]) != last:
            raise RuntimeError("The last prompt token does not have the highest index")
        first = language(
            inputs_embeds=inputs_embeds,
            indexes=indexes,
            attention_mask=attention_mask,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = first.past_key_values
        ids = torch.tensor([token_ids], device=device)
        temporal = torch.arange(last + 1, last + 1 + count, device=device)
        zeros = torch.zeros_like(temporal)
        rest = language(
            input_ids=ids,
            indexes=torch.stack([temporal, zeros, zeros]),
            attention_mask={"full_attention": forced_mask(prompt, count, device)},
            past_key_values=cache,
            use_cache=True,
        )
        logits = torch.cat((first.logits[0, -1:], rest.logits[0, :-1])).float()
        recorded = logits.gather(1, ids[0][:, None])[:, 0]
        layers = [(layer.keys[0], layer.values[0]) for layer in cache.layers]
        if any(key.shape[1] != prompt + count for key, _ in layers):
            raise RuntimeError("The cache does not hold the whole sequence")
        found.update(
            first_index=last + 1,
            keys=[key[:, prompt:].clone() for key, _ in layers],
            values=[value[:, prompt:].clone() for _, value in layers],
            predicted=logits.argmax(1).tolist(),
            tied=(recorded == logits.max(1).values).tolist(),
            recorded_logits=recorded.tolist(),
            highest_logits=logits.max(1).values.tolist(),
            prompt=[(key[:, :prompt].clone(), value[:, :prompt].clone()) for key, value in layers]
            if keep_prompt
            else [],
        )
        return ids

    with replaced_generate(model, forced):
        record = reader.read(image, **decoding(protocol))
    if record["token_ids"] != list(token_ids):
        raise RuntimeError("The forced tokens did not come back")
    return ForcedReading(record=record, **found)


def generated_with_cache(reader, image, protocol, **options):
    """A real reading, and per layer the (keys, values) [heads, P + n - 1, D] that generate cached: token by token."""
    model, found = reader.model, {}
    original = model.language_model.generate

    def kept(**inputs):
        output = original(**inputs, return_dict_in_generate=True)
        found["layers"] = [(layer.keys[0], layer.values[0]) for layer in output.past_key_values.layers]
        return output.sequences

    with replaced_generate(model, kept):
        record = reader.read(image, **{**decoding(protocol), **options})
    return record, found["layers"]


def prompt_differences(record, recorded):
    """{field: [recorded, now]} of what does not fit the recorded reading (U1, but for the hash of the image)."""
    names = ("prompt_tokens", "image_tokens", "image_size", "answer", "finished", "new_tokens")
    return {name: [recorded[name], record[name]] for name in names if record[name] != recorded[name]}
