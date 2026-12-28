"""The training forward of the native reader: prompt and answer in one pass with gradients, and the answer loss.

What the model gets is what NativeReader.read gives it: `encode` calls read itself, with language_model.generate
replaced for the call, and keeps the input embeddings (tokens and frozen vision features) and the temporal and spatial
indexes that generate would have received. Nothing of the template or the preprocessing is repeated here.

Sequence: P prompt tokens (system, <img>, 1024 image tokens, </img>, question, the supplied empty-thinking prefix), then
the n answer tokens, the last of which is the end-of-turn token. Positions P - 1 ... P + n - 2 predict the answer tokens
0 ... n - 1, and only they carry loss. Mask: native.create_block_causal_mask of the temporal indexes, as the native first
step builds it: positions with the same index (the image) see each other, everything else is causal. The answer continues
the temporal index one by one at spatial index (0, 0), as generate does (reference: ../grounded_kv/reading.py).

No autocast, bfloat16 base weights, float32 rotary frequencies, eval mode: the reading context of NativeReader.
"""

import contextlib
import json
import re
from dataclasses import dataclass

import torch
from torch.nn import functional
from torch.utils.checkpoint import checkpoint

import lora
import paths
from scalesr.models.text import current_device
from scalesr.third_party.sensenova_u1 import modeling_neo_chat as native

KINDS = ("syntax", "coordinate", "transcript")
ENTRY = re.compile(r'"bbox_2d": \[(\d+), (\d+), (\d+), (\d+)\], "text_content": "((?:[^"\\]|\\.)*)"')


@dataclass
class Example:
    embeddings: torch.Tensor  # [1, P, C], of the whole prompt, vision features included; no gradient (but: see encode)
    indexes: torch.Tensor  # [3, P]
    token_ids: list  # the n answer tokens, the end token included
    kinds: list  # one of KINDS per answer token, or None for token ids of unknown origin
    decisions: tuple = ()  # (place in token_ids, whether the text is empty) per entry, see decision_tokens

    @property
    def prompt_tokens(self):
        return self.embeddings.shape[1]


def answer_tokens(tokenizer, answer):
    """(token ids with the end token, kind of each).

    The answer is tokenized by itself, because it is generated after the tokens of the prefix. Kinds: a token with at
    least one character of a transcript (between the quotes of text_content) is "transcript"; else one with a digit of a
    coordinate is "coordinate"; everything else (brackets, names, quotes, white space, fence, end token) is "syntax".
    """
    kind_of = [0] * len(answer)
    entries = 0
    for match in ENTRY.finditer(answer):
        entries += 1
        for group, kind in ((1, 1), (2, 1), (3, 1), (4, 1), (5, 2)):
            for place in range(*match.span(group)):
                kind_of[place] = kind
    body = answer.removeprefix("```json\n").removesuffix("```")
    if entries != len(json.loads(body)):
        raise ValueError(f"The answer is not in the training format: {answer[:200]}")
    encoded = tokenizer(answer, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(encoded["input_ids"])
    if set(ids) & set(tokenizer.get_added_vocab().values()):
        raise ValueError(f"The answer contains the text of a special token: {answer[:200]}")
    kinds = [KINDS[max(kind_of[start:stop], default=0)] for start, stop in encoded["offset_mapping"]]
    return ids, kinds


def decision_tokens(tokenizer, answer):
    """[(place, abstains)]: for every entry the token that decides between writing a text and leaving it empty.

    It is the token that holds the opening quote of the entry's text: ` "` before a text, ` ""},` or ` ""}` for an empty
    one; both follow the same tokens. It is found by the character's place in the answer, not by token numbers, because a
    text that begins with a sign may share its first token with the quote (` "$`). See token_classes for what it counts as.
    """
    offsets = tokenizer(answer, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    found = []
    for match in ENTRY.finditer(answer):
        quote = match.start(5) - 1
        (place,) = [i for i, (start, stop) in enumerate(offsets) if start <= quote < stop]
        found.append((place, not match.group(5)))
    return found


def token_classes(example):
    """The class of every answer token when weights are given: KINDS, but a decision token is "decision" and nothing else,
    also if it holds the first sign of a text. Without weights the classes are example.kinds, as in the first run."""
    classes = list(example.kinds)
    for place, _ in example.decisions:
        classes[place] = "decision"
    return classes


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


@contextlib.contextmanager
def recorded_features(model):
    """Yields a dictionary that receives the inputs and the output of the vision features of a reading."""
    if "extract_feature" in vars(model):
        raise RuntimeError("extract_feature is replaced already")
    original, found = model.extract_feature, {}

    def record(pixel_values, grid_hw=None, **others):
        found.update(pixels=pixel_values, grid=grid_hw, features=original(pixel_values, grid_hw=grid_hw, **others))
        return found["features"]

    model.extract_feature = record
    try:
        yield found
    finally:
        del model.extract_feature


def with_vision_gradient(reader, embeddings, indexes, seen):
    """The prompt embeddings with the vision features computed again, now with gradients, in their places.

    The image tokens are the prompt positions that share one temporal index; that the recorded features are exactly
    what the reading put there is checked.
    """
    _, place, count = indexes[0].unique_consecutive(return_inverse=True, return_counts=True)
    image = count[place] > 1
    old = seen["features"].reshape(-1, embeddings.shape[-1])
    if int(image.sum()) != len(old) or not torch.equal(embeddings[0, image], old):
        raise RuntimeError("The vision features are not where the prompt has its image")
    with reading_context(reader):
        features = reader.model.extract_feature(seen["pixels"].clone(), grid_hw=seen["grid"].clone())
    return embeddings.index_put((torch.zeros_like(place[image]), image.nonzero()[:, 0]), features.reshape(old.shape))


def encode(reader, image, answer=None, token_ids=None):
    """The Example of a 512x512 image with a target answer, or with recorded token ids (the end token included).

    If layers of the vision model are trained (lora.trains_vision) and gradients are switched on, the embeddings carry
    the graph of the vision features: such an Example serves one backward pass.
    """
    if image.size != (512, 512):
        raise ValueError(f"Expected a 512x512 image, not {image.size}")
    if (answer is None) == (token_ids is None):
        raise ValueError("Give an answer or token ids")
    end, decisions = reader.native.eos, ()
    if answer is not None:
        decisions = tuple(decision_tokens(reader.tokenizer, answer))
        token_ids, kinds = answer_tokens(reader.tokenizer, answer)
        token_ids, kinds = [*token_ids, end], [*kinds, "syntax"]
    else:
        token_ids, kinds = list(token_ids), [None] * len(token_ids)
    protocol, found = paths.phase1("protocol"), {}

    def capture(*, inputs_embeds, indexes, attention_mask, do_sample, **others):
        if do_sample or not bool(attention_mask.all()) or inputs_embeds.shape[0] != 1:
            raise ValueError("Not the frozen protocol")
        found.update(embeddings=inputs_embeds, indexes=indexes)
        return torch.tensor([[end]])

    vision = torch.is_grad_enabled() and lora.trains_vision(reader.model)
    with replaced_generate(reader.model, capture), recorded_features(reader.model) if vision else contextlib.nullcontext() as seen:
        reader.native.read(image, **{**protocol.PROMPT, "reader_scale": protocol.reader_scale()})
    # Made under inference mode: only a copy made outside of it can take part in a forward with gradients.
    embeddings, indexes = found["embeddings"].clone(), found["indexes"].clone()
    if int(indexes[0, -1]) != int(indexes[0].max()):
        raise RuntimeError("The last prompt token does not have the highest index")
    if vision:
        embeddings = with_vision_gradient(reader, embeddings, indexes, seen)
    return Example(embeddings, indexes, token_ids, kinds, decisions)


@contextlib.contextmanager
def reading_context(reader):
    """What NativeReader.read sets up around the model, without inference mode."""
    loader = paths.phase1("loader")
    with (
        current_device(reader.device),
        torch.autocast(reader.device.type, enabled=False),
        loader.native_rotary(reader.model, reader.native.frequencies),
    ):
        yield


@contextlib.contextmanager
def checkpointed_layers(reader):
    """Every decoder layer keeps only its input and is run again in backward, in the reading context again.

    The context matters: backward runs after the caller has left it, and the rotary frequencies would be other ones.
    """
    layers = reader.model.language_model.model.layers

    def wrap(original):
        def run(*args, **kwargs):
            return checkpoint(
                original,
                *args,
                use_reentrant=False,
                preserve_rng_state=False,  # nothing is random: no dropout, eval mode
                context_fn=lambda: (contextlib.nullcontext(), reading_context(reader)),
                **kwargs,
            )

        return run

    for layer in layers:
        if "forward" in vars(layer):
            raise RuntimeError("The forward of a layer is replaced already")
    try:
        for layer in layers:
            layer.forward = wrap(layer.forward)
        yield
    finally:
        for layer in layers:
            vars(layer).pop("forward", None)


def answer_loss(reader, example, answer_head=True, checkpointing=True, weights=None):
    """(loss, parts): the mean cross-entropy of the answer tokens, with gradients if they are switched on.

    weights: {class: weight} for the weighted mean, sum(w * loss) / sum(w), of an answer, with the four classes of
    token_classes; None is the plain mean, with the three KINDS.

    answer_head: logits of the predicting positions only. checkpointing: see checkpointed_layers. Neither changes a
    number. parts: tokens; loss_sum and count per class; predicted, recorded_logits, highest_logits per answer token;
    decisions: (loss, right, abstains) per decision token. All losses in parts are unweighted.
    """
    model = reader.model
    if model.training or model.language_model.training:
        raise RuntimeError("The model must stay in eval mode")
    language, device = model.language_model, example.embeddings.device
    prompt, count = example.prompt_tokens, len(example.token_ids)
    if not count or example.token_ids[-1] != reader.native.eos:
        raise ValueError("An answer ends with the end token")
    names = KINDS if weights is None else (*KINDS, "decision")
    classes = example.kinds if weights is None else token_classes(example)
    if weights is not None and sum(map(classes.count, names)) != count:
        raise RuntimeError("The four classes do not divide the answer")
    ids = torch.tensor([example.token_ids], device=device)
    last = int(example.indexes[0, -1])
    temporal = torch.arange(last + 1, last + 1 + count, device=device)
    zeros = torch.zeros_like(temporal)
    indexes = torch.cat((example.indexes, torch.stack([temporal, zeros, zeros])), 1)
    # On the CPU: upstream mixes CPU scalars into torch.where (scalesr/models/text.py, encode_prompt).
    mask = native.create_block_causal_mask(indexes[0].cpu()).to(device)
    positions = torch.arange(prompt - 1, prompt - 1 + count, device=device)
    layers = checkpointed_layers(reader) if checkpointing and torch.is_grad_enabled() else contextlib.nullcontext()
    with reading_context(reader), layers:
        with torch.no_grad():
            answer = language.get_input_embeddings()(ids).to(example.embeddings.dtype)
        logits = language(
            inputs_embeds=torch.cat((example.embeddings, answer), 1),
            indexes=indexes,
            attention_mask={"full_attention": mask},
            use_cache=False,
            logits_to_keep=positions if answer_head else 0,
        ).logits[0]
        logits = (logits if answer_head else logits[positions]).float()
        losses = functional.cross_entropy(logits, ids[0], reduction="none")
        if weights is None:
            loss = losses.mean()
        else:
            each = torch.tensor([weights[name] for name in classes], device=device, dtype=losses.dtype)
            loss = (each * losses).sum() / each.sum()
    with torch.no_grad():
        highest, predicted = logits.max(1)
        recorded = logits.gather(1, ids[0][:, None])[:, 0]
        table = torch.stack((losses, highest, recorded)).double().tolist()
        predicted = predicted.tolist()
    parts = {
        "tokens": count,
        "loss_sum": {name: sum(v for v, k in zip(table[0], classes) if k == name) for name in names},
        "count": {name: classes.count(name) for name in names},
        "decisions": [(table[0][i], predicted[i] == example.token_ids[i], empty) for i, empty in example.decisions],
        "predicted": predicted,
        "highest_logits": table[1],
        "recorded_logits": table[2],
    }
    return loss, parts
