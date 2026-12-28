"""A TextConditioner whose word keys and values come from outside; everything else is as in the stock one.

`InjectingConditioner(stock)` has the settings, the prompt and the attach point of the stock conditioner of the loaded
model. `branches` builds the same layout: the prompt prefix, then the words' tokens one after another; every image
token sees the prefix and the tokens of the words whose cells hold it. A provider gives the tokens of every word
and, per layer, their keys and values [1, heads, sum of tokens, D], already at their final positions.
"""

import contextlib
from dataclasses import dataclass

import torch

from scalesr.instances import select_instances
from scalesr.models.text import TextConditioner, encode_branches

SETTINGS = ("mode", "slot", "visibility", "position", "template", "max_instances", "dilate")


@dataclass
class GivenWords:
    """The words of ONE image, prepared before its restoration."""

    items: list  # [{"text", "polygon"}] in the order of the candidates
    token_ids: list  # per word
    layers: list  # per layer (keys, values)

    def __call__(self, conditioner, model, cache, items):
        if [(item["text"], item["polygon"]) for item in items] != [(i["text"], i["polygon"]) for i in self.items]:
            raise ValueError("The prepared words are not the ones that the model is conditioned on")
        return self.token_ids, self.layers


def stock_words(conditioner, model, cache, items):
    """Provider of the stock keys and values (each word encoded alone), for check U5."""
    token_ids = [conditioner.instance_tokens(item) for item in items]
    layers = []
    for pair in encode_branches(model, cache, conditioner.attach, token_ids):
        layers.append(
            tuple(
                torch.cat([tensor[k : k + 1, :, : len(ids)] for k, ids in enumerate(token_ids)], 2) for tensor in pair
            )
        )
    return token_ids, layers


class InjectingConditioner(TextConditioner):
    def __init__(self, stock, provider=None):
        if type(stock) is not TextConditioner:
            raise TypeError("The stock conditioner is needed")
        if stock.config["mode"] != "branch" or stock.config["visibility"] != "bind" or stock.config["position"]:
            raise ValueError("Only bind visibility without text.position is supported")
        self.__dict__.update(stock.__dict__)
        self.provider = provider

    def describe(self, instances, grid):
        used = [item for item, _ in select_instances(instances, self.config, grid)]
        if used and isinstance(self.provider, GivenWords):
            return used, self.provider(self, None, None, used)[0]
        return used, [self.instance_tokens(item) for item in used]

    def branches(self, model, selected, cache, length, grid):
        if len(selected) != 1:
            raise ValueError("Words are injected into one image at a time")
        if self.provider is None:
            raise ValueError("No words were prepared")
        items = [item for item, _ in selected[0]]
        token_ids, given = self.provider(self, model, cache, items)
        sizes = [len(ids) for ids in token_ids]
        if len(sizes) != len(items) or not all(sizes) or len(given) != len(cache):
            raise ValueError("Every word needs a token, and every layer keys and values")
        cells = torch.stack([torch.from_numpy(shown).flatten() for _, shown in selected[0]])  # [words, cells]
        owner = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))  # word of every column
        prefix = torch.ones(cells.shape[1], length, dtype=torch.bool)
        visible = torch.cat((prefix, cells[owner].T), 1)[None].to(cache[0][0].device)
        layers = []
        for old, new in zip(cache, given):
            for a, b in zip(old, new):
                wanted = (1, a.shape[1], sum(sizes), a.shape[3])
                if tuple(b.shape) != wanted or b.dtype != a.dtype or b.device != a.device:
                    raise ValueError(
                        f"Expected {wanted} {a.dtype} {a.device}, given {tuple(b.shape)} {b.dtype} {b.device}"
                    )
            layers.append(tuple(torch.cat((a, b), 2) for a, b in zip(old, new)))
        return layers, visible, None


@contextlib.contextmanager
def installed(model, conditioner):
    """The model is conditioned by this conditioner inside, and by the former one again afterwards."""
    before = model.conditioner
    model.conditioner = conditioner
    try:
        yield conditioner
    finally:
        model.conditioner = before
