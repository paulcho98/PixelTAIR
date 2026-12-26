from contextlib import nullcontext
from types import SimpleNamespace

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import DynamicCache

from scalesr.instances import select_instances
from scalesr.models.slr import FastSLR, rotate
from scalesr.third_party.sensenova_u1 import modeling_neo_chat as native

THINK_START = "<think>\n\n"
THINK_END = "</think>\n\n<img>"


def build_query(model, prompt, append=THINK_START + THINK_END):
    return model._build_t2i_query(prompt, native.SYSTEM_MESSAGE_FOR_GEN, append)


def prompt_device(model):
    return model.language_model.model.embed_tokens.weight.device


def current_device(device):
    """Upstream code may create scalars that only the current CUDA device reads correctly."""
    return torch.cuda.device(device) if device.type == "cuda" else nullcontext()


def checked_mask(mask):
    """The additive attention mask, if it is causal: each token sees itself and all before it."""
    rows, columns = mask.shape[-2:]
    shown = torch.ones(rows, columns, dtype=torch.bool, device=mask.device).tril(columns - rows)
    if not ((mask == 0) == shown).all() or not ((mask == -torch.inf) == ~shown).all():
        raise RuntimeError(f"The attention mask of the prompt is corrupted on {mask.device}")
    return mask


def encode_prompt(model, prompt_ids):
    device = prompt_ids.device
    with current_device(device):
        text_index = torch.arange(prompt_ids.shape[1], device=device)
        zeros = torch.zeros_like(text_index)
        # Built on the CPU: upstream calls torch.where with two CPU scalars, which reads garbage if
        # the condition is on another GPU than the current one (PyTorch 2.11).
        mask = native.create_block_causal_mask(torch.arange(prompt_ids.shape[1])).to(device)
        cache, _ = model._t2i_prefix_forward(
            prompt_ids,
            torch.stack([text_index, zeros, zeros]),
            {"full_attention": checked_mask(mask)},
        )
    return [(layer.keys, layer.values) for layer in cache.layers]


class BranchCache(DynamicCache):
    """Reads a shared prefix without ever writing to it and keeps the new keys and values apart."""

    def __init__(self, prefix):
        super().__init__()
        self.prefix = prefix
        self.added = {}

    def get_seq_length(self, layer_idx=0):
        return self.prefix[layer_idx][0].shape[2]

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        self.added[layer_idx] = (key_states, value_states)
        key, value = self.prefix[layer_idx]
        batch = key_states.shape[0]
        return (
            torch.cat((key.expand(batch, -1, -1, -1), key_states), 2),
            torch.cat((value.expand(batch, -1, -1, -1), value_states), 2),
        )


def encode_branches(model, cache, attach, token_ids):
    """Keys and values per layer of each token list, encoded alone after the first attach tokens."""
    device = prompt_device(model)
    tokens = pad_sequence([torch.tensor(ids) for ids in token_ids], batch_first=True).to(device)
    count, length = tokens.shape
    mask = torch.zeros(count, 1, length, attach + length, device=device)
    mask[..., attach:] = torch.full((length, length), -torch.inf, device=device).triu(1)
    index = torch.arange(attach, attach + length, device=device)
    indexes = torch.stack([index, torch.zeros_like(index), torch.zeros_like(index)])
    branches = BranchCache(
        [(k[:1, :, :attach].to(device), v[:1, :, :attach].to(device)) for k, v in cache]
    )
    with current_device(device):
        model.language_model.model(
            input_ids=tokens,
            indexes=indexes,
            attention_mask={"full_attention": checked_mask(mask)},
            past_key_values=branches,
            use_cache=True,
        )
    return [branches.added[layer] for layer in range(len(cache))]


def anchor_keys(rotation, key, anchors):
    """Move cached text keys [K, heads, L, D] from spatial index (0, 0) to anchors [K, 2]."""
    size = key.shape[-1]
    temporal, row, column = key.split((size // 2, size // 4, size // 4), -1)
    row = rotate(row, *rotation(row, anchors[:, :1]))
    column = rotate(column, *rotation(column, anchors[:, 1:]))
    return torch.cat((temporal, row, column), -1)


class TextConditioner:
    def __init__(self, config, tokenizer, model, prompt):
        self.config = config
        self.tokenizer = tokenizer
        # Only the names of the chat template: a bound method would keep the whole model alive.
        self.chat = SimpleNamespace(template=model.template, system_message=model.system_message)
        self.prompt = prompt
        base = build_query(model, prompt)
        if config["slot"] == "think":
            attach = build_query(model, prompt, THINK_START)
        else:
            start = build_query(model, "\0").index("\0")  # where the user message begins
            attach = base[: start + len(prompt)]
            if not attach.endswith(prompt):
                raise ValueError("The prompt is not at the start of the user message")
        self.base_ids = self.tokens(base)
        attach = self.tokens(attach)
        self.attach = len(attach)
        if self.base_ids[: self.attach] != attach:
            raise ValueError("The attach point of text.slot is not a token prefix of the prompt")

    def tokens(self, text):
        return self.tokenizer(text)["input_ids"]

    def instance_tokens(self, instance):
        text = self.config["template"].replace("{text}", instance["text"])
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def global_tokens(self, instances):
        def corner(instance):
            points = [tuple(point) for point in instance["polygon"]]
            return min(y for _, y in points), min(x for x, _ in points)

        texts = ", ".join(f'"{item["text"]}"' for item in sorted(instances, key=corner))
        addition = self.config["global_template"].replace("{list}", texts)
        prompt, think = self.prompt, THINK_START
        if self.config["slot"] == "user":
            prompt += addition
        else:
            think += addition + "\n"
        return self.tokens(
            native.NEOChatModel._build_t2i_query(
                self.chat, prompt, native.SYSTEM_MESSAGE_FOR_GEN, think + THINK_END
            )
        )

    def describe(self, instances, grid):
        used = [item for item, _ in select_instances(instances, self.config, grid)]
        if self.config["mode"] == "global_seq":
            return used, [self.global_tokens(used)] if used else []
        return used, [self.instance_tokens(item) for item in used]

    def check_path(self, model, device, grid):
        slr = model.slr
        if isinstance(slr, FastSLR) or hasattr(slr, "offload"):
            raise ValueError("Text instances are not supported with fast or offload")
        if max(grid) > 16:
            if self.config["position"]:
                raise ValueError("text.position is limited to outputs of at most 512x512")
            if slr.compile and device.type == "cuda" and not torch.is_grad_enabled():
                raise ValueError(
                    "Text instances above 512x512 need compile=False (no flex attention)"
                )

    def __call__(self, model, instances, cache, length, grid):
        """Per-layer text keys and values, query-to-text visibility and image temporal indexes.

        Returns None when no instance is left after filtering, so that callers keep the plain path.
        """
        if len(instances) != cache[0][0].shape[0]:
            raise ValueError("Expected one list of instances per image")
        selected = [select_instances(items, self.config, grid) for items in instances]
        if not any(selected):
            return None
        self.check_path(model, cache[0][0].device, grid)
        with torch.no_grad():
            if self.config["mode"] == "global_seq":
                return self.global_sequence(model, selected, cache, length, grid)
            return self.branches(model, selected, cache, length, grid)

    def global_sequence(self, model, selected, cache, length, grid):
        device = cache[0][0].device
        count = grid[0] * grid[1]
        prefixes = []
        for index, items in enumerate(selected):
            if items:
                ids = self.global_tokens([item for item, _ in items])
                prefix = encode_prompt(model, torch.tensor([ids], device=prompt_device(model)))
                prefixes.append([(k.to(device), v.to(device)) for k, v in prefix])
            else:
                prefixes.append([(k[index : index + 1], v[index : index + 1]) for k, v in cache])
        lengths = [prefix[0][0].shape[2] for prefix in prefixes]
        total = max(lengths)

        def padded(tensors):
            pad = torch.nn.functional.pad
            return torch.cat([pad(t, (0, 0, 0, total - t.shape[2])) for t in tensors])

        layers = [
            (padded([k for k, _ in pairs]), padded([v for _, v in pairs]))
            for pairs in zip(*prefixes)
        ]
        lengths = torch.tensor(lengths, device=device)
        real = torch.arange(total, device=device)[None] < lengths[:, None]
        return (
            layers,
            real[:, None].expand(-1, count, -1),
            lengths[:, None].expand(-1, count),
        )

    def branches(self, model, selected, cache, length, grid):
        device = cache[0][0].device
        count = grid[0] * grid[1]
        flat = [pair for items in selected for pair in items]
        token_ids = [self.instance_tokens(item) for item, _ in flat]
        sizes = iter([len(ids) for ids in token_ids])
        sizes = [[next(sizes) for _ in items] for items in selected]
        extra = max(sum(values) for values in sizes)
        branch = torch.zeros(len(selected), extra, dtype=torch.long)
        offset = torch.zeros_like(branch)
        visible = torch.zeros(len(selected), count, length + extra, dtype=torch.bool)
        visible[..., :length] = True
        number = 0
        for index, (items, values) in enumerate(zip(selected, sizes)):
            maps = [torch.from_numpy(cells).flatten() for _, cells in items]
            region = torch.stack(maps).any(0) if maps else None
            start = 0
            for cells, size in zip(maps, values):
                stop = start + size
                branch[index, start:stop] = number
                offset[index, start:stop] = torch.arange(size)
                shown = {"all": torch.ones_like(cells), "focus": region, "bind": cells}
                shown = shown[self.config["visibility"]]
                visible[index, :, length + start : length + stop] = shown[:, None]
                start = stop
                number += 1
        branch, offset, visible = (t.to(device) for t in (branch, offset, visible))
        anchors = torch.tensor(
            [[int(axis.min()) for axis in cells.nonzero()] for _, cells in flat], device=device
        )
        encoded = encode_branches(model, cache, self.attach, token_ids)
        layers = []
        for layer, base, added in zip(model.language_model.model.layers, cache, encoded):
            key, value = (tensor.to(device) for tensor in added)
            if self.config["position"]:
                key = anchor_keys(layer.self_attn.rotary_emb_hw, key, anchors)
            layers.append(
                tuple(
                    torch.cat((old, new[branch, :, offset].transpose(1, 2)), 2)
                    for old, new in zip(base, (key, value))
                )
            )
        return layers, visible, None
