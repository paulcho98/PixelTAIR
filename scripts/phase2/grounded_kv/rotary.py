"""Moving cached text keys to other temporal indexes.

A cached key is [temporal half | row quarter | column quarter] of the head dimension, each part rotated after its norm
by x -> x * cos + rotate_half(x) * sin, with cos and sin rounded to the working precision. For text the row and column
are 0, which leaves these parts as they are; they are never touched. With c and s the factors that were applied
(rounded, so c^2 + s^2 is not exactly 1), the rotation is undone in float32 by

    x = (y * c - rotate_half(y) * s) / (c^2 + s^2)

and the result is rotated with the factors that the restoration path would apply at the new index (its rotary modules
with their bfloat16-rounded frequencies, factors rounded to the working precision), in float32, then cast back.
"""

import torch

from scalesr.models.slr import rotate
from scalesr.third_party.sensenova_u1.modeling_qwen3 import rotate_half


def temporal(key):
    return key[..., : key.shape[-1] // 2]


def unrotate(part, cos, sin):
    """Float32 [heads, n, D/2] before the rotation by the factors [n, D/2]."""
    part, cos, sin = part.float(), cos.float(), sin.float()
    return (part * cos - rotate_half(part) * sin) / (cos**2 + sin**2)


def rotated(part, cos, sin):
    return rotate(part[None].float(), cos[None].float(), sin[None].float())[0]


class Rotations:
    """Factors per layer, of the reading (native float32 frequencies) and of the restoration path."""

    def __init__(self, reader, native_rotary):
        self.model, self.reader, self.native_rotary = reader.model, reader, native_rotary

    def factors(self, index, dtype):
        """[(cos, sin)] per layer from the frequencies that are installed now; [n, D/2] in dtype, as in the model."""
        like = torch.empty(0, dtype=dtype, device=index.device)
        found = []
        for layer in self.model.language_model.model.layers:
            cos, sin = layer.self_attn.rotary_emb(like, index[None])
            found.append((cos[0], sin[0]))
        return found

    def reading(self, index, dtype):
        with self.native_rotary(self.model, self.reader.frequencies):
            return self.factors(index, dtype)

    def restoration(self, index, dtype):
        for layer in self.model.language_model.model.layers:
            if layer.self_attn.rotary_emb.inv_freq.dtype != torch.bfloat16:
                raise RuntimeError("The rotary modules are not those of the restoration path")
        return self.factors(index, dtype)

    def unrotated(self, keys, index):
        """Per layer the float32 temporal part before the reading's rotation at index [n]."""
        factors = self.reading(index, keys[0].dtype)
        return [unrotate(temporal(key), *pair) for key, pair in zip(keys, factors)]

    def move(self, keys, source, target, factors=None):
        """Keys of the reading [heads, n, D] per layer from temporal index source [n] to target [n].

        factors: others than those of the restoration path at target, for the checks.
        """
        if len(source) != len(target) or any(key.shape[1] != len(source) for key in keys):
            raise ValueError("One source and one target index per token are needed")
        factors = factors or self.restoration(target, keys[0].dtype)
        moved = []
        for key, plain, pair in zip(keys, self.unrotated(keys, source), factors):
            part = rotated(plain, *pair).to(key.dtype)
            moved.append(torch.cat((part, key[..., key.shape[-1] // 2 :]), -1))
        return moved
