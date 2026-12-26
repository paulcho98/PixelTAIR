import argparse
import re

import torch
from safetensors.torch import load_file

RULES = (
    (r"^stem\.(\d)\.", r"downsample_layers.0.\1."),
    (r"^stages\.(\d)\.downsample\.", r"downsample_layers.\1."),
    (r"^stages\.(\d)\.blocks\.(\d+)\.", r"stages.\1.\2."),
    (r"\.conv_dw\.", ".dwconv."),
    (r"\.mlp\.fc1\.", ".pwconv1."),
    (r"\.mlp\.fc2\.", ".pwconv2."),
    (r"^head\.norm\.", "norm."),
)


def convert(state):
    """timm ConvNeXt (DINOv3) keys to those of the original DINOv3 release."""
    converted = {}
    for key, value in state.items():
        for pattern, replacement in RULES:
            key = re.sub(pattern, replacement, key)
        if ".pwconv" in key and value.ndim == 4:
            value = value.flatten(1)
        converted[key] = value
    for name in ("weight", "bias"):
        converted[f"norms.3.{name}"] = converted[f"norm.{name}"].clone()
    return converted


def main():
    parser = argparse.ArgumentParser(description="Convert timm DINOv3 ConvNeXt-L weights")
    parser.add_argument(
        "--input", default="weights/timm_convnext_large.dinov3_lvd1689m/model.safetensors"
    )
    parser.add_argument("--output", default="weights/dinov3_convnext_large_timm_converted.pth")
    args = parser.parse_args()
    from scalesr.third_party.dinov3.convnext import ConvNeXt

    state = convert(load_file(args.input))
    with torch.device("meta"):
        model = ConvNeXt(depths=[3, 3, 27, 3], dims=[192, 384, 768, 1536])
    model.load_state_dict(state, strict=True, assign=True)
    torch.save(state, args.output)
    print(f"{args.output}: {len(state)} tensors")


if __name__ == "__main__":
    main()
