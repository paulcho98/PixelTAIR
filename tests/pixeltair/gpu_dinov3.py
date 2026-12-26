"""Acceptance 13: converted DINOv3 weights load strictly and agree with timm. Runs on a CPU too."""

import argparse
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2])]

import timm  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from scalesr.losses.features import DINOFeatures  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timm", default="weights/timm_convnext_large.dinov3_lvd1689m/model.safetensors")
    parser.add_argument("--converted", default="weights/dinov3_convnext_large_timm_converted.pth")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    converted = DINOFeatures(args.converted).to(args.device)
    source = timm.create_model("convnext_large", pretrained=False, num_classes=0)
    source.load_state_dict(load_file(args.timm), strict=True)
    source.to(args.device).eval()
    hidden = torch.randn(1, 3, 64, 64, generator=torch.Generator().manual_seed(0)).to(args.device)
    with torch.no_grad():
        features = converted.extract(hidden)
        expected = source.stem(hidden)
        for index, feature in enumerate(features):
            expected = source.stages[index](expected)
            torch.testing.assert_close(feature, expected, atol=1e-4, rtol=1e-4)
            print(f"ok     13 stage {index}: {(feature - expected).abs().max().item():.3g}")


if __name__ == "__main__":
    main()
