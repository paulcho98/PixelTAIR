"""Fixed forward passes, run by both the working tree and the unmodified commit (acceptance 1)."""

import argparse

import torch


def fixed_pixels(height, width, batch=1):
    generator = torch.Generator().manual_seed(1)
    small = torch.rand((batch, 3, height // 16, width // 16), generator=generator)
    return torch.nn.functional.interpolate(small, size=(height, width), mode="bilinear") * 2 - 1


def narrow_decoder():
    """Miniature model only: bfloat16 convolutions are very slow on most CPUs."""
    from scalesr.third_party.sensenova_u1.modeling_fm_modules import ConvDecoder

    ConvDecoder.__init__.__defaults__ = (4096, 16)


def resolve_device(device):
    """The device with its index: "cuda" is the current GPU."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def select_device(device):
    """Make the generator's GPU the current one, before anything is loaded or computed.

    The unmodified code builds its prompt mask wrongly on any other GPU than the current one.
    """
    device = resolve_device(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[512, 640])
    parser.add_argument("--miniature", action="store_true")
    args = parser.parse_args()
    select_device(args.device)
    if args.miniature:
        narrow_decoder()
    from scalesr.pipeline import ScaleSR

    pipe = ScaleSR.from_pretrained(
        args.weights, device=args.device, base_model=args.base_model, compile=False
    )
    outputs = {}
    for size in args.sizes:
        pixels = fixed_pixels(size, size).to(args.device)
        outputs[size] = pipe.predict(pixels, (size, size)).cpu()
    torch.save(outputs, args.output)


if __name__ == "__main__":
    main()
