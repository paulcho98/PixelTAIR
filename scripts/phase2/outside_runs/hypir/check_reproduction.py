"""Two checks that this set-up of HYPIR computes what the authors' does (CPU, HYPIR environment, never a card).

    PYTHONPATH=HYPIR_CODE python check_reproduction.py published [building] [anime] [logo]
        The authors' own Replicate program (0x3f3f3f3fun/hypir-sd2, predict.py) shows three inputs with settings and
        outputs of 27 Jul 2025. They are restored here in 32-bit floats and compared; no verdict, PSNR is printed, beside
        that of a plain enlargement of the input. Not to be expected pixel for pixel: the seed shown is -1 (random),
        another card, bfloat16. HYPIR_CODE has to be the code of that day,
            git -C REPOSITORY archive 7d125a3707f5f77a892df5f7b35666af317a917e HYPIR | tar -x -C HYPIR_CODE
        because commit 402ec141 (Oct 2025) lays the tiles of the VAE otherwise. These pictures are larger than 512 pixels
        and have several tiles. The images of this project have one, where the change is small: on one image 54 pixels
        differed, by one level.
    python check_reproduction.py card FOLDER_FROM_A_CARD FOLDER_FROM_THE_CPU
        The same images restored on a card (bfloat16) and by restorer_tests.py on the CPU (32 bits): PSNR of each.
        Refused unless every compared PNG is the one its record names. The CPU folder of 28 Dec 2026 to use is
        /storage/pixeltair_phase2_tmp/outside_runs/tests/hypir_restorer_20261228_193326_13897/backward
        (in `forward` beside it a test replaced one image).
"""
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import hypir_common as common  # noqa: E402

FOLDER = Path("/storage/TAIR_models/HYPIR/published_examples")
ANIME = ("This image features three anime characters: Sakura, Naruto, and Sasuke. Sakura, with pink hair, is on the left in a red outfit. "
         "Naruto, in the center, has spiky yellow hair and an orange jacket. Sasuke, on the right, has dark hair and a blue shirt. "
         "All three appear serious, set against a bright blue sky and green foliage.")
EXAMPLES = {"building": (4, [""]), "anime": (2, [ANIME, ""]), "logo": (3, [""])}  # enlargement, prompts: the published one first


def psnr(one, other):
    error = float(((one.astype(np.float64) - other.astype(np.float64)) ** 2).mean())
    return math.inf if error == 0 else 10 * math.log10(255 ** 2 / error)


def opened(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def published(names):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("start with CUDA_VISIBLE_DEVICES= (empty)")
    import torch
    from accelerate.utils import set_seed
    from HYPIR.enhancer.sd2 import SD2Enhancer
    from torchvision.transforms.functional import to_tensor

    torch.set_num_threads(8)
    weights, values = common.read_json(common.HERE / "weights.json"), common.HYPIR_VALUES
    model = SD2Enhancer(weights["stable_diffusion_2_1_base"]["path"], weights["hypir"]["path"] + "/HYPIR_sd2.pth",
                        values["lora_modules"], values["lora_rank"], values["model_t"], values["coeff_t"], "cpu")
    model.weight_dtype = torch.float32
    model.init_models()
    for name in names or EXAMPLES:
        enlargement, prompts = EXAMPLES[name]
        image, reference = opened(FOLDER / (name + "_input.png")), np.asarray(opened(FOLDER / (name + "_published_output.png")))
        plain = np.asarray(image.resize((reference.shape[1], reference.shape[0]), Image.BICUBIC))
        print("%s: plain enlargement against the published output: PSNR %.1f" % (name, psnr(plain, reference)), flush=True)
        for prompt in prompts:
            begin = time.time()
            set_seed(231)
            ours = np.asarray(model.enhance(lq=to_tensor(image).unsqueeze(0), prompt=prompt, upscale=enlargement, return_type="pil")[0])
            print("%s: ours with %s against the published output: PSNR %.1f (%.0f s)" % (
                name, "no prompt" if not prompt else "the published prompt", psnr(ours, reference), time.time() - begin), flush=True)


def card(one, other):
    names = sorted(set(path.stem for path in one.glob("*.png")) & set(path.stem for path in other.glob("*.png")))
    if not names:
        raise SystemExit("no image in both folders")
    for folder in (one, other):  # all of them before the first number
        for name in names:
            record = json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))
            if record["id"] != name or record["png_sha256"] != common.sha256_file(folder / (name + ".png")):
                raise SystemExit("REFUSED: %s/%s.png is not the image that the run wrote" % (folder, name))
    for name in names:
        prompts = {json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))["prompt"] for folder in (one, other)}
        if len(prompts) != 1:
            raise SystemExit("%s: other prompts" % name)
        print("%s: PSNR %.1f" % (name, psnr(np.asarray(opened(one / (name + ".png"))), np.asarray(opened(other / (name + ".png"))))))
    print("CHECK_REPRODUCTION images=%d" % len(names))


if __name__ == "__main__":
    if sys.argv[1:2] == ["published"] and set(sys.argv[2:]) <= set(EXAMPLES):
        published(sys.argv[2:])
    elif sys.argv[1:2] == ["card"] and len(sys.argv) == 4:
        card(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
