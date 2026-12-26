"""The words in the eight validation pictures that every run logs to W&B (panels validation_images/<image>).

Writes the ground-truth pictures with numbered word boxes and a table of the words; with --upload it also
puts both into the W&B project as one reference run. Reads the annotations only; no training run is touched.

    python diagnosis/validation_picture_texts.py WORDS.json OUTPUT_FOLDER [--upload]
"""

import json
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

IMAGES = Path("/mnt/sdb/text_restoration/tair_published/sa_text/images")
KEY_FILE = Path("/secrets/wandb_key")
SCRATCH = Path("/work/pixeltair_runs/tmp/wandb_reference")
SCORED, OTHER = (255, 221, 0), (255, 80, 200)


def annotated(entry, scale=2):
    image = Image.open(IMAGES / f"{entry['image']}.jpg").convert("RGB")
    image = image.resize((image.width * scale, image.height * scale), Image.LANCZOS)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=22)
    for number, instance in enumerate(entry["instances"], 1):
        points = [(x * scale, y * scale) for x, y in instance["polygon"]]
        colour = SCORED if instance["scored"] else OTHER
        draw.line(points + points[:1], fill=(0, 0, 0), width=5)
        draw.line(points + points[:1], fill=colour, width=2)
        x, y = min(p[0] for p in points), min(p[1] for p in points)
        label = str(number)
        box = draw.textbbox((0, 0), label, font=font)
        width, height = box[2] - box[0] + 8, box[3] - box[1] + 8
        y = y - height if y - height >= 0 else y
        draw.rectangle((x, y, x + width, y + height), fill=(0, 0, 0))
        draw.text((x + 4, y + 2 - box[1] + 2), label, fill=colour, font=font)
    return image


def words(entry, scored):
    return [f"{n}: {i['text']}" for n, i in enumerate(entry["instances"], 1) if i["scored"] == scored]


def main():
    entries, folder = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    lines = [
        "# The words in the eight validation pictures",
        "",
        "Every run logs the same eight pictures at every validation (W&B panels `validation_images/<image>`:",
        "input, the restored outputs, ground truth). These are the annotated words in them. Scored words are",
        "the ones the recognizer's word accuracy is measured on; the numbers are those of the boxes in",
        "`<image>.jpg` in this folder (yellow: scored, pink: annotated but not scored).",
        "",
        "| picture | scored words | annotated, not scored |",
        "|---|---|---|",
    ]
    for entry in entries:
        annotated(entry).save(folder / f"{entry['image']}.jpg", quality=92)
        lines.append(f"| `{entry['image']}` | {', '.join(words(entry, True))} | {', '.join(words(entry, False)) or '-'} |")
    (folder / "words.md").write_text("\n".join(lines) + "\n")
    (folder / "words.json").write_text(json.dumps(entries, indent=1) + "\n")
    print(f"written: {folder}")
    if "--upload" not in sys.argv:
        return
    os.environ["WANDB_API_KEY"] = KEY_FILE.read_text().strip()  # the owner's key, never the machine's
    import wandb

    run = wandb.init(
        entity="wandb-entity",
        project="PixelTAIR",
        name="validation_picture_texts",
        job_type="reference",
        notes="The annotated words in the eight validation pictures that every training run logs "
        "(panels validation_images/<image>). Not a training run.",
        dir=str(SCRATCH),
        settings=wandb.Settings(console="off", x_disable_stats=True, x_disable_machine_info=True),
    )
    if (run.entity, run.project) != ("wandb-entity", "PixelTAIR"):
        sys.exit(f"wandb opened {run.entity}/{run.project}; nothing was logged")
    table = wandb.Table(columns=["picture (panel validation_images/...)", "scored words", "annotated, not scored", "ground truth with numbered boxes"])
    pictures = {}
    for entry in entries:
        path = str(folder / f"{entry['image']}.jpg")
        scored, other = ", ".join(words(entry, True)), ", ".join(words(entry, False))
        table.add_data(entry["image"], scored, other or "-", wandb.Image(path))
        caption = f"{entry['image']}: {scored}" + (f" | not scored: {other}" if other else "")
        pictures[f"validation_picture_texts/{entry['image']}"] = wandb.Image(path, caption=caption)
    run.log({"words in the validation pictures": table, **pictures})
    print(f"uploaded: {run.url}")
    run.finish()


if __name__ == "__main__":
    main()
