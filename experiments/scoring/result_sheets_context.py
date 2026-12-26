"""Comparison sheets of the oracle outputs with the whole images for context.

    python result_sheets_context.py <name: realtext | satext_lv2> <output folder>

One card per text box: on the left the whole low-quality input and the whole ground-truth image with
the box outlined (its real size in the 512x512 frame), on the right the region of the box in every
cell with what PARSeq reads there. Same boxes as result_sheets.py: grouped by what happened to the
reading (eval/<name>/crops/<cell>.json) and drawn by a fixed random seed among boxes with a short
side of at least 16 px. Writes one image per pair of groups.
"""

import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

R = Path("/work/pixeltair_runs")
NAME, OUT = sys.argv[1], Path(sys.argv[2])
MANIFEST = {"realtext": "realtext.jsonl", "satext_lv2": "satext_test_lv2.jsonl"}[NAME]
TITLE = {"realtext": "Real-Text", "satext_lv2": "SA-Text test Lv2"}[NAME]
CELLS = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C4u"]
HEAD = {
    "LQ": "LQ input",
    "C0": "C0 no text",
    "C1": "C1 sentence",
    "C2": "C2 per instance",
    "C3": "C3 focus",
    "C4": "C4 bind",
    "C5": "C5 shuffled",
    "C6": "C6 position",
    "C7": "C7 bind + position",
    "C4u": "C4u user slot",
    "HQ": "HQ ground truth",
}
GROUPS = [  # (key, title, rows to draw)
    ("fixed", "Text fixed it: wrong without text, right with the sentence, per instance and bind", 2),
    ("sentence", "Only the sentence fixed it: right in C1, wrong in C0, C2 and C4", 2),
    ("binding", "Binding fixed it: wrong with focus, right with bind", 2),
    ("shuffle", "Shuffle broke it: right with bind, wrong when the box was given another string", 2),
    ("hurt", "Text hurt: right without text, wrong with bind", 1),
    ("nothing", "Nothing helped: wrong in all nine cells", 1),
]
PAGES = [("fixed", "sentence"), ("binding", "shuffle"), ("hurt", "nothing")]
TILE, WHOLE, GAP, LEFT, CAPTION = (192, 96), 276, 6, 12, 38
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
INK, MUTED, GOOD, BAD, PAPER = (28, 28, 30), (110, 110, 115), (22, 122, 62), (190, 40, 40), (255, 255, 255)
BOX, OTHER = (255, 140, 0), (90, 200, 255)


def load():
    rows = [json.loads(line) for line in (R / "manifests" / MANIFEST).read_text().splitlines()]
    crops = {c: json.loads((R / "eval" / NAME / "crops" / f"{c}.json").read_text())["per_image"] for c in CELLS}
    boxes = []
    for row in rows:
        per_cell = {c: {b["index"]: b for b in crops[c].get(row["id"], [])} for c in CELLS}
        bind = json.loads((R / "oracle" / NAME / "C4" / f"{row['id']}.json").read_text())["instances"]
        mixed = json.loads((R / "oracle" / NAME / "C5" / f"{row['id']}.json").read_text())["instances"]
        for index, box in per_cell["C0"].items():
            if any(index not in per_cell[c] for c in CELLS):
                continue
            instance = row["instances"][index]
            told = None
            for place, used in enumerate(bind):
                if used["polygon"] == instance["polygon"] and used["text"] == instance["text"]:
                    told = mixed[place]["text"]
            boxes.append(
                {
                    "row": row,
                    "index": index,
                    "text": box["text"],
                    "side": box["short_side"],
                    "ok": {c: bool(per_cell[c][index]["correct"]) for c in CELLS},
                    "reading": {c: per_cell[c][index]["reading"] for c in CELLS},
                    "told": told,
                }
            )
    return boxes


def group(box):
    ok = box["ok"]
    found = []
    if not ok["C0"] and ok["C1"] and ok["C2"] and ok["C4"]:
        found.append("fixed")
    if ok["C1"] and not ok["C0"] and not ok["C2"] and not ok["C4"]:
        found.append("sentence")
    if not ok["C3"] and ok["C4"]:
        found.append("binding")
    if ok["C4"] and not ok["C5"] and box["told"] not in (None, box["text"]):
        found.append("shuffle")
    if ok["C0"] and not ok["C4"]:
        found.append("hurt")
    if not any(ok.values()):
        found.append("nothing")
    return found


def window(polygon):
    xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    width, height = max(xs) - min(xs), max(ys) - min(ys)
    width, height = max(width * 1.35, 24), max(height * 1.35, 12)
    width = max(width, 2 * height)
    height = width / 2
    if width > 512:
        width, height = 512, 256
    left = min(max(cx - width / 2, 0), 512 - width)
    top = min(max(cy - height / 2, 0), 512 - height)
    return (round(left), round(top), round(left + width), round(top + height))


def full(path):
    image = Image.open(path).convert("RGB")
    if image.size != (512, 512):
        image = image.resize((512, 512), Image.Resampling.BICUBIC)
    return image


def whole(path, row, index, area):
    """The whole image at WHOLE px with every text box outlined, this one and the crop region marked."""
    image = full(path).resize((WHOLE, WHOLE), Image.Resampling.LANCZOS)
    draw, scale = ImageDraw.Draw(image), WHOLE / 512
    for number, instance in enumerate(row["instances"]):
        if number != index:
            points = [(x * scale, y * scale) for x, y in instance["polygon"]]
            draw.polygon(points, outline=OTHER, width=1)
    points = [(x * scale, y * scale) for x, y in row["instances"][index]["polygon"]]
    draw.polygon(points, outline=BOX, width=2)
    draw.rectangle([v * scale for v in area], outline=(255, 255, 255), width=1)
    return image


def fit(draw, text, font, width):
    while draw.textlength(text, font=font) > width and len(text) > 4:
        text = text[:-2].rstrip() + "…"
    return text


def card(sheet, draw, fonts, box, y):
    small, bold = fonts
    row, area = box["row"], window(box["row"]["instances"][box["index"]]["polygon"])
    others = len(row["instances"]) - 1
    label = (
        f"true string: \"{box['text']}\"   ·   {row['id']}   ·   text height {box['side']:.0f} px of 512"
        f"   ·   {others} other text box{'es' if others != 1 else ''} in the image"
    )
    draw.text((LEFT, y), fit(draw, label, small, sheet.width - 2 * LEFT), font=small, fill=MUTED)
    y += 20
    for number, (name, path) in enumerate((("whole LQ input (128 px, enlarged)", row["lq"]), ("whole HQ ground truth", row["hq"]))):
        x = LEFT + number * (WHOLE + GAP)
        sheet.paste(whole(path, row, box["index"], area), (x, y))
        draw.text((x, y + WHOLE + 2), name, font=small, fill=MUTED)
    start = LEFT + 2 * (WHOLE + GAP) + 10
    columns = ["LQ", *CELLS, "HQ"]
    for number, column in enumerate(columns):
        x = start + (number % 6) * (TILE[0] + GAP)
        top = y + (number // 6) * (TILE[1] + CAPTION + 8)
        if column == "LQ":
            path = row["lq"]
        elif column == "HQ":
            path = row["hq"]
        else:
            path = R / "oracle" / NAME / column / f"{row['id']}.png"
        sheet.paste(full(path).crop(area).resize(TILE, Image.Resampling.LANCZOS), (x, top))
        draw.text((x, top + TILE[1] + 2), HEAD[column], font=small, fill=MUTED)
        if column in CELLS:
            reading = box["reading"][column] or "(nothing)"
            text = reading
            if column == "C5" and box["told"] not in (None, box["text"]):
                text = f"{reading}  (told {box['told']})"
            colour = GOOD if box["ok"][column] else BAD
            draw.text((x, top + TILE[1] + 17), fit(draw, text, bold, TILE[0]), font=bold, fill=colour)
    return y + WHOLE + 20 + 18


def main():
    boxes = load()
    counts = {key: 0 for key, _, _ in GROUPS}
    members = {key: [] for key, _, _ in GROUPS}
    for box in boxes:
        for key in group(box):
            counts[key] += 1
            if box["side"] >= 16:
                members[key].append(box)
    chosen = {}
    for key, title, number in GROUPS:
        pool = sorted(members[key], key=lambda b: (b["row"]["id"], b["index"]))
        random.Random(0).shuffle(pool)
        chosen[key] = (title, pool[:number])
    small, bold, head = ImageFont.truetype(FONT, 13), ImageFont.truetype(BOLD, 13), ImageFont.truetype(BOLD, 15)
    width = LEFT * 2 + 2 * (WHOLE + GAP) + 10 + 6 * (TILE[0] + GAP)
    OUT.mkdir(parents=True, exist_ok=True)
    for page, keys in enumerate(PAGES, 1):
        cards = sum(len(chosen[key][1]) for key in keys)
        height = 84 + 34 * len(keys) + cards * (WHOLE + 58) + 20
        sheet = Image.new("RGB", (width, height), PAPER)
        draw = ImageDraw.Draw(sheet)
        draw.text((LEFT, 10), f"{TITLE}: oracle outputs, released weights, no training  ({page} of {len(PAGES)})", font=head, fill=INK)
        draw.text(
            (LEFT, 32),
            "Left: the whole 512x512 image. Orange = this row's text box, blue = the image's other text boxes, white = the region shown on the right.",
            font=small,
            fill=MUTED,
        )
        draw.text(
            (LEFT, 50),
            "Right: that region in every cell, and what PARSeq reads in the box (green = equals the true string). Rows drawn by a fixed seed.",
            font=small,
            fill=MUTED,
        )
        y = 78
        for key in keys:
            title, picked = chosen[key]
            if not picked:
                continue
            draw.text((LEFT, y + 6), f"{title}  ({counts[key]} boxes in this set)", font=bold, fill=INK)
            y += 34
            for box in picked:
                y = card(sheet, draw, (small, bold), box, y)
        path = OUT / f"oracle_context_{NAME}_{page}.png"
        sheet.crop((0, 0, width, y + 6)).save(path)
        print("written", path, (width, y + 6))


main()
