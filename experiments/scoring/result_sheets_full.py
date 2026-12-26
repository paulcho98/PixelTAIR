"""Full-image sheets of the oracle outputs: one page per example image, every cell at 512x512.

    python result_sheets_full.py <name: realtext | satext_lv2> <output folder>

The images are those of the boxes shown by result_sheets.py (same groups, same fixed seed). On each
page: the low-quality input, the nine cells and the ground truth at full size, every text box of the
image outlined and numbered (green = PARSeq reads the true string in that cell, red = it does not,
blue = input and ground truth, grey = not scored), and below a table with the reading of every box in
every cell.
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
    "LQ": "LQ input (128 px, enlarged)",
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
GROUPS = [("fixed", 2), ("sentence", 2), ("binding", 2), ("shuffle", 2), ("hurt", 1), ("nothing", 1)]
WHY = {
    "fixed": "text fixed it",
    "sentence": "only the sentence fixed it",
    "binding": "binding fixed it",
    "shuffle": "shuffle broke it",
    "hurt": "text hurt",
    "nothing": "nothing helped",
}
SIZE, GAP, LEFT, CAPTION = 512, 6, 12, 22
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
INK, MUTED, PAPER = (28, 28, 30), (110, 110, 115), (255, 255, 255)
GOOD, BAD, NEUTRAL, GREY = (22, 122, 62), (190, 40, 40), (40, 140, 220), (150, 150, 150)
LINE_GOOD, LINE_BAD, LINE_NEUTRAL, LINE_GREY = (60, 220, 110), (255, 70, 70), (90, 200, 255), (190, 190, 190)


def load():
    rows = {}
    for line in (R / "manifests" / MANIFEST).read_text().splitlines():
        row = json.loads(line)
        rows[row["id"]] = row
    crops = {c: json.loads((R / "eval" / NAME / "crops" / f"{c}.json").read_text())["per_image"] for c in CELLS}
    return rows, crops


def boxes_of(row, crops):
    """index -> {text, side, ok{cell}, reading{cell}, told} for the scored boxes of one image."""
    per_cell = {c: {b["index"]: b for b in crops[c].get(row["id"], [])} for c in CELLS}
    bind = json.loads((R / "oracle" / NAME / "C4" / f"{row['id']}.json").read_text())["instances"]
    mixed = json.loads((R / "oracle" / NAME / "C5" / f"{row['id']}.json").read_text())["instances"]
    found = {}
    for index, box in per_cell["C0"].items():
        if any(index not in per_cell[c] for c in CELLS):
            continue
        instance, told = row["instances"][index], None
        for place, used in enumerate(bind):
            if used["polygon"] == instance["polygon"] and used["text"] == instance["text"]:
                told = mixed[place]["text"]
        found[index] = {
            "text": box["text"],
            "side": box["short_side"],
            "ok": {c: bool(per_cell[c][index]["correct"]) for c in CELLS},
            "reading": {c: per_cell[c][index]["reading"] for c in CELLS},
            "told": told,
        }
    return found


def group(box):
    ok, found = box["ok"], []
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


def chosen(rows, crops):
    """(image id, box index, group) of the boxes that result_sheets.py shows, in its order."""
    members = {key: [] for key, _ in GROUPS}
    for image_id in rows:
        for index, box in boxes_of(rows[image_id], crops).items():
            if box["side"] >= 16:
                for key in group(box):
                    members[key].append((image_id, index))
    picked = []
    for key, number in GROUPS:
        pool = sorted(members[key])
        random.Random(0).shuffle(pool)
        picked += [(image_id, index, key) for image_id, index in pool[:number]]
    return picked


def full(path):
    image = Image.open(path).convert("RGB")
    if image.size != (SIZE, SIZE):
        image = image.resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    return image


def outlined(image, row, colours, small):
    draw = ImageDraw.Draw(image)
    for index, instance in enumerate(row["instances"]):
        points = [tuple(point) for point in instance["polygon"]]
        draw.polygon(points, outline=colours[index], width=1)
        x = max(0, min(p[0] for p in points))
        y = min(p[1] for p in points) - 14
        y = y if y >= 0 else min(SIZE - 14, max(p[1] for p in points) + 1)
        tag = str(index + 1)
        width = draw.textlength(tag, font=small) + 4
        draw.rectangle([x, y, x + width, y + 13], fill=(20, 20, 20))
        draw.text((x + 2, y), tag, font=small, fill=colours[index])
    return image


def fit(draw, text, font, width):
    while draw.textlength(text, font=font) > width and len(text) > 4:
        text = text[:-2].rstrip() + "…"
    return text


def page(row, crops, shown, path, fonts):
    small, bold, head = fonts
    boxes = boxes_of(row, crops)
    count = len(row["instances"])
    columns = ["LQ", *CELLS, "HQ"]
    width = LEFT * 2 + 4 * SIZE + 3 * GAP
    table_top = 64 + 3 * (SIZE + CAPTION + 8)
    height = table_top + 26 + 18 * count + 16
    sheet = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(sheet)
    reasons = ", ".join(f"box {index + 1}: {WHY[key]}" for index, key in shown)
    draw.text((LEFT, 10), f"{TITLE}  ·  {row['id']}  ·  {count} text box{'es' if count != 1 else ''}  ·  shown before for {reasons}", font=head, fill=INK)
    draw.text(
        (LEFT, 34),
        "Every text box is outlined and numbered. In a cell: green = PARSeq reads the true string there, red = it does not. Blue = input and ground truth. Grey = not scored.",
        font=small,
        fill=MUTED,
    )
    for number, column in enumerate(columns):
        x = LEFT + (number % 4) * (SIZE + GAP)
        y = 64 + (number // 4) * (SIZE + CAPTION + 8)
        if column == "LQ":
            image, colours = full(row["lq"]), [LINE_NEUTRAL] * count
        elif column == "HQ":
            image, colours = full(row["hq"]), [LINE_NEUTRAL] * count
        else:
            image = full(R / "oracle" / NAME / column / f"{row['id']}.png")
            colours = [
                LINE_GREY if index not in boxes else (LINE_GOOD if boxes[index]["ok"][column] else LINE_BAD)
                for index in range(count)
            ]
        label = HEAD[column]
        if column in CELLS and boxes:
            right = sum(box["ok"][column] for box in boxes.values())
            label += f"   ·   {right} of {len(boxes)} boxes read correctly"
        draw.text((x, y), label, font=bold, fill=INK)
        sheet.paste(outlined(image, row, colours, small), (x, y + CAPTION))
    # The table: one row per box, one column per cell.
    widths = [34, 200, 62] + [199] * len(CELLS)
    starts = [LEFT]
    for value in widths[:-1]:
        starts.append(starts[-1] + value)
    y = table_top
    for x, name in zip(starts, ["#", "true string", "height", *[HEAD[c] for c in CELLS]]):
        draw.text((x, y), name, font=bold, fill=INK)
    y += 22
    draw.line([(LEFT, y - 3), (width - LEFT, y - 3)], fill=(210, 210, 215))
    for index, instance in enumerate(row["instances"]):
        box = boxes.get(index)
        draw.text((starts[0], y), str(index + 1), font=bold, fill=INK)
        draw.text((starts[1], y), fit(draw, instance["text"], small, widths[1] - 8), font=small, fill=INK)
        if box is None:
            draw.text((starts[2], y), "not scored (text outside the evaluated character set, or too long)", font=small, fill=GREY)
        else:
            draw.text((starts[2], y), f"{box['side']:.0f} px", font=small, fill=MUTED)
            for x, cell in zip(starts[3:], CELLS):
                text = box["reading"][cell] or "(nothing)"
                if cell == "C5" and box["told"] not in (None, box["text"]):
                    text = f"{text} (told {box['told']})"
                colour = GOOD if box["ok"][cell] else BAD
                draw.text((x, y), fit(draw, text, bold, widths[3] - 8), font=bold, fill=colour)
        y += 18
    sheet.crop((0, 0, width, y + 10)).save(path)
    print("written", path, (width, y + 10))


def main():
    rows, crops = load()
    fonts = (ImageFont.truetype(FONT, 12), ImageFont.truetype(BOLD, 12), ImageFont.truetype(BOLD, 15))
    picked = chosen(rows, crops)
    order, shown = [], {}
    for image_id, index, key in picked:
        if image_id not in shown:
            order.append(image_id)
            shown[image_id] = []
        shown[image_id].append((index, key))
    OUT.mkdir(parents=True, exist_ok=True)
    for number, image_id in enumerate(order, 1):
        page(rows[image_id], crops, shown[image_id], OUT / f"oracle_full_{NAME}_{number:02d}_{image_id}.png", fonts)


main()
