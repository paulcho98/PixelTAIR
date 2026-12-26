"""Comparison sheets of the oracle outputs: one text box per row, one cell per column.

    python result_sheets.py <name: realtext | satext_lv2> <output.png>

Boxes are grouped by what happened to their PARSeq reading (the per-box results of the evaluation,
eval/<name>/crops/<cell>.json), and the rows of each group are drawn by a fixed random seed among the
boxes with a short side of at least 16 px, so nothing is hand-picked. Prints the size of every group.
"""

import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

R = Path("/work/pixeltair_runs")
NAME, OUT = sys.argv[1], Path(sys.argv[2])
MANIFEST = {"realtext": "realtext.jsonl", "satext_lv2": "satext_test_lv2.jsonl"}[NAME]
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
TILE = (192, 96)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
INK, MUTED, GOOD, BAD, PAPER = (28, 28, 30), (110, 110, 115), (22, 122, 62), (190, 40, 40), (255, 255, 255)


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
    return tuple(round(v) for v in (left, top, left + width, top + height))


def tile(path, box):
    image = Image.open(path).convert("RGB")
    if image.size != (512, 512):
        image = image.resize((512, 512), Image.Resampling.BICUBIC)
    return image.crop(box).resize(TILE, Image.Resampling.LANCZOS)


def fit(draw, text, font, width):
    while draw.textlength(text, font=font) > width and len(text) > 4:
        text = text[:-2].rstrip() + "…"
    return text


def main():
    boxes = load()
    counts = {key: 0 for key, _, _ in GROUPS}
    members = {key: [] for key, _, _ in GROUPS}
    for box in boxes:
        for key in group(box):
            counts[key] += 1
            if box["side"] >= 16:
                members[key].append(box)
    print(NAME, len(boxes), "boxes")
    for key, title, _ in GROUPS:
        print(f"  {counts[key]:5d}  {title}")
    for a, b in (("C0", "C1"), ("C0", "C2"), ("C0", "C4"), ("C3", "C4"), ("C4", "C5")):
        gained = sum(not x["ok"][a] and x["ok"][b] for x in boxes)
        lost = sum(x["ok"][a] and not x["ok"][b] for x in boxes)
        print(f"  {a} -> {b}: {gained} boxes become right, {lost} become wrong")

    small, bold, head = ImageFont.truetype(FONT, 13), ImageFont.truetype(BOLD, 13), ImageFont.truetype(BOLD, 15)
    columns = ["LQ", *CELLS, "HQ"]
    gap, left, caption = 6, 12, 36
    width = left * 2 + len(columns) * TILE[0] + (len(columns) - 1) * gap
    chosen = []
    for key, title, number in GROUPS:
        pool = sorted(members[key], key=lambda b: (b["row"]["id"], b["index"]))
        random.Random(0).shuffle(pool)
        chosen.append((key, title, counts[key], pool[:number]))
    rows = sum(len(picked) for *_, picked in chosen)
    height = 64 + sum(34 for *_, picked in chosen if picked) + rows * (TILE[1] + caption + 22) + 12
    sheet = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(sheet)
    title = {"realtext": "Real-Text", "satext_lv2": "SA-Text test Lv2"}[NAME]
    draw.text((left, 10), f"{title}: oracle outputs, released weights, no training", font=head, fill=INK)
    draw.text(
        (left, 32),
        "Under each tile: what PARSeq reads in that box (green = equals the true string). Rows drawn by a fixed seed.",
        font=small,
        fill=MUTED,
    )
    y = 64
    for key, group_title, count, picked in chosen:
        if not picked:
            continue
        draw.text((left, y + 6), f"{group_title}  ({count} boxes in this set)", font=bold, fill=INK)
        y += 34
        for box in picked:
            row, area = box["row"], window(box["row"]["instances"][box["index"]]["polygon"])
            label = f"true string: \"{box['text']}\"   ·   {row['id']}   ·   text height {box['side']:.0f} px"
            draw.text((left, y), fit(draw, label, small, width - 2 * left), font=small, fill=MUTED)
            y += 20
            for number, column in enumerate(columns):
                x = left + number * (TILE[0] + gap)
                if column == "LQ":
                    path = row["lq"]
                elif column == "HQ":
                    path = row["hq"]
                else:
                    path = R / "oracle" / NAME / column / f"{row['id']}.png"
                sheet.paste(tile(path, area), (x, y))
                draw.text((x, y + TILE[1] + 2), HEAD[column], font=small, fill=MUTED)
                if column in CELLS:
                    reading = box["reading"][column] or "(nothing)"
                    colour = GOOD if box["ok"][column] else BAD
                    text = reading
                    if column == "C5" and box["told"] not in (None, box["text"]):
                        text = f"{reading}  (told {box['told']})"
                    draw.text((x, y + TILE[1] + 17), fit(draw, text, bold, TILE[0]), font=bold, fill=colour)
            y += TILE[1] + caption + 2
    sheet.crop((0, 0, width, y + 10)).save(OUT)
    print("  written", OUT, sheet.size)


main()
