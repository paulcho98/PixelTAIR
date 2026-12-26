"""Which image cells the tokens of each text prompt reach under bind: ground truth and bind output.

    PYTHONPATH=<frozen copy> python result_sheets_token_areas.py <name: realtext | satext_lv2> <output folder>

Under bind (oracle cell C4), an image cell of 32x32 px may look at the tokens of a text instance only if
the instance's polygon touches that cell. The cells come from the production code itself
(scalesr.instances.select_instances, read from the frozen copy on PYTHONPATH), so
this is exactly the mask the model used. One page per example image (the images of result_sheets.py):
the ground truth and the bind output at 768 px with the 16x16 grid, every instance's cells in its own
colour, and a table. Also prints statistics over the whole set.
"""

import json
import random
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scalesr.instances import select_instances, text_config
from scripts.oracle_text import CELLS as ORACLE

R = Path("/work/pixeltair_runs")
NAME, OUT = sys.argv[1], Path(sys.argv[2])
MANIFEST = {"realtext": "realtext.jsonl", "satext_lv2": "satext_test_lv2.jsonl"}[NAME]
TITLE = {"realtext": "Real-Text", "satext_lv2": "SA-Text test Lv2"}[NAME]
CELLS = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C4u"]
GROUPS = [("fixed", 2), ("sentence", 2), ("binding", 2), ("shuffle", 2), ("hurt", 1), ("nothing", 1)]
WHY = {
    "fixed": "text fixed it",
    "sentence": "only the sentence fixed it",
    "binding": "binding fixed it",
    "shuffle": "shuffle broke it",
    "hurt": "text hurt",
    "nothing": "nothing helped",
}
GRID, CELL, SCALE = (16, 16), 32, 1.5
SIDE, GAP, LEFT = int(512 * SCALE), 14, 12
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
INK, MUTED, PAPER, GOOD, BAD = (28, 28, 30), (110, 110, 115), (255, 255, 255), (22, 122, 62), (190, 40, 40)
COLOURS = [
    (255, 140, 0),
    (0, 170, 255),
    (230, 60, 200),
    (110, 210, 40),
    (245, 205, 30),
    (140, 110, 255),
    (255, 80, 80),
    (40, 200, 165),
]
CONFIG = text_config(ORACLE["C4"])


def load():
    rows = {}
    for line in (R / "manifests" / MANIFEST).read_text().splitlines():
        row = json.loads(line)
        rows[row["id"]] = row
    crops = {c: json.loads((R / "eval" / NAME / "crops" / f"{c}.json").read_text())["per_image"] for c in CELLS}
    return rows, crops


def used_of(row):
    """Manifest index -> (cells [16, 16] bool, tokens) of the instances that bind conditions on."""
    record = json.loads((R / "oracle" / NAME / "C4" / f"{row['id']}.json").read_text())
    selected = select_instances(row["instances"], CONFIG, GRID)
    assert [item["text"] for item, _ in selected] == [item["text"] for item in record["instances"]], row["id"]
    found, start = {}, 0
    for (item, cells), tokens in zip(selected, record["token_ids"]):
        index = next(k for k in range(start, len(row["instances"])) if row["instances"][k] is item)
        found[index], start = (cells, len(tokens)), index + 1
    return found


def readings_of(row, crops):
    per_cell = {c: {b["index"]: b for b in crops[c].get(row["id"], [])} for c in CELLS}
    return {
        index: {"side": box["short_side"], "ok": {c: bool(per_cell[c][index]["correct"]) for c in CELLS},
                "reading": {c: per_cell[c][index]["reading"] for c in CELLS}}
        for index, box in per_cell["C0"].items()
        if all(index in per_cell[c] for c in CELLS)
    }


def group(box, told, text):
    ok, found = box["ok"], []
    if not ok["C0"] and ok["C1"] and ok["C2"] and ok["C4"]:
        found.append("fixed")
    if ok["C1"] and not ok["C0"] and not ok["C2"] and not ok["C4"]:
        found.append("sentence")
    if not ok["C3"] and ok["C4"]:
        found.append("binding")
    if ok["C4"] and not ok["C5"] and told not in (None, text):
        found.append("shuffle")
    if ok["C0"] and not ok["C4"]:
        found.append("hurt")
    if not any(ok.values()):
        found.append("nothing")
    return found


def chosen(rows, crops):
    """The boxes that result_sheets.py shows, in its order: (image id, box index, group)."""
    members = {key: [] for key, _ in GROUPS}
    for image_id, row in rows.items():
        bind = json.loads((R / "oracle" / NAME / "C4" / f"{image_id}.json").read_text())["instances"]
        mixed = json.loads((R / "oracle" / NAME / "C5" / f"{image_id}.json").read_text())["instances"]
        for index, box in readings_of(row, crops).items():
            if box["side"] < 16:
                continue
            instance, told = row["instances"][index], None
            for place, used in enumerate(bind):
                if used["polygon"] == instance["polygon"] and used["text"] == instance["text"]:
                    told = mixed[place]["text"]
            for key in group(box, told, instance["text"]):
                members[key].append((image_id, index))
    picked = []
    for key, number in GROUPS:
        pool = sorted(members[key])
        random.Random(0).shuffle(pool)
        picked += [(image_id, index, key) for image_id, index in pool[:number]]
    return picked


def panel(path, row, used, small):
    image = Image.open(path).convert("RGB")
    if image.size != (512, 512):
        image = image.resize((512, 512), Image.Resampling.BICUBIC)
    image = image.resize((SIDE, SIDE), Image.Resampling.LANCZOS).convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    step = CELL * SCALE
    counts = np.zeros(GRID, dtype=int)
    for index, (cells, _) in used.items():
        colour = COLOURS[index % len(COLOURS)]
        counts += cells
        for r, c in np.argwhere(cells):
            draw.rectangle([c * step, r * step, (c + 1) * step - 1, (r + 1) * step - 1], fill=(*colour, 70), outline=(*colour, 230))
    for k in range(1, GRID[0]):
        draw.line([(0, k * step), (SIDE, k * step)], fill=(255, 255, 255, 45))
        draw.line([(k * step, 0), (k * step, SIDE)], fill=(255, 255, 255, 45))
    for r, c in np.argwhere(counts > 1):  # a cell that two instances share
        x, y = (c + 0.5) * step, (r + 0.5) * step
        draw.rectangle([x - 4, y - 4, x + 4, y + 4], fill=(255, 255, 255, 235), outline=(0, 0, 0, 255))
    image = Image.alpha_composite(image, layer).convert("RGB")
    draw = ImageDraw.Draw(image)
    for index, instance in enumerate(row["instances"]):
        colour = COLOURS[index % len(COLOURS)] if index in used else (170, 170, 170)
        points = [(x * SCALE, y * SCALE) for x, y in instance["polygon"]]
        draw.polygon(points, outline=colour, width=2)
        x = max(0, min(p[0] for p in points))
        y = min(p[1] for p in points) - 16
        y = y if y >= 0 else min(SIDE - 16, max(p[1] for p in points) + 2)
        tag = str(index + 1)
        draw.rectangle([x, y, x + draw.textlength(tag, font=small) + 6, y + 15], fill=(20, 20, 20))
        draw.text((x + 3, y), tag, font=small, fill=colour)
    return image


def page(row, crops, shown, path, fonts):
    small, bold, head = fonts
    used, readings = used_of(row), readings_of(row, crops)
    count = len(row["instances"])
    union = np.zeros(GRID, dtype=bool)
    total = np.zeros(GRID, dtype=int)
    for cells, _ in used.values():
        union |= cells
        total += cells
    width = LEFT * 2 + 2 * SIDE + GAP
    table_top = 96 + SIDE + 30
    height = table_top + 28 + 20 * count + 14
    sheet = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(sheet)
    reasons = ", ".join(f"box {index + 1}: {WHY[key]}" for index, key in shown)
    draw.text((LEFT, 10), f"{TITLE}  ·  {row['id']}  ·  bind (C4): the image cells that each text prompt's tokens reach", font=head, fill=INK)
    draw.text(
        (LEFT, 34),
        "Each square is one 32x32 px image cell (16x16 grid). A coloured cell can look at the tokens of the text box of that colour; an uncoloured cell sees only the fixed instruction.",
        font=small,
        fill=MUTED,
    )
    draw.text(
        (LEFT, 52),
        f"White marker = cell shared by two or more boxes ({int((total > 1).sum())} here).  Text cells: {int(union.sum())} of 256 ({100 * union.mean():.0f} % of the image).  Shown before for {reasons}.",
        font=small,
        fill=MUTED,
    )
    for number, (label, source) in enumerate(
        (("HQ ground truth", row["hq"]), ("C4 bind output", R / "oracle" / NAME / "C4" / f"{row['id']}.png"))
    ):
        x = LEFT + number * (SIDE + GAP)
        draw.text((x, 76), label, font=bold, fill=INK)
        sheet.paste(panel(source, row, used, small), (x, 96))
    widths = [40, 230, 150, 110, 120, 110, 300]
    starts = [LEFT]
    for value in widths[:-1]:
        starts.append(starts[-1] + value)
    y = table_top
    names = ["#", "text prompt (true string)", "given as", "tokens", "cells reached", "text height", "read in the bind output"]
    for x, name in zip(starts, names):
        draw.text((x, y), name, font=bold, fill=INK)
    y += 24
    draw.line([(LEFT, y - 4), (width - LEFT, y - 4)], fill=(210, 210, 215))
    for index, instance in enumerate(row["instances"]):
        colour = COLOURS[index % len(COLOURS)] if index in used else (170, 170, 170)
        draw.rectangle([starts[0], y + 2, starts[0] + 12, y + 14], fill=colour)
        draw.text((starts[0] + 18, y), str(index + 1), font=bold, fill=INK)
        draw.text((starts[1], y), instance["text"][:30], font=small, fill=INK)
        if index not in used:
            draw.text((starts[2], y), "not used: outside the allowed characters, too long, or off the image", font=small, fill=MUTED)
        else:
            cells, tokens = used[index]
            shared = int((cells & (total > 1)).sum())
            draw.text((starts[2], y), ("\"" + instance["text"] + "\"")[:20], font=small, fill=MUTED)
            draw.text((starts[3], y), str(tokens), font=small, fill=INK)
            draw.text((starts[4], y), f"{int(cells.sum())}" + (f"  ({shared} shared)" if shared else ""), font=small, fill=INK)
            if index in readings:
                box = readings[index]
                draw.text((starts[5], y), f"{box['side']:.0f} px", font=small, fill=MUTED)
                draw.text((starts[6], y), box["reading"]["C4"] or "(nothing)", font=bold, fill=GOOD if box["ok"]["C4"] else BAD)
        y += 20
    sheet.crop((0, 0, width, y + 10)).save(path)
    print("written", path.name, (width, y + 10))


def statistics_of(rows):
    per_instance, covered, shared, tokens = [], [], [], []
    for row in rows.values():
        used = used_of(row)
        if not used:
            continue
        total = np.zeros(GRID, dtype=int)
        for cells, _ in used.values():
            total += cells
        covered.append(float((total > 0).mean()))
        for cells, count in used.values():
            per_instance.append(int(cells.sum()))
            tokens.append(count)
            shared.append(bool((cells & (total > 1)).any()))
    q = statistics.quantiles(per_instance, n=10)
    print(f"{NAME}: {len(per_instance)} instances in {len(covered)} images")
    print(f"  cells per instance: median {statistics.median(per_instance)}, 10-90% {q[0]:.0f}-{q[-1]:.0f}, max {max(per_instance)} (of 256)")
    print(f"  tokens per instance: median {statistics.median(tokens)}, max {max(tokens)}")
    print(f"  share of the image's cells that reach some text: median {100 * statistics.median(covered):.1f} %, mean {100 * statistics.mean(covered):.1f} %")
    print(f"  instances that share at least one cell with another instance: {100 * statistics.mean(shared):.1f} %")


def main():
    rows, crops = load()
    statistics_of(rows)
    fonts = (ImageFont.truetype(FONT, 13), ImageFont.truetype(BOLD, 13), ImageFont.truetype(BOLD, 15))
    order, shown = [], {}
    for image_id, index, key in chosen(rows, crops):
        if image_id not in shown:
            order.append(image_id)
            shown[image_id] = []
        shown[image_id].append((index, key))
    OUT.mkdir(parents=True, exist_ok=True)
    for number, image_id in enumerate(order, 1):
        page(rows[image_id], crops, shown[image_id], OUT / f"token_areas_{NAME}_{number:02d}_{image_id}.png", fonts)


main()
