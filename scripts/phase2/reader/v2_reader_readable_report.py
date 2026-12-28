"""What the trained reader's labels say (CPU), after v2_reader_readable.py.

    python v2_reader_readable_report.py --set development     table by word height against the recognizers
                                                              -> SET/trained_reader_low_quality_report.json / .md
    python v2_reader_readable_report.py --set training        LEAK CHECK (were the crops that the first run had been shown more
                                                              often "readable"?) -> SET/trained_reader_low_quality_leak_check.json / .md,
                                                              then the target statistics of both standards
                                                              -> SET/targets_low_quality_recognizers_or_trained_reader.json
    python v2_reader_readable_report.py --contact-sheet       12 panel images, degraded and with the text hidden
                                                              -> development/text_hidden_examples.png

The target statistics need the recognizers' readings_low_quality of the set; if they are missing this is said and left out.
"""

import argparse
import io
import json

import paths  # first: it puts this tree on the path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import v2_common as common
import v2_reader_readable_rule as rule
import v2_targets

COLUMNS = {
    "words": "words",
    "recognizers": "recognizers read it",
    "reader": "trained reader, new rule",
    "both": "both",
    "either": "either (union)",
    "added": "added by the reader",
    "image_exact": "reader exact on the image",
    "scene_guess": "of these also exact with the text hidden (excluded)",
    "not_blank": "exact on the image, not on a blank one (the earlier count)",
    "only_blank_fails": "of the earlier count: exact with the text hidden, so a guess from the scene",
    "control": "control: exact with the text hidden, not on the image",
}


def joined(images, readings, teacher):
    """One entry per word that has a target."""
    words = []
    for row in images.rows:
        if "without_target" in teacher[row["id"]]:
            continue
        for n, (item, one, two) in enumerate(zip(row["instances"], readings[row["id"]]["words"], teacher[row["id"]]["words"], strict=True)):
            words.append({"id": row["id"], "index": n, "text": item["text"], "size": common.size_of(item), "panel": row.get("panel_position") is not None,
                          "parseq": one["parseq"], "trocr": one["trocr"], "recognizers": one["readable"], **two})  # fmt: skip
    return words


def count(words):
    a, b = [w["recognizers"] for w in words], [w["readable"] for w in words]
    image, hidden, blank = ([w[f"{name}_exact"] for w in words] for name in ("image", "hidden", "blank"))
    earlier = [x and not y for x, y in zip(image, blank)]
    return {
        "words": len(words), "recognizers": sum(a), "reader": sum(b), "both": sum(x and y for x, y in zip(a, b)),
        "either": sum(x or y for x, y in zip(a, b)), "added": sum(y and not x for x, y in zip(a, b)), "image_exact": sum(image),
        "scene_guess": sum(x and y for x, y in zip(image, hidden)), "not_blank": sum(earlier),
        "only_blank_fails": sum(x and y for x, y in zip(earlier, hidden)), "control": sum(y and not x for x, y in zip(image, hidden)),
    }  # fmt: skip


def table(words):
    return {size: count([w for w in words if size in ("all", w["size"])]) for size in ("all", *common.sizes())}


def development_report(images):
    readings, (record, teacher) = images.product("readings_low_quality")[1], images.product(rule.PRODUCT)
    words = joined(images, readings, teacher)
    groups = {"64 panel images": table([w for w in words if w["panel"]])}
    if len(images.rows) > 64:
        groups[f"all {len(images.rows)} development images (the panel is among them)"] = table(words)

    def short(word):
        return {key: word[key] for key in ("id", "index", "text", "size", "parseq", "trocr", "image_nll", "hidden_nll", "blank_nll")}

    result = {"trained_reader_sha256": record["sha256"], "images_without_target": record["images_without_target"], "columns": COLUMNS, "groups": groups,
              "added_by_the_reader": [short(w) for w in words if w["readable"] and not w["recognizers"]],
              "guessed_from_the_scene": [short(w) for w in words if w["image_exact"] and w["hidden_exact"]]}  # fmt: skip
    out = [f"# Words readable for the recognizers and for the trained reader: {images.folder.name}", "",
           f"Words of crops with a target; {result['images_without_target']} images have none (a phrase as annotation). The control shows how often a word "
           "changes to exact by chance: without letters in the image, this column and the new rule would be equal.", ""]  # fmt: skip
    for name, sizes in groups.items():
        out += [f"## {name}", "", "| word height | " + " | ".join(COLUMNS.values()) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
        out += ["| " + " | ".join([size, *(str(line[key]) for key in COLUMNS)]) + " |" for size, line in sizes.items()] + [""]
    for key, title in (("added_by_the_reader", "Added by the reader (true word; PARSeq; TrOCR)"), ("guessed_from_the_scene", "Also exact with the text hidden")):
        chosen = [w for w in result[key] if w["text"]]
        out += [f"## {title}: {len(chosen)}", ""] + [f"- {w['id']} {json.dumps([w['text'], w['parseq'], w['trocr']], ensure_ascii=False)}, {w['size']}; "
                                                    f"mean NLL image {w['image_nll']:.2f}, hidden {w['hidden_nll']:.2f}" for w in chosen] + [""]  # fmt: skip
    return write(images, f"{rule.PRODUCT}_report", result, out)


def write(images, name, result, lines):
    common.write_json(images.folder / f"{name}.json", result)
    text = "\n".join(lines) + "\n"
    common.write_bytes(images.folder / f"{name}.md", text.encode())
    return text


def percent(value):
    return "-" if value is None else f"{100 * value:.2f}"


def leak_report(images, presentations=None):
    shown, seen = presentations or rule.first_run_presentations(images)
    record, teacher = images.product(rule.PRODUCT)
    result = {"trained_reader_sha256": record["sha256"], "presentations": shown, **rule.leak_check(images, teacher, seen)}
    out = [f"# Leak check of {images.folder.name}: crops that the first run had been shown by step 3,000 against the others", ""]
    if result["contaminated"]:
        out += ["*" * 100, "WARNING: SEEN CROPS ARE CLEARLY MORE OFTEN READABLE FOR THE TRAINED READER in: " + "; ".join(result["seen_crops_are_more_often_readable_in"]) + ".",
                "The label is contaminated by memorisation for these crops. Train with only_unseen (--only-unseen-by-the-teacher).", "*" * 100, ""]  # fmt: skip
    else:
        out += ["No size bin and no severity shows a higher rate for seen crops (whole interval above 0).", ""]
    out += [f"{shown['seen_by_the_teacher']} of {shown['images']} crops were shown (presentation below {shown['identity']['shown_by_the_checkpoint']}), once each. "
            "The order of the stream is random, so without memorisation the rates are equal. Intervals: 95 % for all words, 99 % for a size; "
            "the words of a crop are not taken as independent.", ""]  # fmt: skip
    for part, keys in result["tables"].items():
        out += [f"## {'all crops' if part == 'all' else part}", "", "| flag | word height | seen: words, % | unseen: words, % | seen minus unseen, points |", "|---|---|---|---|---|"]
        for key, lines in keys.items():
            for size, line in lines.items():
                cells = [f"{line[name]['words']}, {percent(line[name]['rate'])}" for name in ("seen", "unseen")]
                out.append(f"| {key} | {size} | {cells[0]} | {cells[1]} | {percent(line['difference'])} [{percent(line['low'])}, {percent(line['high'])}] |")
        out += [""]
    return write(images, f"{rule.PRODUCT}_leak_check", result, out)


def target_report(images, tokenizer):
    """The statistics of v2_targets.py for the default standard, the union, and the union without the crops shown."""
    readings_sha256, first = rule.recognizer_labels(images)
    chosen = {rule.RECOGNIZERS: ({"standard": rule.RECOGNIZERS, "readings_sha256": readings_sha256}, first),
              rule.UNION: rule.union(images, "low_quality")}  # fmt: skip
    if (images.folder / f"{rule.PRESENTATIONS}.json").is_file():
        chosen[f"{rule.UNION}, only_unseen_by_the_teacher"] = rule.union(images, "low_quality", True)
    result = {}
    for name, (used, labels) in chosen.items():
        rows = {key: {"words": [{"readable": value} for value in values]} for key, values in labels.items()}
        sizes = {size: [0, 0] for size in ("all", *common.sizes())}
        for row in images.rows:
            for item, value in zip(row["instances"], labels[row["id"]], strict=True):
                for size in ("all", common.size_of(item)):
                    sizes[size][0] += 1
                    sizes[size][1] += value
        result[name] = {"identity": used, "words_and_readable_words_by_size": sizes, "images_without_a_readable_word": sum(not any(v) for v in labels.values()),
                        "by_severity": v2_targets.readable_by_severity(images.rows, rows),
                        "rules": v2_targets.token_statistics([(row["instances"], labels[row["id"]]) for row in images.rows], tokenizer)}  # fmt: skip
    common.write_json(images.folder / f"targets_low_quality_{rule.UNION}.json", {"standards": result})
    out = ["standard: readable words of words; under abstain_unreadable: entries, of them left blank, tokens by kind"]
    for name, line in result.items():
        numbers = line["rules"][v2_targets.ABSTAIN]
        total, good = line["words_and_readable_words_by_size"]["all"]
        out.append(f"{name}: {good} of {total}; {numbers['entries']}, {numbers['entries_with_empty_text']}, {numbers['tokens_by_kind']}")
    return "\n".join(out)


def contact_sheet(images, count=12, side=384):
    """Pairs (degraded, text hidden) of the first panel images, three pairs in a row."""
    rows = sorted((r for r in images.rows if r.get("panel_position") is not None), key=lambda r: r["panel_position"])[:count]
    gap, title, across = 12, 34, 3
    sheet = Image.new("RGB", (across * (2 * side + 2 * gap) + gap, -(-len(rows) // across) * (side + title + gap) + gap), "white")
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(13)
    for n, row in enumerate(rows):
        x, y = gap + n % across * (2 * side + 2 * gap), gap + n // across * (side + title + gap)
        array = common.input_image(images, row, "low_quality", None)
        hidden = rule.text_hidden(array, [word["polygon"] for word in row["instances"]])
        words = " ".join(word["text"] for word in row["instances"]).encode("ascii", "replace").decode()
        draw.text((x, y), f"{row['id']}: degraded | text hidden\n{words[:105]}", fill="black", font=font)
        for k, picture in enumerate((array, hidden)):
            sheet.paste(Image.fromarray(picture).resize((side, side), Image.Resampling.LANCZOS), (x + k * (side + 4), y + title))
    buffer = io.BytesIO()
    sheet.save(buffer, format="PNG")
    path = images.folder / "text_hidden_examples.png"
    common.write_bytes(path, buffer.getvalue())
    return path


def hidden_share(images):
    """Mean share of the image that is painted over."""
    return float(np.mean([rule.text_mask([word["polygon"] for word in row["instances"]]).mean() for row in images.rows]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", default=common.DEVELOPMENT)
    parser.add_argument("--contact-sheet", action="store_true")
    args = parser.parse_args()
    images = common.ImageSet(common.FOLDER / args.set)
    if args.contact_sheet:
        print(contact_sheet(images), f"mean share of the image painted over: {hidden_share(images):.3f}")
        return
    labelled = (images.folder / "readings_low_quality.json").is_file()
    missing = f"{args.set} has no complete readings_low_quality yet (reader_v2_build_subset_labels.sh): run this again afterwards for what needs them"
    if images.record["definition"]["kind"].startswith("development"):
        print(development_report(images) if labelled else missing)
        return
    print(leak_report(images), flush=True)
    if not labelled:
        print(missing)
        return
    from transformers import Qwen2TokenizerFast

    print(target_report(images, Qwen2TokenizerFast.from_pretrained(paths.BASE_MODEL, local_files_only=True)))


if __name__ == "__main__":
    main()
