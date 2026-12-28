"""Data audit of the reader's training and development crops: python scripts/phase2/reader/audit.py [--output FILE]

CPU only; reads the annotation file twice, the development images once and the tokenizer. Writes
pixeltair_runs/phase2/track_r/reader_data_audit.json.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "4")
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
# Before the imports: timm reaches W&B, which makes temporary folders. The command that is recorded names it too.
TEMPORARY = "/storage/pixeltair_phase2_tmp/reader/tmp"
os.makedirs(TEMPORARY, exist_ok=True)
os.environ["TMPDIR"] = TEMPORARY

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import paths  # noqa: E402  (first: it puts this tree on the path)

import evalcommon  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import data  # noqa: E402
import labels  # noqa: E402
import reading  # noqa: E402
import scoring  # noqa: E402
from scalesr.data.degradation import Degradation  # noqa: E402
from scalesr.data.satext import ids_sha256, read_ids, source_image  # noqa: E402
from scalesr.fingerprint import file_sha256  # noqa: E402
from scalesr.losses.ocr import OCRLoss, Recognizer  # noqa: E402
from scalesr.third_party.sensenova_u1.conversation import get_conv_template  # noqa: E402

SEED = 123
TEST_IDS = paths.TREE / "configs/pixeltair/satext_test_ids.txt"
TEST_IDS_SHA256 = "92298eb980f0626740a4218412771120a4a8b3a04daa854bf0c29f78c985aced"
STORED_ANSWERS = paths.STORED_READINGS / "raw.jsonl"
EDGES = (16, 24, 32, 48)  # those of scripts/phase2/evaluation/conventions.py, closed on the left
SIZES = ("below 16 px", "16 to below 24 px", "24 to below 32 px", "32 to below 48 px", "48 px and above")
COUNT_EDGES = (2, 3, 5, 9, 17, 33)
COUNTS = ("1", "2", "3-4", "5-8", "9-16", "17-32", "33 and more")
BUDGETS = (768, 1024, 1536, 2048, 3072, 4096)
STOP_SHARE = 0.03
usable = OCRLoss(None, object.__new__(Recognizer)).usable  # as in build_dev_split.py: PARSeq is not loaded


def size_of(instance):
    return SIZES[sum(evalcommon.short_side(instance["polygon"]) >= edge for edge in EDGES)]


def count_bin(count):
    return COUNTS[sum(count >= edge for edge in COUNT_EDGES)] if count else "0"


def ordered(counter, names):
    return {name: counter[name] for name in names if name in counter or name != "0"}


def numbers(values):
    values = np.asarray(values)
    return {
        "crops": len(values),
        "mean": round(float(values.mean()), 2),
        **{f"p{q:g}": round(float(np.percentile(values, q)), 1) for q in (50, 90, 99, 99.9)},
        "maximum": int(values.max()),
        "above": {str(budget): int((values > budget).sum()) for budget in BUDGETS},
    }


class Tokens:
    def __init__(self):
        from transformers import Qwen2TokenizerFast

        self.tokenizer = Qwen2TokenizerFast.from_pretrained(paths.BASE_MODEL, local_files_only=True)
        template = json.loads((paths.BASE_MODEL / "config.json").read_text())["template"]
        self.end_token = get_conv_template(template).sep.strip()  # as Phase-1's NativeReader finds it
        self.end = self.tokenizer.convert_tokens_to_ids(self.end_token)
        self.prefix = paths.phase1("protocol").PROMPT["answer_prefix"]
        self.prefix_ids = self.ids(self.prefix)

    def ids(self, text):
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def answer(self, text):
        """The supervised tokens, the end of the turn included."""
        return [*self.ids(text), self.end]

    def boundary_is_clean(self, text):
        return self.ids(self.prefix + text) == self.prefix_ids + self.ids(text)


def content_of(instances):
    texts = [item["text"] for item in instances]
    return {
        "crops_with_more_than_32_instances": len(texts) > 32,
        "crops_with_a_repeated_string": len(set(texts)) < len(texts),
        "instances_not_ascii": sum(not text.isascii() for text in texts),
        "instances_longer_than_25_characters": sum(len(text) > 25 for text in texts),
        "instances_failing_the_generator_rule_OCRLoss.usable": sum(not usable(item) for item in instances),
    }


def audit(crops, tokens):
    """crops: iterable of (id, instances) as SATextDataset.instances gives them."""
    crops = [(name, instances, labels.target(instances)) for name, instances in crops]
    per_crop, sizes, geometry = Counter(), Counter(), Counter()
    target_content, all_content = Counter(), Counter()
    reasons, dropped_counts, dropped_sizes = {}, Counter(), Counter()
    changed = tied = several = 0
    line_counts, lengths, all_lengths, unclean = Counter(), [], [], 0
    parse = paths.phase1("protocol").parse_answer
    for name, instances, target in crops:
        per_crop[count_bin(len(instances))] += 1
        crop_sizes = [size_of(item) for item in instances]
        sizes.update(crop_sizes)
        content = content_of(instances)
        all_content.update(content)
        boxes = []
        for item in instances:
            points = np.asarray(item["polygon"], dtype=np.float64)
            low, high = points.min(0), points.max(0)
            box = labels.word_box(points)
            boxes.append(box)
            geometry["box_without_area_before_rounding"] += bool((high <= low).any())
            geometry["box_without_area_after_rounding_and_clipping"] += box is None
            geometry["polygon_outside_the_frame_clipped"] += bool((low < 0).any() or (high > 512).any())
            geometry["box_touches_the_border"] += box is not None and (0 in box[:2] or 1000 in box[2:])
        if target.quarantine:
            entry = reasons.setdefault(target.quarantine, Counter())
            entry["crops"] += 1
            entry["instances_in_these_crops"] += len(instances)
            entry["instances_with_a_problem"] += sum(
                box is None or labels.transcript_problem(item["text"]) is not None
                for box, item in zip(boxes, instances)
            )
            dropped_counts[count_bin(len(instances))] += 1
            dropped_sizes.update(crop_sizes)
            # Only its length: what the answer would be with the transcripts as they are.
            valid = [i for i, box in enumerate(boxes) if box is not None]
            places = labels.order([boxes[i] for i in valid])
            answer = labels.serialize(
                [{"box": boxes[valid[i]], "text": instances[valid[i]]["text"]} for i in places]
            )
            all_lengths.append(len(tokens.answer(answer)))
            continue
        target_content.update(content)
        changed += [r["index"] for r in target.records] != list(range(len(instances)))
        several += len(instances) > 1
        tied += len({(y1 + y2, x1) for x1, y1, _, y2 in boxes}) < len(boxes)
        line_counts[len(labels.lines(boxes))] += 1
        length = len(tokens.answer(target.answer))
        lengths.append((length, len(instances), name))
        all_lengths.append(length)
        unclean += not tokens.boundary_is_clean(target.answer)
        parsed = parse({"finished": True, "answer": tokens.prefix + target.answer})
        if [word["text"] for word in parsed["words"]] != [record["text"] for record in target.records]:
            raise ValueError(f"{name}: the parser does not give the target back: {parsed}")
    kept, quarantined = len(lengths), len(crops) - len(lengths)
    kept_instances = sum(count for _, count, _ in lengths)
    values = [length for length, _, _ in lengths]
    return {
        "crops": len(crops),
        "instances": sum(sizes.values()),
        "crops_by_instance_count": ordered(per_crop, ("0", *COUNTS)),
        "most_instances": max(len(instances) for _, instances, _ in crops),
        "instances_by_word_size": ordered(sizes, SIZES),
        "quarantine": {
            "crops": quarantined,
            "share_of_crops": round(quarantined / len(crops), 5),
            "instances_in_these_crops": sum(entry["instances_in_these_crops"] for entry in reasons.values()),
            "by_reason": reasons,
            "crops_by_instance_count": ordered(dropped_counts, ("0", *COUNTS)),
            "instances_by_word_size": ordered(dropped_sizes, SIZES),
        },
        "targets": {"crops": kept, "instances": kept_instances},
        "target_content": target_content,
        "content_of_all_crops_before_quarantine": all_content,
        "geometry_instances": geometry,
        "order": {
            "version": labels.VERSION,
            "crops_whose_order_differs_from_the_annotation": changed,
            "share_of_targets": round(changed / kept, 5),
            "targets_with_more_than_one_instance": several,
            "share_of_those": round(changed / several, 5) if several else None,
            "crops_with_a_tie_in_every_geometric_key": tied,
            "crops_by_number_of_lines": {str(n): line_counts[n] for n in sorted(line_counts)},
        },
        "target_tokens_end_of_turn_included": {
            **numbers(values),
            "tokens_per_instance": round(sum(values) / kept_instances, 3),
            "longest": [
                {"id": name, "tokens": length, "instances": count}
                for length, count, name in sorted(lengths, key=lambda item: (-item[0], item[2]))[:20]
            ],
            "maximum_with_quarantined_crops_as_annotated": max(all_lengths),
            "targets_whose_first_token_merges_with_the_prefix": unclean,
        },
        "parser_returns_every_target": True,  # else this function has raised
    }


def annotation_facts(path):
    """Over every record of the file, the excluded ones too."""
    content = path.read_bytes()
    records = json.loads(content)
    facts, fields, longest = Counter(), set(), 0
    for record in records.values():
        items = record["0"]["text_instances"]
        facts["crops"] += 1
        facts["crops_without_instances"] += not items
        facts["instances"] += len(items)
        facts["crops_with_one_instance"] += len(items) == 1
        spaces = [len(item["text"].split()) > 1 for item in items]
        facts["instances_with_white_space_inside"] += sum(spaces)
        facts["crops_with_white_space_inside_a_transcript"] += any(spaces)
        for item in items:
            fields |= item.keys()
            facts["empty_transcripts"] += not item["text"].strip()
            facts["transcripts_with_white_space_at_an_end"] += item["text"] != item["text"].strip()
            facts["instances_with_a_control_character"] += labels.transcript_problem(item["text"]) == labels.CONTROL
            facts["instances_not_ascii"] += not item["text"].isascii()
            longest = max(longest, len(item["text"]))
    return {**facts, "longest_transcript": longest, "fields": sorted(fields)}


def stored_answers(tokens):
    """How the serializer and the tokenizer compare with what the original reader generated."""
    protocol, counts, tokens_equal = paths.phase1("protocol"), Counter(), 0
    for line in STORED_ANSWERS.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        text = record["answer"].removeprefix(tokens.prefix)
        parsed = protocol.parse_answer(record)
        if parsed["status"] != "parsed":
            kind = "finished, no text at all" if record["finished"] and not text else parsed["status"]
            counts[kind] += 1
            continue
        entries = protocol.entries_of(record["answer"])
        again = labels.serialize([{"box": e["bbox_2d"], "text": e["text_content"]} for e in entries])
        kind = "non-empty list" if entries else "empty list"
        counts[f"{kind}, " + ("reproduced byte for byte" if again == text else "NOT reproduced")] += 1
        tokens_equal += tokens.answer(again) == record["token_ids"]
    return {**counts, "parsed_answers_whose_tokenization_is_the_generated_token_ids": tokens_equal}


def label_ceiling(rows, tokens):
    """The localized score of the development targets themselves, given as answers of a reader."""
    chosen, predictions = [], {}
    for row in rows:
        target = labels.target(row["instances"])
        if target.quarantine is None:
            chosen.append(row)
            record = {"finished": True, "answer": tokens.prefix + target.answer}
            predictions[row["id"]] = reading.prediction(row["id"], record)
    result = scoring.score(chosen, predictions)
    missed = Counter(word["id"] for word in result["words"] if not word["matched"])
    return {
        "meaning": "scoring.score of (thinking prefix + target) of every development crop with a target, against its "
        "polygons: what a reader reaches that writes exactly its labels. The loss is that of the axis-aligned box of "
        "a rotated word, which overlaps the polygon by 0.5 or less",
        "crops": len(chosen),
        "instances": len(result["words"]),
        "crops_with_an_unmatched_word": len(missed),
        "by_word_size": {
            size: {
                "ground_truth": part["ground_truth"],
                "predictions": part["predictions"],
                "matched": part["matched"],
                "detection": part["detection"],
                "official": part["official"],
            }
            for size, part in result["localized"].items()
        },
    }


def lineage(rows):
    """Remakes every development input from its clean image and recorded seed."""
    degradation, different = Degradation(paths.DEGRADATION), []
    for row in rows:
        made = data.low_quality(degradation, paths.TRAIN_DATA / f"images/{row['id']}.jpg", row["seed"])
        with Image.open(paths.DEV_SPLIT / f"lq/{row['id']}.png") as stored:
            if not np.array_equal(np.asarray(made), np.asarray(stored)):
                different.append(row["id"])
    return {"development_images_remade": len(rows), "not_equal_pixel_for_pixel": different}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=paths.RECORDS / "reader_data_audit.json")
    args = parser.parse_args()
    started, clock = time.strftime("%Y-%m-%d %H:%M:%S %z"), time.perf_counter()
    torch.set_num_threads(4)
    here = Path(__file__).resolve().parent
    code = {name: file_sha256(here / name) for name in ("labels.py", "data.py", "audit.py", "paths.py", "reading.py", "scoring.py")}
    if file_sha256(paths.DEV_MANIFEST) != paths.DEV_MANIFEST_SHA256:
        raise ValueError(f"{paths.DEV_MANIFEST} changed")
    tokens = Tokens()
    source = data.ReaderData(
        paths.TRAIN_DATA, paths.DEGRADATION, paths.EXCLUDE_IDS, paths.EXCLUDE_SHA256, SEED
    )
    dataset = source.dataset
    rows = [json.loads(line) for line in paths.DEV_MANIFEST.read_text(encoding="utf-8").splitlines()]
    images = [json.loads(line) for line in (paths.DEV_SPLIT / "images.jsonl").read_text().splitlines()]
    test_ids = read_ids(TEST_IDS)
    if ids_sha256(test_ids) != TEST_IDS_SHA256:
        raise ValueError(f"{TEST_IDS} changed")
    training_sources = {source_image(name) for name in dataset.ids}
    overlap = {
        "test_sources_in_training": len(training_sources & {source_image(name) for name in test_ids}),
        "development_sources_in_training": len(training_sources & {source_image(row["id"]) for row in rows}),
    }
    if any(overlap.values()):
        raise ValueError(f"Sources are shared: {overlap}")
    development = [
        (
            row["id"],
            [
                {"text": item["text"], "polygon": np.asarray(item["polygon"], dtype=np.float32).reshape(16, 2)}
                for item in row["instances"]
            ],
        )
        for row in rows
    ]
    result = {
        "split": {**source.split, **overlap, "training_sources": len(training_sources)},
        "annotation_file_all_crops": annotation_facts(paths.TRAIN_DATA / "restoration_dataset.json"),
        "definitions": {
            "training": "the crops left by the exclusion list, before quarantine; 'targets' are what is trained on",
            "development": "rows of dev_manifest.jsonl; text as it is, polygon as float32 [16, 2], the form of "
            "SATextDataset.instances",
            "word_size": "evalcommon.short_side: short side of the minimum-area rotated rectangle around the polygon "
            "in the 512x512 frame; bins of scripts/phase2/evaluation/conventions.py, closed on the left",
            "over_all_crops_of_a_part": "crops_by_instance_count, instances_by_word_size and geometry_instances count "
            "quarantined crops too; target_content, order and target_tokens count only the crops with a target",
            "box_touches_the_border": "a coordinate 0 or 1000 after rounding",
            "tie": "two boxes of a crop with equal vertical centre and equal x-min: the annotation index decides",
        },
        "training": audit(((name, dataset.instances(i)) for i, name in enumerate(dataset.ids)), tokens),
        "development": audit(development, tokens),
        "score_of_the_development_labels_themselves_upper_limit_of_localization": label_ceiling(rows, tokens),
        "stored_answers_of_the_original_reader": stored_answers(tokens),
        "low_quality_lineage": lineage(images),
        "tokenizer": {"folder": str(paths.BASE_MODEL), "end_of_turn": tokens.end_token, "id": tokens.end},
    }
    share = result["training"]["quarantine"]["share_of_crops"]
    if result["training"]["targets"]["crops"] != source.split["kept"]:
        raise ValueError("The audit and ReaderData disagree on the kept crops")
    longest = result["development"]["target_tokens_end_of_turn_included"][
        "maximum"
    ]
    fitting = [budget for budget in BUDGETS if budget >= longest]
    result["decoding_budget"] = {
        "rule": f"the smallest of {BUDGETS} that holds every development target, end token included",
        "development_crops": len(development),
        "development_targets": result["development"]["targets"]["crops"],
        "development_crops_without_a_target": result["development"]["quarantine"]["crops"],
        "manifest_rows_without_a_target": [  # counted from 0
            row for row, (_, instances) in enumerate(development) if labels.target(instances).quarantine
        ],
        "longest_if_those_were_serialized_as_annotated": result["development"][
            "target_tokens_end_of_turn_included"
        ]["maximum_with_quarantined_crops_as_annotated"],
        "longest_development_target": longest,
        "budget": fitting[0] if fitting else None,
    }
    result["quarantine_stop_rule"] = {"limit": STOP_SHARE, "share": share, "passed": share <= STOP_SHARE}
    read = [
        paths.EXCLUDE_IDS, TEST_IDS, paths.DEV_MANIFEST, paths.DEV_SPLIT / "images.jsonl", STORED_ANSWERS,
        paths.DEGRADATION, *(paths.BASE_MODEL / name for name in ("tokenizer.json", "tokenizer_config.json",
        "vocab.json", "merges.txt", "config.json") if (paths.BASE_MODEL / name).is_file()),
    ]
    result["provenance"] = {
        "started": started,
        "seconds": round(time.perf_counter() - clock, 1),
        "command": [f"TMPDIR={TEMPORARY}", sys.executable, *sys.argv],
        "annotations_sha256": source.split["annotations_sha256"],
        "files_sha256": {str(path): file_sha256(path) for path in read},
        "code_sha256": code,
        "phase1_sha256": paths.phase1_hashes(),
    }
    temporary = args.output.with_name(f".{args.output.name}.partial")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
