import argparse
import json
from pathlib import Path

import numpy as np

from scalesr.data.satext import text_instances
from scalesr.instances import eligible_text


def row(name, lq, hq, instances):
    return {
        "id": name,
        "lq": str(lq),
        "hq": str(hq),
        "evaluator_filename": f"{name}.png",
        "instances": instances,
    }


def realtext_rows(source):
    rows = []
    for line in Path(source).read_text().splitlines():
        item = json.loads(line)
        if (item["annotation_width"], item["annotation_height"]) != (512, 512):
            raise ValueError(f"Expected 512x512 annotations: {item['image_id']}")
        if item["evaluator_filename"] != item["image_id"] + ".png":
            raise ValueError(f"Unexpected evaluator filename: {item['evaluator_filename']}")
        instances = [
            {"text": i["text"], "polygon": np.reshape(i["polygon"], (-1, 2)).tolist()}
            for i in item["instances"]
        ]
        rows.append(row(item["image_id"], item["lq"], item["hq"], instances))
    return rows


def match_text(polygon, candidates, name):
    """Text of the original instance with this polygon; each original is used once."""
    for index, candidate in enumerate(candidates):
        original = np.asarray(candidate["polygon"])
        if original.shape == polygon.shape and np.abs(original - polygon).max() < 1e-3:
            return candidates.pop(index)["text"]
    raise ValueError(f"No original instance matches a polygon of {name}")


def satext_instances(coco, records):
    annotations = {}
    for item in coco["annotations"]:
        annotations.setdefault(item["image_id"], []).append(item)
    result = {}
    for image in coco["images"]:
        name = image["id"]
        candidates = list(text_instances(records[name]))
        result[name] = []
        for item in annotations.pop(name, []):
            polygon = np.reshape(item["polys"], (-1, 2))
            result[name].append(
                {"text": match_text(polygon, candidates, name), "polygon": polygon.tolist()}
            )
    if annotations:
        raise ValueError(f"Annotations without an image: {sorted(annotations)[:5]}")
    return result


def write(path, rows, check):
    if len({item["id"] for item in rows}) != len(rows):
        raise ValueError(f"Duplicate ids: {path}")
    if check:
        missing = [p for item in rows for p in (item["lq"], item["hq"]) if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images are missing, first: {missing[0]}")
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows))
    texts = [instance["text"] for item in rows for instance in item["instances"]]
    print(
        f"{path}: {len(rows)} images, {len(texts)} instances, "
        f"{sum(map(eligible_text, texts))} eligible"
    )


def main():
    parser = argparse.ArgumentParser(description="Write the oracle and evaluation manifests")
    parser.add_argument("--output", default="results/pixeltair/manifests")
    parser.add_argument(
        "--realtext",
        default="/collaborator/Agent/results/scalesr_realtext_v1/manifest.jsonl",
    )
    parser.add_argument(
        "--satext-gt",
        default="/work/TAIR_eval/gt_data/samtext/dataset_coco_png.json",
    )
    parser.add_argument(
        "--satext-original",
        default="/mnt/sdb/text_restoration/tair_published/sa_text/restoration_dataset.json",
    )
    parser.add_argument(
        "--satext-images",
        default="/mnt/sdb/s20_ds1_text_restoration/tair_published/sa_text/test",
    )
    parser.add_argument("--no-check", action="store_true", help="Do not test that images exist")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write(output / "realtext.jsonl", realtext_rows(args.realtext), not args.no_check)
    coco = json.loads(Path(args.satext_gt).read_text())
    with open(args.satext_original) as handle:
        instances = satext_instances(coco, json.load(handle))
    images = Path(args.satext_images)
    for level in (1, 2, 3):
        rows = [
            row(name, images / f"LQ_lv{level}" / f"{name}.jpg", images / "HQ" / f"{name}.jpg", items)
            for name, items in instances.items()
        ]
        write(output / f"satext_test_lv{level}.jsonl", rows, not args.no_check)


if __name__ == "__main__":
    main()
