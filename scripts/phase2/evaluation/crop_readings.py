"""Read every ground-truth word of the conditions on fixed crops with two recognizers (one GPU, ScaleSR env).

    CUDA_VISIBLE_DEVICES=N python crop_readings.py --plan OUTPUT

Crops are rectified on the GROUND-TRUTH polygon. The reading is ves_audit/read_crops.py::read_view of Phase 1:
PARSeq at 32x128 through read_cell of the harness, TrOCR (microsoft/trocr-base-str) at 64x256. All conditions
are read in the same order and the same batches: the words the harness's crop score reads (`read`: its text
filter, and something left after normalize_text), image after image. Other words get no reading.
`scorable` is `read` and OCRLoss.usable: these words enter every crop accuracy.
One result file per condition, OUTPUT/crops/<condition>.json. A condition with an earlier evaluation that has a
PARSeq crop score must give the same PARSeq readings, word for word, or no result is written.
"""
import argparse
from pathlib import Path

import conventions
from conventions import common

CODE = ("crop_readings.py",)


def inputs(plan, name):
    return {"images": plan.digest(name), "manifest": plan.data["manifest_sha256"], "parseq": conventions.PARSEQ_SHA256,
            "saved_crops": plan.conditions[name].get("saved_crops_sha256"), "code": conventions.code_digest(*CODE)}


def word_entries(rows, selected, usable, readings, unfinished):
    """{id: [entry of every ground-truth word]} in the order of the manifest."""
    words = {}
    for row in rows:
        chosen, found = set(selected[row["id"]]), []
        for index, instance in enumerate(row["instances"]):
            key, read = (row["id"], index), index in chosen
            found.append({
                "read": read, "scorable": bool(read and usable(instance)),
                "parseq": readings["parseq"][key] if read else None,
                "trocr": readings["independent"][key] if read else None,
                "trocr_finished": key not in unfinished if read else None})
        words[row["id"]] = found
    return words


def differing(words, saved):
    """Words whose PARSeq reading is not that of a saved crop score of the harness; both must hold the same words."""
    old = {(name, item["index"]): item["reading"] for name, items in saved["per_image"].items() for item in items}
    new = {(name, index): word["parseq"] for name, found in words.items() for index, word in enumerate(found) if word["read"]}
    if set(old) != set(new):
        raise SystemExit("the saved crop score holds other words")
    return sorted([*key, old[key], new[key]] for key in old if old[key] != new[key])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0", help="cpu: smoke plans only")
    args = parser.parse_args()
    plan, device = conventions.Plan(args.plan), args.device
    if device == "cpu" and not plan.data["smoke"]:
        raise SystemExit("a full evaluation is made on a card")
    todo = [name for name in plan.conditions if conventions.finished(plan.output / "crops" / (name + ".json"), inputs(plan, name)) is None]
    if not todo:
        print("crop readings: nothing to do")
        return
    if common.sha256(conventions.PARSEQ) != conventions.PARSEQ_SHA256:
        raise SystemExit("%s is not the reviewed checkpoint" % conventions.PARSEQ)
    read_crops = conventions.phase1_package("ves_audit.read_crops")
    import crops as crop_score
    import torch
    from scalesr.losses.ocr import OCRLoss, load_recognizer

    recognizers = conventions.phase1_package("common.recognizers")
    if read_crops.crop_score is not crop_score or crop_score.common is not common:
        raise SystemExit("Phase 1 uses another copy of the harness")
    if device != "cpu" and torch.cuda.device_count() != 1:
        raise SystemExit("exactly one card has to be visible")
    parseq, independent = load_recognizer(conventions.PARSEQ, device), recognizers.load_independent(device)
    usable = OCRLoss({}, parseq).usable
    selected, counts = crop_score.select_instances(plan.rows)
    failed = []
    for name in todo:
        views, unfinished = read_crops.read_view(
            plan.rows, lambda row: plan.image(name, row["id"]), selected, parseq, independent, device)
        words = word_entries(plan.rows, selected, usable, views, unfinished)
        entry, different = plan.conditions[name], None
        if entry.get("saved_crops"):
            if common.sha256(entry["saved_crops"]) != entry["saved_crops_sha256"]:
                raise SystemExit("%s changed after `prepare`" % entry["saved_crops"])
            different = differing(words, common.read_json(entry["saved_crops"]))
            if different:
                print("%s: %d PARSeq readings differ from %s: %s" % (name, len(different), entry["saved_crops"], different[:5]))
                failed.append(name)
                continue
        conventions.save(
            plan.output / "crops" / (name + ".json"), inputs(plan, name), words=words, counts=counts,
            compared_with_saved=entry.get("saved_crops"),
            recognizers={"parseq": conventions.PARSEQ_SHA256, "trocr": independent.weights_sha256})
        print("%s: %d words read, %d TrOCR readings never ended%s" % (
            name, counts["scored"], len(unfinished),
            "" if different is None else ", PARSeq equal to the saved crop score"), flush=True)
    if failed:
        raise SystemExit("PARSeq acceptance failed: %s" % ", ".join(failed))


if __name__ == "__main__":
    main()
