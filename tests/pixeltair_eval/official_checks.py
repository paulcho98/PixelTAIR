"""CPU checks of the official-scorer bridge. Runs inside a spotter environment (no pytest
there); test_official.py starts it. Prints one JSON object per line."""
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/eval"))
from shapely.geometry import Polygon

import evalcommon as common
import official
import score_spotting

SAVED = Path("/collaborator/Agent/results/scalesr_realtext_v1")
JULY = common.GT_DATA / "real_benchmark_jul/dataset_test.zip"
PAIRS = {
    # saved official runs: text_results.json -> scores in log.txt
    "testr": [
        ("realtext", JULY, "outputs/env_wacv27/real_benchmark_%s/budget"),
        ("realtext", JULY, "outputs/agentic_v2_hl/real_benchmark_%s/agent"),
        ("satext", None, "outputs/agentic_v2_hl/samtext_lv3_%s/agent"),
        ("satext", None, "outputs/agentic_v2_hl/samtext_lv3_%s/v1_baseline"),
    ],
    "abcnetv2": [
        ("realtext", None, "outputs/env_wacv27/real_benchmark_%s/budget"),
        ("realtext", None, "outputs/agentic_v2_hl/real_benchmark_%s/agent"),
        ("satext", None, "outputs/agentic_v2_hl/samtext_lv3_%s/agent"),
        ("satext", None, "outputs/agentic_v2_hl/samtext_lv3_%s/v1_baseline"),
    ],
}


def emit(**values):
    print("RESULT " + json.dumps(values), flush=True)


def rows_from_gt(dataset):
    truth = common.read_gt_zip(common.DATASETS[dataset]["gt_zip"])
    return [{"id": i, "instances": [{"text": t, "polygon": [list(p) for p in reversed(points)]} for points, t in items]}
            for i, items in truth.items()]


def published(log):
    """The last scores of each task in a detectron2 log."""
    lines = Path(log).read_text().splitlines()
    scores = {}
    for k, line in enumerate(lines):
        match = re.search(r"copypaste: Task: (\S+)", line)
        if match:
            scores[match.group(1)] = [float(v) for v in lines[k + 2].split("copypaste: ")[1].split(",")]
    return scores


def rounded(result, task):
    return [round(result["scores"][task][k], 4) for k in ("precision", "recall", "f1")]


def check_saved_testr():
    """collaborator's saved TESTR predictions through the complete scorer (847 images)."""
    manifest = [json.loads(line) for line in (SAVED / "manifest.jsonl").read_text().splitlines()]
    rows = [{"id": m["image_id"], "instances": [
        {"text": i["text"], "polygon": [list(p) for p in zip(i["polygon"][::2], i["polygon"][1::2])]}
        for i in m["instances"]]} for m in manifest]
    records = []
    for row in rows:
        saved = json.loads((SAVED / "ocr/scalesr4" / (row["id"] + ".json")).read_text())
        records += [{"image_id": row["id"], "category_id": 1, "polys": p["polygon"], "rec": p["text"],
                     "score": p["score"]} for p in saved["predictions"]]
    result = score_spotting.score_predictions(
        "testr", "realtext", rows, records, common.DATASETS["realtext"]["gt_zip"])
    expected = json.loads((SAVED / "evaluation/summary.json").read_text())["arms"]["scalesr4"]
    emit(check="saved_testr", images=len(rows), scores=result["none"]["scores"],
         full=result["full"]["scores"], totals=result["none"]["totals"], full_totals=result["full"]["totals"], expected=expected)


def check_gt_against_itself(spotter):
    for dataset in common.DATASETS:
        rows = rows_from_gt(dataset)
        records = [{"image_id": row["id"], "category_id": 1, "polys": i["polygon"], "rec": i["text"], "score": 1.0}
                   for row in rows for i in row["instances"]]
        result = score_spotting.score_predictions(
            spotter, dataset, rows, records, common.DATASETS[dataset]["gt_zip"])
        # The official formatter truncates detections to integers and drops the polygons that
        # self-intersect afterwards; TESTR's also deletes non-ASCII characters.
        kept = [r for r in records if Polygon([(int(x), int(y)) for x, y in r["polys"]]).is_valid]
        readable = [r for r in kept if spotter == "abcnetv2" or r["rec"].isascii()]
        emit(check="gt_self", dataset=dataset, kept=len(kept), readable=len(readable), scores={m: r["scores"] for m, r in result.items()},
             totals={m: r["totals"] for m, r in result.items()})


def check_id_mismatch(spotter):
    rows = rows_from_gt("realtext")
    gt_zip = common.DATASETS["realtext"]["gt_zip"]
    stray = [{"image_id": "not_an_image", "category_id": 1, "polys": [[0, 0], [9, 0], [9, 9]], "rec": "A", "score": 1.0}]
    moved = [dict(row) for row in rows]
    first = moved[0]["instances"]
    moved[0]["instances"] = [dict(first[0], polygon=[[x + 5, y] for x, y in first[0]["polygon"]])] + first[1:]
    renamed, flipped = ([dict(rows[0], instances=[dict(first[0], **change)] + first[1:])] + rows[1:] for change in (
        {"text": "FOREIGN"}, {"polygon": first[0]["polygon"][::-1]}))
    for name, arguments in {
        "manifest_missing_id": (rows[1:], [], gt_zip),
        "stray_prediction": (rows, stray, gt_zip),
        "july_archive": (rows, [], JULY),
        "moved_polygon": (moved, [], gt_zip),
        "wrong_text": (renamed, [], gt_zip),
        "archive_vertex_order": (flipped, [], gt_zip),
    }.items():
        try:
            score_spotting.score_predictions(spotter, "realtext", *arguments)
            emit(check="raises", case=name, raised=False)
        except ValueError as error:
            emit(check="raises", case=name, raised=True, message=str(error)[:200])


def check_official_logs(spotter):
    """Saved detections of earlier official runs must give the scores in their logs."""
    repo = official.SETUP[spotter]["repo"]
    for dataset, gt_zip, pattern in PAIRS[spotter]:
        gt_zip = gt_zip or common.DATASETS[dataset]["gt_zip"]
        plain = repo / (pattern % ("non_lexicon" if spotter == "testr" else "default"))
        if not (plain / "log.txt").exists():
            emit(check="official_log", run=str(plain), found=False)
            continue
        records = json.loads((plain / "inference/text_results.json").read_text())
        result = official.score(spotter, dataset, records, gt_zip, repo_lexicon=True)
        logged = published(plain / "log.txt")
        if spotter == "testr":
            expected = {"none": logged["E2E_RESULTS"], "detection": logged["DETECTION_ONLY_RESULTS"]}
            expected["full"] = published(repo / (pattern % "lexicon") / "log.txt")["E2E_RESULTS"]
        else:
            expected = {"none": logged["None-E2E_RESULTS"], "full": logged["Generic-E2E_RESULTS"],
                        "detection": logged["DETECTION_ONLY_RESULTS"]}
        emit(check="official_log", run=str(plain), found=True, expected=expected, got={
            "none": rounded(result["none"], "e2e"), "full": rounded(result["full"], "e2e"),
            "detection": rounded(result["none"], "detection")})


def check_abcnet_lexicon():
    """The guard accepts the current files and refuses moved, missing or different ones."""
    for dataset in common.DATASETS:
        official.check_abcnet_lexicon(dataset)
    source = (official.SETUP["abcnetv2"]["repo"] / "adet/evaluation/text_evaluation_all.py").read_text()
    for name, old, new in (
        ("missing_lexicon", "/mnt/dataset1/", "/mnt/no_such_disk/"),
        ("july_lexicon", "real_benchmark_oct", "real_benchmark_jul"),
        ("no_path", "real_benchmark_lexicon.txt", "other.txt"),
    ):
        changed = Path("changed.py").resolve()
        changed.write_text(source.replace(old, new))
        try:
            official.check_abcnet_lexicon("realtext", changed)
            emit(check="raises", case=name, raised=False)
        except RuntimeError as error:
            emit(check="raises", case=name, raised=True, message=str(error)[:200])


def check_preprocessing(spotter):
    """The network input of DefaultPredictor equals that of the official test loader (no model)."""
    import numpy as np
    import torch
    from detectron2.data import DatasetMapper
    from detectron2.engine import DefaultPredictor
    import detectron2.data.transforms as T
    from PIL import Image

    import spot

    cfg = official.load_config(spotter, device="cpu")
    path = Path("noise.png").resolve()
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (512, 512, 3), dtype=np.uint8)).save(path)
    seen = []

    def model(inputs):
        seen.extend(inputs)
        return [None]

    predictor = DefaultPredictor.__new__(DefaultPredictor)
    predictor.cfg, predictor.input_format, predictor.model = cfg, cfg.INPUT.FORMAT, model
    predictor.aug = T.ResizeShortestEdge([cfg.INPUT.MIN_SIZE_TEST] * 2, cfg.INPUT.MAX_SIZE_TEST)
    predictor(spot.to_bgr(common.decode_image(path.read_bytes())))
    official_input = DatasetMapper(cfg, False)({"file_name": str(path), "height": 512, "width": 512})
    emit(check="preprocessing", shape=list(seen[0]["image"].shape),
         equal=bool(torch.equal(seen[0]["image"].float(), official_input["image"].float())),
         size=[seen[0]["height"], seen[0]["width"]])


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "testr":
        check_saved_testr()
    else:
        check_abcnet_lexicon()
    check_gt_against_itself(name)
    check_id_mismatch(name)
    check_official_logs(name)
    check_preprocessing(name)
