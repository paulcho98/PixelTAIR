"""PARSeq fixed-crop readings of the hard-string restoration, on the CPU, by the harness's own functions.

    cd ScaleSR-p2; export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= TMPDIR=...
    nice -n 19 SCALESR_PYTHON scripts/phase2/trace/read_fixed_crops.py --output FOLDER

The crops stage of scripts/eval/crops.py wants a GPU and refuses images restored from predicted words, so only its main()
is replaced here: the choice of words, the crops, the batches, the reading and the "correct" rule are its functions
select_instances, read_cell and cell_items, imported from Phase 1. Images are verified against the hashes of
experiment.json as there.

1. Validation: the `bind_ocr_loss` restorations with ground-truth words, whose GPU readings are saved, are read again
   and compared word by word. More than LIMIT different readings stop the script before anything new is read.
2. The hard-string restoration is read.
Writes FOLDER/parseq_fixed_crops_validation.json and FOLDER/parseq_fixed_crops_output.json.
"""
import sys

sys.dont_write_bytecode = True  # before anything of Phase 1 is imported

import argparse
import time
from pathlib import Path

from trace_937_883 import HARD, PHASE1, RUNS, phase1_modules, sha256

VALIDATION = RUNS / "trained_scores/bind_ocr_loss/step-5000/eval/realtext"
CHECKPOINT = PHASE1 / "weights/parseq-bb5792a6.pt"
CELL = "C4"  # bind, in both evaluations
LIMIT = 18  # 1 % of 1,857 words: more is not the arithmetic of another device


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(PHASE1 / "scripts/eval"))
    import crops
    import evalcommon as common
    import torch

    torch.set_num_threads(4)
    load_recognizer, rectified_crops = crops.load_ocr()
    code = Path(sys.modules["scalesr.losses.ocr"].__file__)
    saved = common.read_json(VALIDATION / "crops" / (CELL + ".json"))
    information = {Path(name.split(" ")[0]).name: value for name, value in saved["information"].items()}
    package = PHASE1 / "scalesr"
    current = common.information((), [CHECKPOINT, package / "losses/ocr.py", package / "instances.py"], [package / "third_party/parseq"])
    current = {Path(name.split(" ")[0]).name: value for name, value in current.items() if name.startswith("/")}
    different = [name for name, value in current.items() if information[name] != value]
    if code != package / "losses/ocr.py" or different:
        raise SystemExit("STOPPED: code or checkpoint is not that of the saved GPU readings: %s %s" % (code, different))
    recognizer = load_recognizer(CHECKPOINT, "cpu")

    def read(evaluation):
        """{"counts", "per_image"} as crops.py writes them."""
        experiment = common.Experiment(evaluation / "experiment.json", (evaluation / "RUN_ID").read_text().strip())
        selected, counts = crops.select_instances(experiment.rows)
        readings = crops.read_cell(experiment.rows, lambda i: experiment.image(CELL, i), selected, recognizer, rectified_crops, "cpu")
        return {"counts": counts, "per_image": crops.cell_items(experiment.rows, selected, readings),
                "evaluation": str(evaluation), "experiment_sha256": sha256(evaluation / "experiment.json"),
                "images_sha256": common.digest(experiment.hashes(CELL))}

    start = time.time()
    mine = read(VALIDATION)
    common.require_same_ids(saved["per_image"], mine["per_image"], "saved readings", "CPU readings")
    differing = []
    for name, items in saved["per_image"].items():
        found = mine["per_image"][name]
        if [(a["index"], a["text"]) for a in items] != [(b["index"], b["text"]) for b in found]:
            raise SystemExit("STOPPED: other words were read in " + name)
        differing += [{"id": name, "index": a["index"], "text": a["text"], "saved_gpu": a["reading"], "cpu": b["reading"],
                       "saved_gpu_correct": a["correct"], "cpu_correct": b["correct"]}
                      for a, b in zip(items, found) if (a["reading"], a["correct"]) != (b["reading"], b["correct"])]

    def correct(value):
        return sum(item["correct"] for items in value["per_image"].values() for item in items)

    validation = {
        "saved": str(VALIDATION / "crops" / (CELL + ".json")), "saved_sha256": sha256(VALIDATION / "crops" / (CELL + ".json")),
        "words": mine["counts"]["scored"], "different_readings": len(differing),
        "different_correct_flags": sum(d["saved_gpu_correct"] != d["cpu_correct"] for d in differing),
        "correct_saved_gpu": correct(saved), "correct_cpu": correct(mine), "limit_of_different_readings": LIMIT, "differences": differing,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    common.write_json(args.output / "parseq_fixed_crops_validation.json", validation, indent=2)
    print({key: value for key, value in validation.items() if key != "saved"}, "%.0f s" % (time.time() - start), flush=True)
    if saved["counts"] != mine["counts"] or len(differing) > LIMIT:
        raise SystemExit("STOPPED: the CPU readings are not those of the harness; the hard-string restoration was not read")

    result = read(HARD / "eval")
    result.update(checkpoint={"path": str(CHECKPOINT), "sha256": sha256(CHECKPOINT)}, device="cpu", torch=torch.__version__,
                  script_sha256=sha256(__file__), phase1_files_imported=phase1_modules(),
                  validation_sha256=sha256(args.output / "parseq_fixed_crops_validation.json"))
    common.write_json(args.output / "parseq_fixed_crops_output.json", result, indent=2)
    print("hard-string restoration: %d of %d correct" % (correct(result), result["counts"]["scored"]), "%.0f s" % (time.time() - start))


if __name__ == "__main__":
    main()
