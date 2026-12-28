"""One process of the tests of test_ddp.py, on the CPU: python (or torchrun) ddp_case.py CASE.json

CASE: {"tree": the code to run (this worktree or a frozen tree), "model": the miniature checkpoint, "data": folder of the
drawn crops, "output": folder, "do": "train" | "gradient" | "main", "config": of train.train, "resume", "panel", "break_rank"}.
Everything comes from the tree of the case, so that the trainer of the first run can be run on the same case.
"""

import json
import os
import sys
import types
from pathlib import Path


def whole_program(case, train, helpers, miniature, paths, place, output):
    """train.main with the miniature model, the drawn crops and a drawn panel image in the places of the real ones."""
    import data as stream_data
    import loading
    import panel

    rank = os.environ["RANK"]
    row = helpers.small_panel().rows[0]
    row["lq"] = str(place / f"panel_{rank}.png")
    helpers.picture(9).resize((128, 128)).save(row["lq"])
    paths.OUTPUT, paths.TRAIN_DATA, paths.EXCLUDE_IDS = output.parent, place, place / "exclude.txt"
    paths.EXCLUDE_SHA256 = stream_data.ids_sha256(["sa_99_crop_0"])
    paths.phase1("shared").base_identity = lambda folder: "miniature"
    panel.panel_rows = lambda: [row]
    reader = helpers.in_float32(miniature.reader())
    reader.inventory.setdefault("memory_after_loading", {})
    loading.load_reader = lambda device: reader
    if "--stored-input" in case["arguments"]:
        import v2_data

        def stored_panel(image_input, targets, limit, folder):
            assert rank == "0" and not output.exists() and (image_input, targets, limit) == ("low_quality", "all_words", 1)
            small = helpers.small_panel()
            return types.SimpleNamespace(**vars(small), readable={"a": [folder.name == "mild"]})

        v2_data.DevelopmentPanel = stored_panel
        v2_data.StoredData = lambda image_input, targets, seed, folder: stream_data.ReaderData(
            place, paths.DEGRADATION, paths.EXCLUDE_IDS, paths.EXCLUDE_SHA256, seed)
    sys.argv = ["train.py", *case["arguments"]]
    sys.exit(train.main())


def main():
    case = json.loads(Path(sys.argv[1]).read_text())
    tree = Path(case["tree"])
    sys.path[:0] = [str(tree / part) for part in ("tests/phase2/reader", "scripts/phase2/reader", ".")]
    sys.modules.setdefault("wandb", None)
    import miniature
    import test_trainer as helpers
    import torch

    miniature.checkpoint = lambda: Path(case["model"])
    torch.set_num_threads(2)
    import data as stream_data
    import lora
    import paths
    import train

    assert Path(train.__file__).resolve().parents[3] == tree.resolve(), train.__file__
    place, output = Path(case["data"]), Path(case["output"])
    if case["do"] == "main":
        return whole_program(case, train, helpers, miniature, paths, place, output)
    digest = stream_data.ids_sha256(["sa_99_crop_0"])
    data = stream_data.ReaderData(place, paths.DEGRADATION, place / "exclude.txt", digest, train.SEED)
    reader = helpers.in_float32(miniature.reader())
    several = {}
    if "WORLD_SIZE" in os.environ:
        import ranks

        several["group"], _ = ranks.start("cpu")
    rank = several["group"].rank if several else 0
    if case["do"] == "gradient":
        import gradient_check

        gradient_check.prepare(reader.model, None, case["full"], 4, 4)
        group = several.get("group", train.ranks.ALONE)
        record, gradients = gradient_check.one_update(reader, data, case["number"], group, workers=0)
        torch.save((record, gradients), output / f"gradient_{group.world}_{rank}.pt")
        return
    if case.get("break_rank") == rank:
        original = train.forward.answer_loss
        train.forward.answer_loss = lambda *a, **k: (lambda loss, parts: (loss * float("nan"), parts))(*original(*a, **k))
    log = train.Log(output, rank) if several else train.Log(output)
    panel = helpers.small_panel() if case.get("panel") and rank == 0 else None
    train.train(reader, data, panel, case["config"], output, log, case.get("resume", False), **several)
    torch.save({name: value.detach().clone() for name, value in lora.adapter_state(reader.model).items()},
               output / f"final_of_rank_{rank}.pt")  # fmt: skip


if __name__ == "__main__":
    main()
