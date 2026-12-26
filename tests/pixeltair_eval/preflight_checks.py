"""CPU checks of preflight.py on files written by the real scripts/oracle_text.py, whose model
is replaced by a stub. Runs in the ScaleSR environment (no pytest there); test_preflight.py
starts it: preflight_checks.py WORKDIR."""
import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/eval"), str(ROOT)]
import evalcommon as common
import preflight
from PIL import Image
from scalesr.instances import text_config

WORK = Path(sys.argv[1])
# Written out on purpose: the constant in preflight.py is what is being tested.
RELEASED_BASE = "8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969"
ORACLE = preflight.load_oracle()


def emit(**values):
    print("RESULT " + json.dumps(values), flush=True)


class StubPipe:
    """Stands in for ScaleSR.from_pretrained(...): same interface to the runner, no model."""

    device = SimpleNamespace(type="cpu")

    def __init__(self, text):
        config = text_config(text)
        conditioner = None
        if config["mode"] != "none":
            conditioner = SimpleNamespace(config=config, describe=lambda used, grid: (used, [[1]] * len(used)))
        self.model = SimpleNamespace(conditioner=conditioner)

    def __call__(self, image, instances=None):
        return Image.new("RGB", (512, 512))


def rows_of(dataset, count, level=None):
    info = common.DATASETS[dataset]
    truth = common.read_gt_zip(info["gt_zip"])
    return [{"id": i, "lq": "%s/%s.jpg" % (info["lq"].format(level=level), i), "hq": "%s/%s.jpg" % (info["hq"], i),
             "evaluator_filename": i + ".png",
             "instances": [{"text": t, "polygon": [list(p) for p in reversed(points)]} for points, t in truth[i]]}
            for i in sorted(truth)[:count]]


def write_manifest(path, rows):
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def edit_run(folder, **changes):
    """The same change in run.json and in every record: a consistent run of something else."""
    for path in [folder / "run.json", *folder.glob("*/*.json")]:
        value = json.loads(path.read_text())
        run = value if path.name == "run.json" else value["run"]
        for key, change in changes.items():
            if change is None:
                run.pop(key)
            else:
                run[key] = change
        path.write_text(json.dumps(value))


def edit_record(folder, cell, image_id, edit):
    path = folder / cell / (image_id + ".json")
    record = json.loads(path.read_text())
    edit(record)
    path.write_text(json.dumps(record))


def main():
    rows = rows_of("realtext", 16)
    listing, weights = WORK / "m.jsonl", WORK / "lora.safetensors"
    write_manifest(listing, rows)
    weights.write_bytes(b"lora")
    (WORK / "base").mkdir()
    (WORK / "base/model").write_bytes(b"base")
    digest, base_digest = common.sha256(weights), ORACLE.base_sha256(WORK / "base")
    ORACLE.ScaleSR = SimpleNamespace(from_pretrained=lambda w, device, base_model, text: StubPipe(text))
    sys.argv = ["oracle_text.py", "--manifest", str(listing), "--output", str(WORK / "pred"), "--cells", *common.CELLS,
                "--base-model", str(WORK / "base"), "--weights", str(weights), "--device", "cpu", "--prompt-device", "cpu"]
    ORACLE.main()
    preflight.load_oracle = lambda: ORACLE

    def build(folder=WORK / "pred", manifest=listing, smoke=True, expected=digest, base=base_digest,
              cells=common.CELLS, level=None):
        return preflight.build("realtext", level, manifest, folder, cells, smoke=smoke, weights_sha256=expected,
                               base_model_sha256=base)

    result = build()
    changed = 0
    for row in rows:
        used = ORACLE.cell_instances("C5", row["instances"], 0, row["id"])[0]
        given = result["given"][row["id"]]
        assert len(given) == len(row["instances"]) and [t for t in given if t is not None] == [i["text"] for i in used]
        changed += sum(t not in (None, i["text"]) for t, i in zip(given, row["instances"]))
    emit(check="accepts", cells=len(result["cells"]), changed=changed, weights=result["weights"], smoke=result["smoke"],
         base_model=result["base_model"], warnings=common.provenance_warnings(result))
    edited = WORK / "released"
    shutil.copytree(WORK / "pred", edited)
    edit_run(edited, weights_sha256=preflight.released_weights(), base_model_sha256=RELEASED_BASE)
    result = build(edited, expected=None, base=None)
    emit(check="released", weights=result["weights"], base_model=result["base_model"],
         warnings=common.provenance_warnings(result), harness=result["harness_code"])
    edit_run(edited, code_sha256="0" * 64)
    emit(check="old code", warnings=common.provenance_warnings(build(edited, expected=None, base=None)))

    target = next(r["id"] for r in rows if len({i["text"] for i in r["instances"]}) > 1)
    cases = []

    def refuses(name, reason, edit=None, **options):
        """Every case works on its own copy of the predictions."""
        folder = WORK / ("case%d" % len(cases))
        cases.append(name)
        shutil.copytree(WORK / "pred", folder)
        if edit is not None:
            edit(folder)
        try:
            build(folder, **options)
            message = None
        except (ValueError, FileNotFoundError) as error:
            message = str(error)
        emit(check="refuses", case=name, reason=reason.replace("CASE", folder.name), message=message)

    def record(cell, edit):
        return lambda folder: edit_record(folder, cell, target, edit)

    def run(**changes):
        return lambda folder: edit_run(folder, **changes)

    # Records that do not fit their folder.
    refuses("wrong id", "record of image 'other'", record("C3", lambda r: r.update(id="other")))
    refuses("wrong cell", "record of cell 'C4'", record("C7", lambda r: r.update(cell="C4")))
    refuses("copied cell", "record of cell 'C4'", lambda f: shutil.copytree(f / "C4", f / "C7", dirs_exist_ok=True))
    refuses("one image of another run", "run is not that of run.json", record("C6", lambda r: r["run"].update(seed=1)))
    refuses("position off in C7", "text configuration", record("C7", lambda r: r["text"].update(position=False)))
    refuses("text used in C0", "text configuration", record("C0", lambda r: r["text"].update(mode="branch")))
    refuses("foreign string in C5", "instances are not those", record("C5", lambda r: r["instances"][0].update(text="FOREIGN")))
    true = json.loads((WORK / "pred/C4" / (target + ".json")).read_text())["instances"]
    refuses("stale assignment in C5", "instances are not those", record("C5", lambda r: r.update(instances=true)))
    refuses("dropped instance in C2", "instances are not those", record("C2", lambda r: r["instances"].pop()))
    refuses("changed count", "shuffled, changed, fixed", record("C5", lambda r: r.update(changed=r["changed"] + 1)))
    refuses("shuffled flag", "shuffled, changed, fixed", record("C5", lambda r: r.update(shuffled=False)))
    refuses("record without text", "record has no text", record("C1", lambda r: r.pop("text")))
    refuses("missing record", "no record for the image", lambda f: (f / "C2" / (target + ".json")).unlink())
    refuses("missing image", "different ids", lambda f: (f / "C2" / (target + ".png")).unlink())
    refuses("other image size", "expected a 512x512 PNG", lambda f: Image.new("RGB", (64, 64)).save(f / "C2" / (target + ".png")))
    # Runs that are consistent in themselves, but not the expected one.
    for key in ("manifest", "base_model", "weights", "manifest_sha256", "base_model_sha256", "weights_sha256",
                "code_sha256", "seed", "cells"):
        refuses("run without " + key, "run has the fields", run(**{key: None}))
    refuses("run with a list as path", "run.base_model is not a path", run(base_model=["x"]))
    refuses("run with a short hash", "run.base_model_sha256 is not a sha256", run(base_model_sha256="abc"))
    refuses("run with a boolean seed", "run.seed is not an integer", run(seed=True))
    refuses("run without an evaluated cell", "run.cells is", run(cells=["C0"]))
    refuses("run with repeated and odd cells", "not a list of different cells", run(cells=["C0", None, False, "C0"]))
    refuses("run with a repeated cell", "not a list of different cells", run(cells=[*common.CELLS, "C0"]))
    refuses("run with an unknown cell", "not a list of different cells", run(cells=[*common.CELLS, "C9"]))
    refuses("another base model", "base model is %s, expected %s" % (base_digest, RELEASED_BASE), base=None)
    refuses("base model is not the given one", "base model is", base="0" * 64)
    refuses("run of another manifest", "another manifest", run(manifest_sha256="0" * 64))
    refuses("weights are not the released ones", "weights are", expected=None)
    refuses("weights are not the given ones", "weights are", expected="0" * 64)
    refuses("no run.json", "run.json is missing", lambda f: (f / "run.json").unlink())
    refuses("unfinished cell", "C4/COMPLETE is missing", lambda f: (f / "C4/COMPLETE").unlink())
    refuses("unfinished run", "CASE/COMPLETE is missing", lambda f: (f / "COMPLETE").unlink())
    refuses("other image count", "says '5' images", lambda f: (f / "C4/COMPLETE").write_text("5\n"))
    refuses("reduced manifest without smoke", "the manifest 16", smoke=False)
    refuses("level for realtext", "level 2, expected one of", level=2)

    # Manifests that are wrong in one respect, with predictions that match their hash.
    def manifest_case(name, reason, edit):
        changed_rows = copy.deepcopy(rows)
        edit(changed_rows)
        path = WORK / "changed.jsonl"
        value = write_manifest(path, changed_rows)
        refuses(name, reason, run(manifest_sha256=value), manifest=path)

    manifest_case("wrong string", "ground-truth text", lambda rs: rs[0]["instances"][0].update(text="FOREIGN"))
    manifest_case("archive vertex order", "in reading order", lambda rs: rs[0]["instances"][0]["polygon"].reverse())
    manifest_case("missing instance", "in the ground truth", lambda rs: rs[0]["instances"].pop())
    manifest_case("unknown id", "different ids", lambda rs: rs[0].update(
        evaluator_filename="x.png", **{k: rs[0][k].replace(rs[0]["id"], "x") for k in ("lq", "hq", "id")}))
    manifest_case("LQ of another folder", "lq is", lambda rs: rs[3].update(lq="/other/" + rs[3]["id"] + ".jpg"))

    # SA-Text levels, on images without records.
    folder = WORK / "satext"
    by_level = {level: rows_of("satext", 4, level) for level in (1, 2)}
    (folder / "C0").mkdir(parents=True)
    for row in by_level[2]:
        Image.new("RGB", (512, 512)).save(folder / "C0" / (row["id"] + ".png"))
    for name, chosen, level in (("level 2", by_level[2], 2), ("level 1 as 2", by_level[1], 2), ("no level", by_level[2], None),
                                ("mixture", by_level[2][:2] + by_level[1][2:], 2)):
        write_manifest(WORK / "s.jsonl", chosen)
        try:
            result = preflight.build("satext", level, WORK / "s.jsonl", folder, ["C0"], smoke=True, external=True)
            emit(check="level", case=name, message=None, level=result["level"], run=result["run"])
        except ValueError as error:
            emit(check="level", case=name, message=str(error))
    for name in ("weights_sha256", "base_model_sha256"):
        try:
            preflight.build("satext", 2, WORK / "s.jsonl", folder, ["C0"], smoke=True, external=True, **{name: "0" * 64})
            emit(check="external digest", message=None)
        except ValueError as error:
            emit(check="external digest", message=str(error))


if __name__ == "__main__":
    main()
