import contextlib
import hashlib
import importlib.util
import io
import itertools
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import timm
import torch
from omegaconf import OmegaConf
from PIL import Image
from tiny import DENSE, ITEMS, ROOT, polygon
from torch.utils.data import DataLoader

from scalesr.config import DEFAULTS, load_config
from scalesr.data.satext import SATextDataset, collate_instances, ids_sha256, read_ids, source_image
from scalesr.experiment import flatten
from scalesr.instances import TEXT_DEFAULTS, drop_instances, polygon_cells, text_config
from scalesr.third_party.dinov3.convnext import ConvNeXt


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_dataset(directory, count=4, words=()):
    directory = Path(directory)
    (directory / "images").mkdir()
    records = {}
    for number in range(count):
        pixels = np.random.default_rng(number).integers(0, 256, (16, 16, 3), dtype=np.uint8)
        image = Image.fromarray(pixels).resize((512, 512), Image.Resampling.BICUBIC)
        image.save(directory / "images" / f"im_{number}.jpg")
        items = [{**item, "bbox": [0, 0, 1, 1]} for item in ITEMS[: number % 4]]
        if words:
            boxes = [polygon(20, 20 + 60 * n, 150, 60 + 60 * n) for n in range(len(words))]
            items = [{"text": word, "polygon": box} for word, box in zip(words, boxes)]
        records[f"im_{number}"] = {"0": {"text_instances": items}}
    (directory / "restoration_dataset.json").write_text(json.dumps(records))
    (directory / "exclude.txt").write_text("im_0\n")
    return directory


def test_dataset():
    with tempfile.TemporaryDirectory() as directory:
        write_dataset(directory)
        dataset = SATextDataset(
            directory, ROOT / "configs/degradation.yaml", Path(directory) / "exclude.txt"
        )
        assert dataset.ids == ["im_1", "im_2", "im_3"] and dataset.excluded == 1
        loader = DataLoader(dataset, batch_size=3, num_workers=2, collate_fn=collate_instances)
        batch = next(iter(loader))
        assert batch["hq"].shape == batch["lq"].shape == (3, 1, 3, 512, 512)
        assert [len(items) for items in batch["instances"]] == [1, 2, 3]
        assert batch["instances"][2][2]["text"] == ITEMS[2]["text"]
        np.testing.assert_allclose(batch["instances"][0][0]["polygon"], ITEMS[0]["polygon"], 1e-6)
        assert -1 <= batch["lq"].min() and batch["lq"].max() <= 1
        assert not torch.equal(batch["lq"], batch["hq"])
        # Image and annotation of one sample belong to the same id, also after shuffling.
        records = json.loads((Path(directory) / "restoration_dataset.json").read_text())
        for number in (2, 0, 1):
            sample = dataset[number]
            with Image.open(Path(directory) / f"images/{sample['id']}.jpg") as stored:
                pixels = torch.from_numpy(np.array(stored)).permute(2, 0, 1).float() / 127.5 - 1
            assert torch.equal(sample["hq"][0], pixels)
            assert (sample["hq"] - sample["lq"]).abs().mean() < 0.5
            wanted = records[sample["id"]]["0"]["text_instances"]
            assert [i["text"] for i in sample["instances"]] == [i["text"] for i in wanted]
            for got, item in zip(sample["instances"], wanted):
                np.testing.assert_allclose(got["polygon"], item["polygon"], 1e-6)
        mixed = collate_instances([dataset[2], dataset[0]])
        assert mixed["id"] == ["im_3", "im_1"] and torch.equal(mixed["hq"][0], dataset[2]["hq"])
        assert [len(items) for items in mixed["instances"]] == [3, 1]
        (Path(directory) / "exclude.txt").write_text("im_0.jpg\n")
        try:
            SATextDataset(directory, ROOT / "configs/degradation.yaml", Path(directory) / "exclude.txt")
        except ValueError:
            pass
        else:
            raise AssertionError("A list that matches no image was accepted")


EVALUATOR = Path("/work/TAIR_eval/gt_data/samtext/dataset_coco_png.json")
SATEXT = Path("/mnt/sdb/text_restoration/tair_published/sa_text")
TEST_IDS = ROOT / "configs/pixeltair/satext_test_ids.txt"
# Phase 2 also leaves out the development split.
PHASE2_IDS = ROOT / "configs/pixeltair/phase2_exclude_ids.txt"
PHASE2_DIGEST = "aa93c3020056944c77a8dfecb4a2e0d7d2ee72341b5ba18293462726817eedde"


def digest_of_configs():
    """The hash that all six training configurations carry."""
    names = ("a0l0", "a1l0", "a0l1", "a1l1", "asl0", "asl1")
    files = [OmegaConf.load(ROOT / f"configs/pixeltair/{name}.yaml") for name in names]
    digests = {file.data.exclude_ids_sha256 for file in files}
    assert len(digests) == 1
    return digests.pop()


def check_split(dataset, digest=None):
    """G2A-02: the training set shares no source image with the test set, nor with the list of digest."""
    sources, counts = {source_image(name) for name in read_ids(TEST_IDS)}, (118343, 1152)
    if digest == PHASE2_DIGEST:
        sources |= {source_image(name) for name in read_ids(PHASE2_IDS)}
        counts = (117784, 1711)
    assert not sources & {source_image(name) for name in dataset.ids}
    assert (len(dataset), dataset.excluded) == counts


def test_exclusion_list_is_the_test_set():
    """G2A-10: the ids of the evaluator, by fingerprint and, where it is available, by content."""
    ids = read_ids(TEST_IDS)
    assert len(ids) == len(set(ids)) == 1000
    digest = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
    assert digest == "92298eb980f0626740a4218412771120a4a8b3a04daa854bf0c29f78c985aced"
    assert digest == digest_of_configs() == ids_sha256(ids[::-1])
    if EVALUATOR.is_file():
        assert set(ids) == {image["id"] for image in json.loads(EVALUATOR.read_text())["images"]}
    else:
        print("skipped: comparison with the evaluator, only the fingerprint was checked")


def test_training_split():
    if not (SATEXT / "restoration_dataset.json").is_file():
        print(f"skipped: no {SATEXT}")
        return
    from gpu_ocr import canonical_dataset

    check_split(canonical_dataset(SATEXT, TEST_IDS))


def test_phase2_split():
    """The list of the partial_* files: by content, and what it leaves for training and validation."""
    content = PHASE2_IDS.read_bytes()
    fingerprint = "b615e5d4d21c2f7255df5de2eccef1caff1a2c4bb1b43f840debcb637e906981"
    assert hashlib.sha256(content).hexdigest() == fingerprint
    ids = read_ids(PHASE2_IDS)
    assert len(ids) == len(set(ids)) == 1559 and set(read_ids(TEST_IDS)) < set(ids)
    assert ids_sha256(ids) == PHASE2_DIGEST
    if not (SATEXT / "restoration_dataset.json").is_file():
        print(f"skipped: no {SATEXT}")
        return
    dataset = SATextDataset(SATEXT, ROOT / "configs/degradation.yaml", PHASE2_IDS, PHASE2_DIGEST)
    check_split(dataset, PHASE2_DIGEST)
    # The same 152 validation images as in stage 1, so that validation.inputs still fits.
    held = "8ec98b64383e7e727014ba2247ecb8d94c01928f4c9a241f961662edd598fea5"
    assert len(dataset.held_out) == 152 and ids_sha256(dataset.held_out) == held


def test_wrong_exclusion_lists_are_refused():
    """G2A-R5-02: by the dataset itself, under the digest of the experiment configurations."""
    from gpu_ocr import canonical_dataset

    ids = read_ids(TEST_IDS)
    records = {name: {"0": {"text_instances": []}} for name in [*ids, "sa_100000_crop_2", "x_crop_0"]}
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        (directory / "restoration_dataset.json").write_text(json.dumps(records))

        def dataset(names, digest=digest_of_configs()):
            (directory / "ids.txt").write_text("\n".join(names))
            path = directory / "ids.txt"
            return SATextDataset(directory, ROOT / "configs/degradation.yaml", path, digest)

        assert dataset(ids).ids == dataset(ids[::-1]).ids == ["sa_100000_crop_2", "x_crop_0"]
        substituted = ["sa_100000_crop_2" if name == "sa_827622_crop_0" else name for name in ids]
        assert len(set(substituted)) == 1000
        for wrong in (substituted, [], ids[1:], [*ids, "x_crop_0"]):
            refuses(lambda: dataset(wrong), "is not the list of data.exclude_ids_sha256")
            # G2A-R6-07: neither does the eligibility probe of acceptance 12 take it.
            refuses(lambda: canonical_dataset(directory, directory / "ids.txt"), "is not the list")
        refuses(
            lambda: SATextDataset(
                directory, ROOT / "configs/degradation.yaml", None, digest_of_configs()
            ),
            "is not the list",
        )
        assert len(dataset(substituted, None)) == 2  # without a digest any list is taken ...
        refuses(lambda: dataset([*ids, "unknown_crop_0"], None), "are not in")  # ... if it exists


def refuses(call, message):
    try:
        call()
    except ValueError as error:
        assert message in str(error), error
        return
    raise AssertionError(f"Accepted: {message}")


def test_siblings_are_excluded():
    assert source_image("sa_1_crop_12") == "sa_1" and source_image("im_1") == "im_1"
    with tempfile.TemporaryDirectory() as directory:
        names = ("sa_1_crop_0", "sa_1_crop_2", "sa_10_crop_0", "sa_2_crop_1")
        records = {name: {"0": {"text_instances": []}} for name in names}
        (Path(directory) / "restoration_dataset.json").write_text(json.dumps(records))
        (Path(directory) / "exclude.txt").write_text("sa_1_crop_0\n")
        dataset = SATextDataset(
            directory, ROOT / "configs/degradation.yaml", Path(directory) / "exclude.txt"
        )
        assert dataset.ids == ["sa_10_crop_0", "sa_2_crop_1"] and dataset.excluded == 2


def test_dropout():
    batch = [ITEMS] * 2000
    kept = drop_instances(batch, text_config({"prompt_dropout": 0.2}), random.Random(0))
    assert 0.17 < sum(not items for items in kept) / 2000 < 0.23
    assert all(len(items) in (0, 3) for items in kept)
    kept = drop_instances(batch, text_config({"instance_dropout": 0.5}), random.Random(0))
    assert 1.4 < sum(map(len, kept)) / 2000 < 1.6
    assert drop_instances(batch, text_config(), random.Random(0)) == batch


# Every pair of cells that differs in one thing, with the settings that make it up.
OCR_WEIGHTS = {"loss.ocr.ce", "loss.ocr.feat"}
WORDS_ADDED = {"text.mode", "text.visibility", "text.prompt_dropout"}
OTHER_FORM = {"text.mode", "text.visibility", "text.slot"}
PAIRS_OF_CELLS = (
    ("a0l0", "a0l1", OCR_WEIGHTS),
    ("a1l0", "a1l1", OCR_WEIGHTS),
    ("asl0", "asl1", OCR_WEIGHTS),
    ("a0l0", "a1l0", WORDS_ADDED),
    ("a0l1", "a1l1", WORDS_ADDED),
    ("a1l0", "asl0", OTHER_FORM),
    ("a1l1", "asl1", OTHER_FORM),
)


def check_pairs(settings):
    """settings: per cell its flattened configuration. Only the output folder may differ besides."""
    for first, second, wanted in PAIRS_OF_CELLS:
        one, two, absent = settings[first], settings[second], "(absent)"
        names = one.keys() | two.keys()
        found = {n for n in names if repr(one.get(n, absent)) != repr(two.get(n, absent))}
        if found - {"paths.output_dir"} != wanted:
            raise ValueError(f"{first} and {second} differ in {sorted(found)}")


def committed_settings(path):
    """A configuration file with the defaults of load_config, and with the paths that it names itself."""
    config = OmegaConf.merge(DEFAULTS, OmegaConf.load(path))
    return flatten(OmegaConf.to_container(config, resolve=True))


def test_cells_name_the_same_files():
    """G2T-ASL1-R1-02: a cell with another recognizer, other initial weights or other data."""
    names = ("a0l0", "a1l0", "a0l1", "a1l1", "asl0", "asl1")
    files = {name: ROOT / f"configs/pixeltair/{name}.yaml" for name in names}

    def check(files):
        check_pairs({name: committed_settings(path) for name, path in files.items()})

    check(files)
    with tempfile.TemporaryDirectory() as directory:
        for name, (option, line) in itertools.product(
            ("asl1", "a1l1"),
            (
                ("loss.ocr.checkpoint", "    checkpoint: weights/parseq-bb5792a6.pt\n"),
                ("train.init_weights", "  init_weights: weights/ScaleSR-LoRA/scalesr_v1.safetensors\n"),
                ("data.degradation", "  degradation: configs/degradation.yaml\n"),
            ),
        ):
            text, copy = files[name].read_text(), Path(directory) / f"{name}.yaml"
            assert text.count(line) == 1
            copy.write_text(text.replace(line, line.replace(": ", ": other_")))
            refuses(lambda: check({**files, name: copy}), f"'{option}'")


def test_training_configs():
    """The cells differ only in the text section, the OCR weights and the output folder."""
    with tempfile.TemporaryDirectory() as directory:
        write_dataset(directory, 1)
        empty = Path(directory) / "empty"
        empty.touch()
        overrides = [
            f"paths.train_data={directory}",
            f"paths.base_model={directory}",
            f"paths.dinov3_weights={empty}",
            f"paths.convnextv2_weights={empty}",
            f"train.init_weights={empty}",
            f"loss.ocr.checkpoint={empty}",
            f"data.exclude_ids={ROOT}/configs/pixeltair/satext_test_ids.txt",
            f"data.degradation={ROOT}/configs/degradation.yaml",
        ]
        cells, settings = {}, {}
        texts = {"a0": ("none", "all", "think"), "a1": ("branch", "bind", "think")}
        texts["as"] = ("global_seq", "all", "user")
        for name in ("a0l0", "a1l0", "a0l1", "a1l1", "asl0", "asl1"):
            config = load_config(ROOT / f"configs/pixeltair/{name}.yaml", overrides)
            settings[name] = flatten(OmegaConf.to_container(config))
            assert config.paths.output_dir == f"results/pixeltair/{name}"
            text = config.text
            assert (text.mode, text.visibility, text.slot) == texts[name[:2]] and not text.position
            assert text.prompt_dropout == (0.0 if name.startswith("a0") else 0.2)
            if name.startswith("as"):  # what C1 of the oracle conditions on, with the dropout of training
                expected = {**text_config(script("oracle_text").CELLS["C1"]), "prompt_dropout": 0.2}
                assert OmegaConf.to_container(text) == expected
            assert (config.loss.ocr.ce > 0 and config.loss.ocr.feat > 0) == ("l1" in name)
            config.text = config.loss.ocr = config.paths.output_dir = None
            cells[name] = config
        assert all(config == cells["a0l0"] for config in cells.values())
        check_pairs(settings)
        for wrong in (["data.kind=hfaid"], ["loss.ocr.crop=[32,64]"], ["loss.ocr.crop=[32.0,128.0]"], ["text.mode=typo"], ["loss.ocr.ce=-1"],
            ['loss.ocr.require_gt_readable="false"'], ["loss.ocr.max_instances=0"],
            ["loss.ocr.ce=true"], ["loss.ocr.feat=null"], ["loss.ocr.checkpoint=null"],
            ["loss.ocr.checkpoint=missing.pt"], ["text.prompt_dropout=true"],
            ["text.instance_dropout=false"], ["text.max_instances=true"], ["text.dilate=false"]):
            try:
                load_config(ROOT / "configs/pixeltair/a1l1.yaml", overrides + wrong)
            except ValueError:
                continue
            raise AssertionError(f"Accepted {wrong}")
        # G2A-R5-01: a dotted key would leave the nested option unchanged.
        text = (ROOT / "configs/pixeltair/a1l1.yaml").read_text()
        for line in ("train.seed: 124", "text.position: true", "text: {a.b: 1}", "extra: [{c.d: 1}]"):
            (Path(directory) / "dotted.yaml").write_text(text.replace("text:\n", "text_:\n") + line)
            refuses(lambda: load_config(Path(directory) / "dotted.yaml", overrides), "a dot")
        refuses(
            lambda: load_config(
                ROOT / "configs/pixeltair/a1l1.yaml", [*overrides, "text.prompt_device={a.b: 1}"]
            ),
            "a dot",
        )
        # The configuration of the paper, and one written before these options existed.
        paper = load_config(ROOT / "configs/scalesr_train.yaml", overrides[:4] + overrides[-1:])
        assert paper.data.kind == "hfaid" and paper.text.mode == "none" and paper.loss.ocr.ce == 0


PARTIAL = {"partial_all_ocr": "all", "partial_random_gate": "random_matched", "partial_cond_gate": "hinted"}


def check_partial(files):
    """The three runs of phase 2 are a1l1 with these settings, and differ in the gate only."""
    former = committed_settings(ROOT / "configs/pixeltair/a1l1.yaml")
    assert former["loss.ocr.gate"] == "all" and former["text.prompt_dropout"] == 0.2
    for name, gate in PARTIAL.items():
        found = committed_settings(files[name])
        wanted = {
            **former,
            "paths.output_dir": f"results/pixeltair/{name}",
            "text.instance_dropout": 0.4,
            "data.exclude_ids": "configs/pixeltair/phase2_exclude_ids.txt",
            "data.exclude_ids_sha256": PHASE2_DIGEST,
            "loss.ocr.gate": gate,
        }
        names = wanted.keys() | found.keys()
        wrong = sorted(n for n in names if repr(wanted.get(n, "(absent)")) != repr(found.get(n, "(absent)")))
        if wrong:
            raise ValueError(f"{name} has other settings: {wrong}")


def test_partial_configs():
    """Phase 2: against a1l1, and as files that load; the gate is written out in each."""
    files = {name: ROOT / f"configs/pixeltair/{name}.yaml" for name in PARTIAL}
    check_partial(files)
    for name, gate in PARTIAL.items():
        assert files[name].read_text().count(f"\n    gate: {gate}\n") == 1
    with tempfile.TemporaryDirectory() as directory:
        for line, option in (
            ("  instance_dropout: 0.4\n", "text.instance_dropout"),
            ("  prompt_dropout: 0.2\n", "text.prompt_dropout"),
            ("    max_instances: 16\n", "loss.ocr.max_instances"),
            ("  seed: 123\n", "train.seed"),
        ):
            text, copy = files["partial_cond_gate"].read_text(), Path(directory) / "copy.yaml"
            assert text.count(line) == 1
            copy.write_text(text.replace(line, line.replace("\n", "1\n")))
            refuses(lambda: check_partial({**files, "partial_cond_gate": copy}), f"'{option}'")
        write_dataset(directory, 1)
        empty = Path(directory) / "empty"
        empty.touch()
        overrides = [f"paths.{name}={directory}" for name in ("train_data", "base_model")]
        overrides += [f"paths.{name}={empty}" for name in ("dinov3_weights", "convnextv2_weights")]
        overrides += [f"train.init_weights={empty}", f"loss.ocr.checkpoint={empty}"]
        overrides += [f"data.exclude_ids={PHASE2_IDS}", f"data.degradation={ROOT}/configs/degradation.yaml"]
        for name, gate in PARTIAL.items():
            assert load_config(files[name], overrides).loss.ocr.gate == gate
        for wrong in ("random", "null", "true", "[hinted]"):
            refuses(lambda: load_config(files[name], [*overrides, f"loss.ocr.gate={wrong}"]), "loss.ocr.gate")
        # Without text in the model there is nothing to match.
        for gate in ("hinted", "random_matched"):
            for text in ([files[name], "text.mode=none", "text.visibility=all"], [ROOT / "configs/pixeltair/a0l1.yaml"]):
                refuses(
                    lambda: load_config(text[0], [*overrides, *text[1:], f"loss.ocr.gate={gate}"]),
                    "needs text instances in the model",
                )
        assert load_config(ROOT / "configs/pixeltair/a0l1.yaml", overrides).loss.ocr.gate == "all"


def test_manifests():
    module = script("build_manifests")
    records = {"a": {"0": {"text_instances": [
        {"text": "Café", "polygon": polygon(0, 0, 9, 9)},
        {"text": "TWO", "polygon": polygon(20, 0, 29, 9)},
    ]}}, "b": {"0": {"text_instances": []}}}
    flat = [np.ravel(polygon(*box)).tolist() for box in ((20, 0, 29, 9), (0, 0, 9, 9))]
    coco = {
        "images": [{"id": "b"}, {"id": "a"}],
        "annotations": [{"image_id": "a", "polys": points} for points in flat],
    }
    rows = module.satext_instances(coco, records)
    assert list(rows) == ["b", "a"] and rows["b"] == []
    assert [item["text"] for item in rows["a"]] == ["TWO", "Café"]
    coco["annotations"][0]["polys"][0] += 1
    try:
        module.satext_instances(coco, records)
    except ValueError:
        pass
    else:
        raise AssertionError("An unmatched polygon was accepted")


def test_realtext_manifest():
    """G2A-R6-01: flat x, y, x, y, ... lists become ordered points; the boxes stay where they are."""
    module = script("build_manifests")
    top = [[200 + 25 * n, 40 + n] for n in range(8)]
    bottom = [[380 - 25 * n, 62 - n] for n in range(8)]
    flat = [200, 40, 225, 41, 250, 42, 275, 43, 300, 44, 325, 45, 350, 46, 375, 47]
    flat += [380, 62, 355, 61, 330, 60, 305, 59, 280, 58, 255, 57, 230, 56, 205, 55]
    small = np.ravel(polygon(10, 300, 50, 330)).tolist()
    item = {
        "image_id": "Canon_1",
        "hq": "/hq/Canon_1.jpg",
        "lq": "/lq/Canon_1.jpg",
        "evaluator_filename": "Canon_1.png",
        "annotation_width": 512,
        "annotation_height": 512,
        "instances": [{"text": "SMOKING", "polygon": flat}, {"text": "no", "polygon": small}],
    }
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "source.jsonl"

        def rows(*changes):
            path.write_text("".join(json.dumps({**item, **change}) + "\n" for change in changes))
            return module.realtext_rows(path)

        second = {"image_id": "b", "evaluator_filename": "b.png", "instances": []}
        first, empty = rows({}, second)
        assert (first["id"], first["lq"], first["hq"]) == ("Canon_1", item["lq"], item["hq"])
        assert first["evaluator_filename"] == "Canon_1.png"
        assert [i["text"] for i in first["instances"]] == ["SMOKING", "no"]
        assert first["instances"][0]["polygon"] == top + bottom
        assert first["instances"][1]["polygon"] == polygon(10, 300, 50, 330)
        assert (empty["id"], empty["instances"]) == ("b", [])
        cells = [np.argwhere(polygon_cells(i["polygon"], (16, 16))).tolist() for i in first["instances"]]
        assert cells[0] == [[1, column] for column in range(6, 12)]
        assert cells[1] == [[9, 0], [9, 1], [10, 0], [10, 1]]
        refuses(lambda: rows({"annotation_width": 640}), "512x512")
        refuses(lambda: rows({"evaluator_filename": "other.png"}), "evaluator filename")


# Section 5 of the specification: mode, slot, visibility, position.
SPECIFIED = {
    "C0": ("none", None, None, None),
    "C1": ("global_seq", "user", "all", False),
    "C2": ("branch", "think", "all", False),
    "C3": ("branch", "think", "focus", False),
    "C4": ("branch", "think", "bind", False),
    "C5": ("branch", "think", "bind", False),
    "C6": ("branch", "think", "all", True),
    "C7": ("branch", "think", "bind", True),
    "C4u": ("branch", "user", "bind", False),
}


def test_oracle_cells_are_those_of_the_specification():
    """G2A-R5-05: every effective setting of every cell, and defaults for everything else."""
    cells = script("oracle_text").CELLS
    assert list(cells) == list(SPECIFIED)
    for name, (mode, slot, visibility, position) in SPECIFIED.items():
        config = text_config(cells[name])
        assert config["mode"] == mode, name
        if mode != "none":
            given = (config["slot"], config["visibility"], config["position"])
            assert given == (slot, visibility, position), f"{name}: {given}"
        for option in set(config) - {"mode", "slot", "visibility", "position"}:
            assert config[option] == TEXT_DEFAULTS[option], f"{name}: {option}"


def test_oracle_cells_and_shuffle():
    module = script("oracle_text")
    assert list(module.CELLS) == ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C4u"]
    for cell in module.CELLS.values():
        text_config(cell)
    assert module.cell_instances("C0", ITEMS, 0, "a") == ([], False, 0, 0)
    for cell in list(module.CELLS)[1:]:
        if cell != "C5":
            assert module.cell_instances(cell, ITEMS, 0, "a") == (ITEMS, False, 0, 0)
    before = json.dumps(ITEMS)
    first = module.cell_instances("C5", ITEMS, 0, "a")
    assert first == module.cell_instances("C5", ITEMS, 0, "a") and first[1:] == (True, 3, 0)
    assert all(a["polygon"] == b["polygon"] for a, b in zip(first[0], ITEMS))
    assert sorted(item["text"] for item in first[0]) == sorted(item["text"] for item in ITEMS)
    assert json.dumps(ITEMS) == before
    orders = {module.cell_instances("C5", DENSE, 0, str(n))[0][0]["text"] for n in range(40)}
    assert len(orders) > 5
    same = [{**item, "text": "one"} for item in ITEMS]
    assert module.cell_instances("C5", same, 0, "a") == (same, False, 0, 0)


def test_shuffle_depends_on_seed_and_image():
    """The permutation is random in every respect, and fixed by the seed and the image id."""
    module = script("oracle_text")

    def orders(texts, names, seed=0):
        items = [{"text": text, "polygon": ITEMS[0]["polygon"]} for text in texts]
        used = [module.cell_instances("C5", items, seed, name)[0] for name in names]
        return [tuple(item["text"] for item in result) for result in used]

    names = [str(number) for number in range(300)]
    assert orders("ABCDE", names) == orders("ABCDE", names)
    assert orders("ABCDE", names) != orders("ABCDE", names, seed=1)
    assert len(set(orders("ABCDE", names))) == 24  # all cyclic orders of five strings
    # B has to land on one of the two A, C on the other, and both have to occur.
    assert set(orders("AABC", names)) == {("B", "C", "A", "A"), ("C", "B", "A", "A")}
    # Any of several equal strings can be the one that receives the single C.
    firsts = {order[:2] for order in orders("AABBC", names)}
    assert {("B", "C"), ("C", "B")} <= firsts


def test_shuffle_follows_selection():
    """G2A-08: what the model does not see takes no part in the shuffle."""
    module = script("oracle_text")
    off = {"text": "OFF", "polygon": polygon(600, 0, 700, 20)}
    for extra in (off, {**ITEMS[1], "text": "é"}):
        assert module.cell_instances("C5", [ITEMS[0], extra], 0, "a") == (ITEMS[:1], False, 0, 0)
    many = [{"text": f"w{n}", "polygon": ITEMS[0]["polygon"]} for n in range(40)]
    used, shuffled, changed, fixed = module.cell_instances("C5", many, 0, "a")
    assert shuffled and (changed, fixed) == (32, 0)
    assert {item["text"] for item in used} == {f"w{n}" for n in range(32)}


def test_shuffle_is_as_complete_as_possible():
    """G2A-08: against exhaustive search, and the case where random attempts failed."""
    module = script("oracle_text")
    for texts in ("AB", "AAB", "AABB", "AAAB", "ABC", "AABC", "AABBC", "AAAABC", "ABCDEF", "AABBCC"):
        fewest = min(
            sum(a == b for a, b in zip(order, texts)) for order in itertools.permutations(texts)
        )
        for seed in range(20):
            order = module.permute_texts(list(texts), random.Random(seed))
            assert sorted(order) == sorted(texts)
            assert sum(a == b for a, b in zip(order, texts)) == fewest
    pairs = [{"text": text, "polygon": ITEMS[0]["polygon"]} for text in "A" * 7 + "B" * 7]
    assert module.cell_instances("C5", pairs, 0, "a")[1:] == (True, 14, 0)


def test_supervised_share():
    """G2A-R2-06: the share that the loss uses is capped, the readable share is not."""
    import gpu_ocr
    from gpu_ocr import supervision

    # G2A-R7-03: limits are positive, and the probe reports the images it really drew.
    for option in ("--max-instances", "--images"):
        for value in ("0", "-1", "1.5"):
            arguments, sys.argv = sys.argv, ["gpu_ocr", option, value]
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    gpu_ocr.main()
            except SystemExit as stop:
                assert stop.code == 2
            else:
                raise AssertionError(f"Accepted {option} {value}")
            finally:
                sys.argv = arguments
    assert len(gpu_ocr.draw(100, 7)) == 7 and sorted(gpu_ocr.draw(5, 120)) == list(range(5))
    images = [supervision(readable, 16) for readable in (0, 3, 16, 29)]
    totals = {name: sum(image[name] for image in images) for name in images[0]}
    assert totals == {
        "readable": 48,
        "supervised": 35,
        "images with supervision": 3,
        "images above the limit": 1,
    }


def test_dinov3_conversion_on_a_small_model():
    source = timm.create_model("convnext_tiny", pretrained=False, num_classes=0).eval()
    target = ConvNeXt(depths=[3, 3, 9, 3], dims=[96, 192, 384, 768]).eval()
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.normal_(std=0.05)
    target.load_state_dict(script("convert_dinov3_timm").convert(source.state_dict()), strict=True)
    hidden = expected = torch.randn(1, 3, 64, 64, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        expected = source.stem(expected)
        for index in range(4):
            hidden = target.stages[index](target.downsample_layers[index](hidden))
            expected = source.stages[index](expected)
            torch.testing.assert_close(hidden, expected, atol=1e-4, rtol=1e-4)
