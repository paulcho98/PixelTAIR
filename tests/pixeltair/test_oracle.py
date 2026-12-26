import contextlib
import gc
import io
import itertools
import json
import sys
import tempfile
import weakref
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from test_data import script
from tiny import ITEMS, build


def start(module, directory, *extra, **changes):
    """Run the script in directory with miniature weights; changes replace options."""
    options = {
        "--manifest": directory / "manifest.jsonl",
        "--output": directory / "out",
        "--base-model": directory / "base",
        "--weights": directory / "weights.safetensors",
        "--device": "cpu",
        **changes,
    }
    command = [str(part) for option in options.items() for part in option]
    arguments, sys.argv = sys.argv, ["oracle_text", *command, *extra]
    try:
        module.main()
    finally:
        sys.argv = arguments


def prepare(directory):
    build(directory)
    pixels = np.random.default_rng(0).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(directory / "lq.png")
    rows = [
        {"id": "many", "lq": str(directory / "lq.png"), "instances": ITEMS},
        {"id": "one", "lq": str(directory / "lq.png"), "instances": ITEMS[:1]},
        {"id": "none", "lq": str(directory / "lq.png"), "instances": []},
    ]
    (directory / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows


def refuses(call, message):
    try:
        call()
    except ValueError as error:
        assert message in str(error), error
        return
    raise AssertionError(f"Accepted: {message}")


def test_one_run_per_folder():
    """G2A-07, G2A-R2-02: a folder holds one run; nothing resumes, extends or overwrites it."""
    module = script("oracle_text")
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        rows = prepare(directory)
        load, loads, models = module.ScaleSR.from_pretrained, [], []

        class Pipeline:
            @staticmethod
            def from_pretrained(*args, **options):
                assert (directory / "out/run.json").is_file(), "run.json comes before the model"
                loads.append(options["text"])
                gc.collect()
                assert not any(model() for model in models), "the model of an earlier cell is alive"
                pipe = load(*args, **options)
                models.append(weakref.ref(pipe.model))
                return pipe

        module.ScaleSR = Pipeline
        start(module, directory, "--cells", "C4", "C0")
        assert [text["mode"] for text in loads] == ["branch", "none"]
        out = directory / "out"
        assert {path.name for path in out.iterdir()} == {"run.json", "C0", "C4", "COMPLETE"}
        run = json.loads((out / "run.json").read_text())
        manifest, weights = directory / "manifest.jsonl", directory / "weights.safetensors"
        assert run == {
            "manifest": str(manifest.resolve()),
            "manifest_sha256": module.file_sha256(manifest),
            "weights": str(weights.resolve()),
            "weights_sha256": module.file_sha256(weights),
            "base_model": str((directory / "base").resolve()),
            "base_model_sha256": module.base_sha256(directory / "base"),
            "code_sha256": module.code_sha256(),
            "seed": 0,
            "cells": ["C4", "C0"],
        }
        for cell in ("C0", "C4"):
            assert (out / cell / "COMPLETE").read_text().strip() == "3"
            names = {f"{row['id']}.{kind}" for row in rows for kind in ("png", "json")}
            assert {path.name for path in (out / cell).iterdir()} == names | {"COMPLETE"}
            for row in rows:
                record = json.loads((out / cell / f"{row['id']}.json").read_text())
                assert record["run"] == run
        before = {path: path.read_bytes() for path in out.rglob("*") if path.is_file()}
        refuses(lambda: start(module, directory, "--cells", "C4"), "new or empty")
        refuses(lambda: start(module, directory, "--cells", "C2"), "new or empty")
        assert before == {path: path.read_bytes() for path in out.rglob("*") if path.is_file()}
        for option in (["--shard", "0/2"], ["--limit", "1"], ["--overwrite"]):
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    start(module, directory, "--cells", "C4", *option, **{"--output": directory / "x"})
            except SystemExit:
                continue
            raise AssertionError(f"Accepted {option}")

        other = {"--output": directory / "crashed"}
        run_row = module.run_row

        def crash(pipe, cell, row, seed):
            if row["id"] == "one":
                raise RuntimeError("crash")
            return run_row(pipe, cell, row, seed)

        module.run_row = crash
        try:
            start(module, directory, "--cells", "C0", **other)
        except RuntimeError:
            pass
        assert not list((directory / "crashed").rglob("COMPLETE"))
        module.run_row = run_row
        refuses(lambda: start(module, directory, "--cells", "C0", **other), "new or empty")

        def replaced(pipe, cell, row, seed):
            (directory / "base/vocab.json").touch()
            return run_row(pipe, cell, row, seed)

        module.run_row = replaced
        other = {"--output": directory / "replaced"}
        refuses(lambda: start(module, directory, "--cells", "C0", **other), "changed during the run")
        assert not list((directory / "replaced").rglob("COMPLETE"))


def test_manifest_ids_are_file_names():
    """G2A-R3-06: refused before anything is hashed, loaded or written."""
    module = script("oracle_text")
    lines = lambda *names: "".join(json.dumps({"id": name}) + "\n" for name in names).encode()  # noqa: E731
    assert len(module.read_manifest(lines("sa_1_crop_0", "Canon_001 (2)", "a.b", "é"))) == 4
    wrong = ("", ".", "..", "../run", "./abc", "a/b", "/tmp/x", "a\\b", "a\0b", "a\n", " a", ".x", 3, None)
    for name in (*wrong, "x" * 300):
        refuses(lambda: module.read_manifest(lines("ok", name)), "not a plain file name")
    for pair in (("a", "a"), ("Abc", "abc"), ("\u00e9", "e\u0301")):
        refuses(lambda: module.read_manifest(lines(*pair)), "name the same file")
    refuses(lambda: module.read_manifest(b""), "empty")
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        (directory / "manifest.jsonl").write_bytes(lines("../run"))
        (directory / "base").mkdir()
        (directory / "weights.safetensors").touch()
        module.file_sha256 = module.ScaleSR = None
        refuses(lambda: start(module, directory, "--cells", "C0"), "not a plain file name")
        assert not (directory / "out").exists()


def test_base_model_hash():
    """G2A-R2-02: every file of the base model counts, the download cache does not."""
    module = script("oracle_text")
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        for name in ("config.json", "merges.txt", "sub/part.safetensors", ".cache/x"):
            (directory / name).parent.mkdir(exist_ok=True)
            (directory / name).write_text(name)
        hashes = [module.base_sha256(directory)]
        (directory / ".cache/x").write_text("other")
        assert module.base_sha256(directory) == hashes[0]
        for name in ("config.json", "merges.txt", "sub/part.safetensors"):
            (directory / name).write_text("other")
            hashes.append(module.base_sha256(directory))
        (directory / "config.json").rename(directory / "renamed.json")
        hashes.append(module.base_sha256(directory))
        assert len(set(hashes)) == 5


def test_cells_ignore_the_options_of_the_weights():
    """A cell means the same for weights trained with other conditioning options."""
    module = script("oracle_text")
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        prepare(directory)
        text = {"mode": "branch", "slot": "user", "dilate": 2, "max_instances": 1, "template": " {text}"}
        weights = directory / "weights.safetensors"
        with safe_open(weights, "pt") as handle:
            metadata = handle.metadata()
        trained = directory / "trained.safetensors"
        save_file(load_file(weights), trained, metadata={**metadata, "text": json.dumps(text)})
        for name, path in (("released", weights), ("trained", trained)):
            options = {"--weights": path, "--output": directory / name}
            start(module, directory, "--cells", "C0", "C4", **options)
        for cell in ("C0", "C4"):
            for kind in ("png", "json"):
                files = [directory / name / cell / f"many.{kind}" for name in ("released", "trained")]
                if kind == "png":
                    assert np.array_equal(*(np.asarray(Image.open(path)) for path in files)), cell
                else:
                    first, second = (json.loads(path.read_text())["text"] for path in files)
                    assert first == second


def test_every_cell_end_to_end():
    module = script("oracle_text")
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        rows = prepare(directory)
        start(module, directory, "--cells", *module.CELLS)
        images, records = {}, {}
        for cell in module.CELLS:
            for row in rows:
                path = directory / "out" / cell / row["id"]
                images[cell, row["id"]] = np.asarray(Image.open(path.with_suffix(".png")))
                records[cell, row["id"]] = json.loads(path.with_suffix(".json").read_text())
        assert all(image.shape == (512, 512, 3) for image in images.values())
        assert records["C4", "many"]["instances"] == ITEMS and records["C4", "many"]["tokens"] > 3
        assert records["C0", "many"]["instances"] == [] and records["C0", "many"]["tokens"] == 0
        assert (records["C5", "many"]["changed"], records["C5", "many"]["fixed"]) == (3, 0)
        assert len({json.dumps(record["run"]) for record in records.values()}) == 1
        for (cell, name), record in records.items():
            row = next(row for row in rows if row["id"] == name)
            expected = module.cell_instances(cell, row["instances"], 0, name)
            fields = ("instances", "shuffled", "changed", "fixed")
            assert tuple(record[field] for field in fields) == expected
        assert records["C5", "many"]["shuffled"] and not records["C5", "one"]["shuffled"]
        for cell in module.CELLS:
            assert np.array_equal(images[cell, "none"], images["C0", "none"])
        assert np.array_equal(images["C5", "one"], images["C4", "one"])
        # Nine interventions, nine different images; with one instance focus and bind coincide.
        for first, second in itertools.combinations(module.CELLS, 2):
            same = np.array_equal(images[first, "many"], images[second, "many"])
            assert not same, f"{first} and {second} give the same image"
        assert np.array_equal(images["C3", "one"], images["C4", "one"])
