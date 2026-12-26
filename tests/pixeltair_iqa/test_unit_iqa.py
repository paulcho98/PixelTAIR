"""CPU tests of scripts/iqa/unit_iqa.py with stub metrics: no GPU, no pyiqa, no weights.

    python -m pytest tests/pixeltair_iqa
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/iqa"))
import unit_iqa

IDS = ("first", "second.crop_1")  # ids may contain dots


def save_image(path, value, size=(16, 12)):
    Image.fromarray(np.full((size[1], size[0], 3), value, np.uint8)).save(path)


@pytest.fixture
def case(tmp_path, monkeypatch):
    """Two images, their manifest, and metrics that all return restored + 10 * clean.

    The four images have different grey levels, so swapped arguments or a wrong pair change
    the scores: 0.2 + 10 * 0.8 = 8.2 and 0.4 + 10 * 0.6 = 6.4.

    The tool accepts CUDA devices only, so it is given one and the images are kept on the CPU.
    """
    images, clean = tmp_path / "restored", tmp_path / "clean"
    images.mkdir()
    clean.mkdir()
    rows = []
    for number, image_id in enumerate(IDS):
        save_image(images / f"{image_id}.png", 51 * (number + 1))
        save_image(clean / f"{image_id}.png", 204 - 51 * number)
        rows.append({"id": image_id, "hq": str(clean / f"{image_id}.png")})
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    stubs = {column: lambda x, y: x.mean() + 10 * y.mean() for column in unit_iqa.METRICS}
    monkeypatch.setattr(unit_iqa, "create_metrics", lambda device: stubs)
    load_image = unit_iqa.load_image
    monkeypatch.setattr(unit_iqa, "load_image", lambda path, device: load_image(path, "cpu"))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: f"stub card of {device}")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)  # PyTorch's default
    monkeypatch.setattr(unit_iqa.metadata, "version", lambda name: "stub")
    return tmp_path, stubs


def run(folder, device="cuda:0"):
    unit_iqa.main(["--manifest", str(folder / "manifest.jsonl"),
                   "--images", str(folder / "restored"),
                   "--output", str(folder / "scores/out.csv"), "--device", device])


def refuse(folder, error, message):
    with pytest.raises(error, match=message):
        run(folder)
    assert not (folder / "scores").exists()


def test_output(case):
    folder, _ = case
    (folder / "restored/first.json").write_text("{}")  # other files are ignored
    (folder / "restored/COMPLETE").touch()
    run(folder)
    with open(folder / "scores/out.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["id"] for row in rows] == [*IDS, "mean"]
    assert list(rows[0]) == ["id", *unit_iqa.METRICS]
    for row, expected in zip(rows, (8.2, 6.4, 7.3)):
        assert all(float(row[c]) == pytest.approx(expected, abs=1e-5) for c in unit_iqa.METRICS)
    provenance = json.loads((folder / "scores/out.json").read_text())
    assert provenance["number_of_images"] == 2
    assert provenance["card"] == "stub card of cuda:0"
    assert provenance["tf32_matrix_products"] is provenance["tf32_convolutions"] is True
    assert provenance["manifest_sha256"] == unit_iqa.file_sha256(folder / "manifest.jsonl")
    assert provenance["script_sha256"] == unit_iqa.file_sha256(unit_iqa.__file__)


def test_provenance_reads_the_precision(case, monkeypatch):
    folder, _ = case
    monkeypatch.setattr(unit_iqa, "use_unit_precision", lambda: None)
    run(folder)
    provenance = json.loads((folder / "scores/out.json").read_text())
    assert provenance["tf32_matrix_products"] is False


def test_device_not_cuda(case, monkeypatch, capsys):
    folder, _ = case
    for name in ("read_pairs", "create_metrics"):  # refused before anything is loaded
        monkeypatch.setattr(unit_iqa, name, lambda *_: pytest.fail("loaded something"))
    with pytest.raises(SystemExit):
        run(folder, device="cpu")
    assert "TF32, which only CUDA cards have" in capsys.readouterr().err
    assert not (folder / "scores").exists()


def test_missing_image(case):
    folder, _ = case
    (folder / "restored/first.png").unlink()
    refuse(folder, ValueError, "missing.*first.png")


@pytest.mark.parametrize("name", ["stranger.png", "stranger.PNG", "stranger.Png"])
def test_extra_image(case, name):
    folder, _ = case
    save_image(folder / "restored" / name, 9)
    refuse(folder, ValueError, f"not in the manifest.*{name}")


@pytest.mark.parametrize("mode", ["L", "P", "RGBA", "I;16"])
def test_restored_image_of_other_mode(case, mode):
    folder, _ = case
    Image.new(mode, (16, 12)).save(folder / "restored/first.png")
    refuse(folder, ValueError, "first: the restored image is not an 8-bit RGB PNG")


def test_restored_image_with_16_bits(case):
    folder, _ = case  # PIL opens 16-bit RGB as mode "RGB" and drops the low bytes
    path = folder / "restored/first.png"
    data = bytearray(path.read_bytes())
    data[24] = 16
    path.write_bytes(data)
    refuse(folder, ValueError, "first: the restored image is not an 8-bit RGB PNG")


def test_restored_image_of_other_format(case):
    folder, _ = case
    Image.new("RGB", (16, 12)).save(folder / "restored/first.png", format="JPEG")
    refuse(folder, ValueError, "first: the restored image is not an 8-bit RGB PNG")


def test_wrong_size(case):
    folder, _ = case
    save_image(folder / "restored/first.png", 9, size=(12, 16))
    refuse(folder, ValueError, "first: restored")


def test_repeated_id(case):
    folder, _ = case
    manifest = folder / "manifest.jsonl"
    manifest.write_text(manifest.read_text() * 2)
    refuse(folder, ValueError, "more than once")


@pytest.mark.parametrize("name", ["out.csv", "out.json"])
def test_existing_output(case, name):
    folder, _ = case
    (folder / "scores").mkdir()
    (folder / "scores" / name).write_text("earlier result")
    with pytest.raises(FileExistsError, match=name):
        run(folder)
    assert [path.name for path in (folder / "scores").iterdir()] == [name]
    assert (folder / "scores" / name).read_text() == "earlier result"


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_value_not_finite(case, value):
    folder, stubs = case
    stubs["niqe"] = lambda x, y: torch.tensor(value)
    refuse(folder, ValueError, "first: niqe")


def test_image_tensor(tmp_path):
    save_image(tmp_path / "image.png", (255, 51, 0))
    tensor = unit_iqa.load_image(tmp_path / "image.png", "cpu")
    assert tensor.shape == (1, 3, 12, 16) and tensor.dtype == torch.float32
    assert tensor[0, :, 0, 0].tolist() == pytest.approx([1.0, 0.2, 0.0])
