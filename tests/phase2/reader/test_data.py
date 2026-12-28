import functools
import hashlib
import json
import tempfile
from pathlib import Path

import data
import labels
import numpy as np
import paths
import torch
from PIL import Image
from scalesr.data.degradation import Degradation
from scalesr.data.satext import ids_sha256
from test_labels import polygon


@functools.lru_cache(maxsize=None)
def stand_in():
    """12 drawn crops of 8 sources: one source excluded (2 crops), one crop with a phrase."""
    folder = Path(tempfile.mkdtemp(prefix="satext_"))
    (folder / "images").mkdir()
    rng, records = np.random.default_rng(0), {}
    for n in range(12):
        name = f"sa_{n % 8}_crop_{n // 8}"
        coarse = Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8))
        coarse.resize((512, 512), Image.Resampling.BICUBIC).save(folder / "images" / f"{name}.jpg", quality=95)
        text = "two words" if name == "sa_5_crop_0" else f"W{n}"
        items = [{"text": text, "polygon": polygon(10, 10 + 9 * n, 90, 60 + 9 * n).tolist(), "bbox": []}]
        records[name] = {"0": {"text_instances": items}}
    (folder / "restoration_dataset.json").write_text(json.dumps(records))
    (folder / "exclude.txt").write_text("sa_3_crop_0\n")
    return folder


def reader_data(seed=123):
    folder = stand_in()
    return data.ReaderData(folder, paths.DEGRADATION, folder / "exclude.txt", ids_sha256(["sa_3_crop_0"]), seed)


@functools.lru_cache(maxsize=None)
def real_data():
    return data.ReaderData(paths.TRAIN_DATA, paths.DEGRADATION, paths.EXCLUDE_IDS, paths.EXCLUDE_SHA256, 123)


def loaded(source, start, stop, workers):
    dataset = data.Presentations(source, start, stop)
    return list(torch.utils.data.DataLoader(dataset, batch_size=None, shuffle=False, num_workers=workers))


def same(first, second):
    assert len(first) == len(second)
    for a, b in zip(first, second):
        assert a.keys() == b.keys() == {"k", "epoch", "id", "seed", "image", "answer", "records"}
        assert np.array_equal(np.asarray(a["image"]), np.asarray(b["image"])), a["k"]
        assert all(a[key] == b[key] for key in a if key != "image"), a["k"]


def test_split_and_quarantine():
    source = reader_data()
    assert source.quarantined == {"sa_5_crop_0": labels.WHITE_SPACE}
    assert source.kept_ids == sorted(source.kept_ids) and len(source.kept_ids) == 9
    assert not {"sa_3_crop_0", "sa_3_crop_1", "sa_5_crop_0"} & set(source.kept_ids)  # the sibling is out too
    counts = [source.split[key] for key in ("records", "excluded", "before_quarantine", "quarantined", "kept")]
    assert counts == [12, 2, 10, 1, 9]


def test_exclusion_list_is_checked():
    folder = stand_in()
    for wrong in ("0" * 64, None, ""):
        try:
            data.ReaderData(folder, paths.DEGRADATION, folder / "exclude.txt", wrong, 123)
        except ValueError:
            continue
        raise AssertionError(f"accepted the hash {wrong!r}")


def test_expected_split_is_checked():
    folder, digest = stand_in(), ids_sha256(["sa_3_crop_0"])
    data.EXPECTED[digest] = {**data.EXPECTED[paths.EXCLUDE_SHA256]}
    try:
        reader_data()
    except ValueError as error:
        assert "117784" in str(error), (folder, error)
    else:
        raise AssertionError("accepted another split under a known list")
    finally:
        del data.EXPECTED[digest]


def test_stream_follows_the_rule():
    source, n = reader_data(), 9
    for k in (0, 8, 9, 20):
        epoch = k // n
        names = np.random.Generator(np.random.PCG64([123, epoch])).permutation(n)
        name = source.kept_ids[names[k % n]]
        digest = hashlib.sha256(f"native_reader_lq_lora:123:lq:{epoch}:{name}".encode()).digest()
        shown = source.presentation(k)
        assert (shown["k"], shown["epoch"], shown["id"]) == (k, epoch, name)
        assert shown["seed"] == int.from_bytes(digest[:4], "big") >> 1
        assert shown["image"].mode == "RGB" and shown["image"].size == (512, 512)
        text = f"W{int(name.split('_')[1]) + 8 * int(name[-1])}"
        assert [record["text"] for record in shown["records"]] == [text] and f'"{text}"' in shown["answer"]


def test_epochs_are_different_permutations():
    source = reader_data()
    epochs = [[source.presentation(k)["id"] for k in range(9 * e, 9 * e + 9)] for e in range(2)]
    assert sorted(epochs[0]) == sorted(epochs[1]) == source.kept_ids and epochs[0] != epochs[1]
    seeds = {source.presentation(k)["seed"] for k in range(18)}
    assert len(seeds) == 18
    assert [reader_data(7).presentation(k)["id"] for k in range(9)] != epochs[0]


def test_workers_and_resume_change_nothing():
    source = reader_data()
    whole = loaded(source, 0, 20, 0)
    assert [item["k"] for item in whole] == list(range(20))
    same(whole, loaded(source, 0, 20, 4))
    same(whole[7:], loaded(reader_data(), 7, 20, 4))  # a new process state, resumed at k = 7
    same(whole[11:12], [source.presentation(11)])


def test_presentation_ignores_and_keeps_global_state():
    source, threads = reader_data(), torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        torch.manual_seed(1)
        state = torch.random.get_rng_state()
        first = source.presentation(3)
        assert torch.equal(state, torch.random.get_rng_state()) and torch.get_num_threads() == 4
        torch.manual_seed(2)
        same([first], [source.presentation(3)])
        torch.set_num_threads(1)
        same([first], [source.presentation(3)])
    finally:
        torch.set_num_threads(threads)


def test_range_of_presentations():
    part = data.Presentations(reader_data(), 5, 8)
    assert len(part) == 3
    for index in (-1, 3):
        try:
            part[index]
        except IndexError:
            continue
        raise AssertionError(index)


def test_low_quality_is_the_stored_development_input():
    """Pixel for pixel, for the first 10 development images."""
    degradation = Degradation(paths.DEGRADATION)
    rows = [json.loads(line) for line in (paths.DEV_SPLIT / "images.jsonl").read_text().splitlines()[:10]]
    for row in rows:
        made = data.low_quality(degradation, paths.TRAIN_DATA / f"images/{row['id']}.jpg", row["seed"])
        with Image.open(paths.DEV_SPLIT / f"lq/{row['id']}.png") as stored:
            assert stored.mode == "RGB" and np.array_equal(np.asarray(made), np.asarray(stored)), row["id"]


def test_real_split_and_stream():
    source = real_data()
    assert source.split["before_quarantine"] == 117784 and source.split["excluded"] == 1711
    same(loaded(source, 0, 8, 0), loaded(source, 0, 8, 2))


def test_audit_counts_the_content_of_targets_only():
    import audit

    def item(text, place):
        return {"text": text, "polygon": polygon(10, 10 + 40 * place, 90, 40 + 40 * place)}

    crops = [
        ("kept", [item("é", 0), item("é", 1), item("x" * 26, 2)]),
        ("quarantined", [item("two wörds", 0), item("ü", 1), item("ü", 2), item("y" * 30, 3)]),
    ]
    result = audit.audit(crops, audit.Tokens())
    names = ("crops_with_a_repeated_string", "instances_not_ascii", "instances_longer_than_25_characters")
    assert [result["target_content"][name] for name in names] == [1, 2, 1]
    assert [result["content_of_all_crops_before_quarantine"][name] for name in names] == [2, 5, 2]
    assert result["targets"] == {"crops": 1, "instances": 3} and result["quarantine"]["crops"] == 1
