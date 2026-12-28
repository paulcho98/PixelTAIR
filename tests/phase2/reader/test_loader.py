"""Reader-only loading, reading, panel, scoring and the comparison of parity.py, on the miniature model and by hand."""

import contextlib
import copy
import functools
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import loading
import miniature
import numpy as np
import panel
import parity
import paths
import scoring
import torch
from reading import observed, prediction, read_image

PREFIX = "<think>\n\n</think>\n\n"
LAUNCHER = paths.RUNS / "phase2/launch/reader_panel.sh"


def raises(function, text, kind=(ValueError, RuntimeError, SystemExit)):
    try:
        function()
    except kind as error:
        assert text in str(error), error
    else:
        raise AssertionError(f"Expected an error: {text}")


@functools.lru_cache(maxsize=1)
def reader():
    return miniature.reader()


def drawn():
    return paths.phase1("loader").drawn_image()


# ---------------------------------------------------------------- loading


def test_understanding_tensors_equal_the_checkpoint_and_generation_ones_are_empty():
    value, base = reader(), miniature.checkpoint()
    check = loading.check_loaded(value, base)
    assert check["passed"], check
    saved = paths.phase1("loader").CheckpointTensors(base)
    parameters = dict(value.model.named_parameters())
    assert set(parameters) == set(saved)  # nothing but the tensors of the checkpoint
    empty = {name for name, tensor in parameters.items() if not tensor.numel()}
    assert empty == {name for name in saved if "_mot_gen" in name or name.startswith("fm_modules.")} and empty
    for name in ("language_model.lm_head.weight", "language_model.model.embed_tokens.weight"):
        assert torch.equal(parameters[name], saved[name]) and parameters[name].dtype == torch.bfloat16
    assert not any(tensor.requires_grad for tensor in parameters.values())


def test_the_check_notices_every_kind_of_wrong_model():
    base = miniature.checkpoint()
    value = miniature.reader()
    layer = value.model.language_model.model.layers[1]
    before = layer.self_attn.q_proj.weight.data
    layer.self_attn.q_proj.weight.data = before.clone()
    layer.self_attn.q_proj.weight.data[0, 0] += 1
    found = loading.check_loaded(value, base)
    assert found["understanding_tensors_changed"] == ["language_model.model.layers.1.self_attn.q_proj.weight"]
    layer.self_attn.q_proj.weight.data = before
    layer.self_attn.q_proj_mot_gen.weight.data = torch.ones(2)
    found = loading.check_loaded(value, base)
    assert found["generation_only_tensors_with_data"] == ["language_model.model.layers.1.self_attn.q_proj_mot_gen.weight"]
    layer.self_attn.q_proj_mot_gen.weight.data = torch.ones(0)
    assert loading.check_loaded(value, base)["passed"]
    layer.self_attn.rotary_emb.inv_freq = layer.self_attn.rotary_emb.inv_freq.to(torch.bfloat16)
    found = loading.check_loaded(value, base)
    assert found["rotary_embeddings_without_native_frequencies"] == ["layer 1 temporal"] and not found["passed"]


def test_inventory_groups():
    names = {
        "language_model.model.layers.3.self_attn.q_proj.weight": "understanding language layers",
        "language_model.model.layers.3.self_attn.q_proj.base_layer.weight": "understanding language layers",
        "language_model.model.layers.3.self_attn.q_proj.lora_A.default.weight": "adapters",
        "language_model.model.layers.3.mlp.down_proj.weight": "understanding language layers",
        "language_model.model.layers.3.mlp_mot_gen.down_proj.weight": "generation-only",
        "language_model.model.layers.3.self_attn.k_norm_hw.weight": "norms",
        "language_model.model.layers.3.input_layernorm.weight": "norms",
        "language_model.model.layers.3.input_layernorm_mot_gen.weight": "generation-only",
        "language_model.model.norm.weight": "norms",
        "language_model.model.embed_tokens.weight": "token embedding",
        "language_model.lm_head.weight": "head",
        "vision_model.embeddings.patch_embedding.weight": "vision tower",
        "fm_modules.vision_model_mot_gen.embeddings.patch_embedding.weight": "generation-only",
        "something.weight": "other",
    }
    assert {name: loading.group(name) for name in names} == names
    record, groups = reader().inventory, reader().inventory["groups"]
    assert groups["other"]["tensors"] == groups["adapters"]["tensors"] == 0
    assert groups["generation-only"]["tensors"] > 0 == groups["generation-only"]["bytes"]
    assert groups["understanding language layers"]["tensors"] == 3 * 7  # q, k, v, o, gate, up, down
    assert groups["norms"]["tensors"] == 3 * 6 + 1
    for name in loading.UNDERSTANDING:
        assert groups[name]["unique_storages"] == groups[name]["tensors"] == groups[name]["tensors_with_data"]
        assert list(groups[name]["bytes_per_device"]) == ["cpu"] and groups[name]["types"] == ["torch.bfloat16"]
    head = groups["head"]
    assert head["bytes"] == 2 * head["elements"] == 2 * 151936 * miniature.tiny.HIDDEN
    assert record["head_is_tied_to_the_embedding"] is False
    json.dumps(record)


def test_reading_equals_the_unreduced_model():
    from scalesr.models import backbone

    miniature.narrow_decoder()
    base, value = miniature.checkpoint(), reader()
    model = backbone.load_base(base).eval()
    full = paths.phase1("loader").NativeReader(model, value.tokenizer, "cpu")
    protocol = paths.phase1("protocol")
    settings = {**protocol.PROMPT, "max_new_tokens": 6}
    wanted = full.read(drawn(), reader_scale=2, **settings)
    with observed(value) as seen:
        record = read_image(value, drawn(), max_new_tokens=6)
    assert record["token_ids"] == wanted["token_ids"] and len(record["token_ids"]) == 6 and not record["finished"]
    assert record["prompt_tokens"] == wanted["prompt_tokens"] and record["image_size"] == [1024, 1024]
    assert seen["forward_passes"] == 6 and seen["first_logits"].argmax() == record["token_ids"][0]
    assert not value.model.language_model._forward_hooks
    assert not value.model.vision_model.embeddings.cos_cached_x.is_inference()
    assert prediction("a", record) == {"id": "a", "status": "unfinished", "words": []}


# ---------------------------------------------------------------- scoring


def box(x, y, width, height):
    """A 16-point polygon as in SA-Text."""
    return miniature.tiny.polygon(x, y, x + width, y + height)


def answer(entries):
    """A finished record; boxes in pixels of the 512 frame."""
    listed = [{"bbox_2d": [v * 1000 / 512 for v in (x, y, x + w, y + h)], "text_content": text} for text, (x, y, w, h) in entries]
    return {"answer": PREFIX + json.dumps(listed), "finished": True}


def scored(rows, records):
    return scoring.score(rows, {name: prediction(name, record) for name, record in records.items()})


def test_scoring_against_a_hand_made_case():
    rows = [
        {"id": "a", "instances": [
            {"text": "Open", "polygon": box(16, 16, 64, 12)},     # below 16
            {"text": "STOP", "polygon": box(16, 64, 96, 16)},     # 16 to 24
            {"text": "caf\u00e9", "polygon": box(16, 128, 96, 32)},   # 32 to 48
            {"text": "Sale!", "polygon": box(16, 256, 160, 64)},  # 48 and above
        ]},
        {"id": "b", "instances": [{"text": "X", "polygon": box(16, 16, 64, 64)}]},
        {"id": "c", "instances": [{"text": "Y", "polygon": box(16, 16, 24, 24)}]},
    ]  # fmt: skip
    records = {
        "a": answer([
            ("open", (16, 16, 64, 12)),   # exact but for the case
            ("open", (16, 16, 64, 12)),   # the same again: false
            ("dot", (300, 300, 0, 10)),   # a region without area does not count
            ("STOP", (16, 64, 96, 16)),   # exact
            ("cafe", (16, 128, 96, 32)),  # misread
            ("Sale", (16, 256, 160, 64)), # official and normalized, not raw
            ("ghost", (400, 400, 64, 28)),  # false, 24 to 32
        ]),
        "b": {"answer": PREFIX + "no list", "finished": True},
        "c": {"answer": PREFIX + '[{"bbox_2d"', "finished": False},
    }  # fmt: skip
    result = scored(rows, records)
    answers = result["answers"]
    assert (answers["parsed_answers"], answers["unparseable_answers"], answers["unfinished_answers"]) == (1, 1, 1)
    assert result["predicted_words_whose_region_does_not_count"] == 1
    whole = result["localized"]["all"]
    assert (whole["ground_truth"], whole["predictions"], whole["matched"], whole["false_predictions"]) == (6, 6, 4, 2)
    # The official formatter drops the accent of a prediction only; "caf" + e-acute is never equal to "cafe".
    assert [whole[rule]["exact"] for rule in scoring.RULES] == [3, 3, 1]
    assert abs(whole["official"]["precision"] - 3 / 6) < 1e-12 and abs(whole["official"]["recall"] - 3 / 6) < 1e-12
    lines = {name: (v["ground_truth"], v["matched"], v["false_predictions"], v["raw"]["exact"]) for name, v in result["localized"].items()}
    assert lines == {
        "all": (6, 4, 2, 1), "below 16 px": (1, 1, 1, 0), "16 to below 24 px": (1, 1, 0, 1),
        "24 to below 32 px": (1, 0, 1, 0), "32 to below 48 px": (1, 1, 0, 0), "48 px and above": (2, 1, 0, 0),
        "below 32 px": (3, 2, 2, 1),
    }  # fmt: skip
    assert [w["read_as"] for w in result["words"]] == ["open", "STOP", "cafe", "Sale", None, None]
    assert sorted(f["text"] for f in result["false_predictions"]) == ["ghost", "open"]
    text = result["string"]["raw"]
    assert (text["hits"], text["predicted"], text["truth"]) == (1, 7, 6)
    # Phase-1's own function on the same input gives the same totals.
    phase1 = paths.phase1("score_words").localized(rows, {k: prediction(k, v) for k, v in records.items()}, False)["totals"]
    assert phase1 == {"gt": 6, "det": 6, "tp_det": 4, "tp_e2e": 3}


def test_a_reference_that_normalizes_to_nothing_is_left_out_of_the_normalized_rule_only():
    rows = [{"id": "a", "instances": [
        {"text": "\u8d8a\u79c0\u5357\u8def", "polygon": box(16, 16, 96, 14)}, {"text": "&", "polygon": box(16, 64, 96, 14)},
        {"text": "OPEN", "polygon": box(16, 128, 96, 14)}, {"text": "&", "polygon": box(16, 400, 96, 14)}]}]  # fmt: skip
    found = [("\u8d8a\u79c0\u5357\u8def", (16, 16, 96, 14)), ("x", (16, 64, 96, 14)), ("open", (16, 128, 96, 14)),
             ("&", (300, 300, 96, 14))]  # fmt: skip
    result = scored(rows, {"a": answer(found)})
    for size in ("all", "below 16 px", scoring.BELOW_32):
        line = result["localized"][size]
        assert (line["ground_truth"], line["matched"], line["false_predictions"]) == (4, 3, 1)
        raw, normalized = line["raw"], line["normalized"]
        assert (raw["ground_truth"], raw["ground_truth_excluded"], raw["predictions"], raw["exact"]) == (4, 0, 4, 1)
        assert (normalized["ground_truth"], normalized["ground_truth_excluded"]) == (1, 3)
        assert (normalized["predictions"], normalized["predictions_excluded"]) == (2, 2)  # OPEN and the false "&"
        assert (normalized["exact"], normalized["matched_but_misread"]) == (1, 0)
        assert (normalized["precision"], normalized["recall"], raw["recall"]) == (0.5, 1.0, 0.25)
        assert line["official"]["ground_truth"] == 4 and line["official"]["predictions"] == 4
    assert [w["scorable"] for w in result["words"]] == [False, False, True, False]
    assert not result["words"][0]["normalized"] and result["words"][0]["raw"]


def test_the_five_view_threshold_is_exact():
    """47 of 100 words against 27: 20 points, although 100 * (47/100 - 27/100) is below 20 in floating point."""
    assert 100 * (47 / 100 - 27 / 100) < 20
    texts = [f"w{k}" for k in range(100)]
    rows = [{"id": "a", "instances": [{"text": text, "polygon": box(5 * (k % 10) * 10, 5 * (k // 10) * 10, 40, 20)}
                                      for k, text in enumerate(texts)]}]  # fmt: skip

    def read(hits):
        base = {"new_tokens": 1, "seconds": 1.0, "image_tokens": 1}
        spotting = answer([(texts[k], (50 * (k % 10), 50 * (k // 10), 40, 20)) for k in range(27)])
        crops = [{"answer": PREFIX + (text if k < hits else "?"), "finished": True, **base} for k, text in enumerate(texts)]
        raw = {"spotting": [{**spotting, **base}], "transcription": [{"answer": PREFIX + "[]", "finished": True, **base}],
               "degraded": crops, "clean": crops}  # fmt: skip
        return panel.analyze(rows, {"a": raw})[0]["five_views"]

    assert read(47)["more_words_read"] == 20 and read(47)["worth_running"] is True
    assert read(46)["worth_running"] is False


def test_a_region_that_does_not_count_does_not_shift_the_matches():
    rows = [{"id": "a", "instances": [{"text": "B", "polygon": box(16, 16, 64, 64)}]}]
    result = scored(rows, {"a": answer([("A", (300, 16, 0, 9)), ("B", (16, 16, 64, 64))])})
    assert result["words"][0]["read_as"] == "B" and result["words"][0]["raw"]


def test_size_strata_are_closed_on_the_left():
    names = [scoring.size_of(box(10, 10, 100, side))[1] for side in (15.9, 16, 24, 32, 47.9, 48)]
    strata = scoring.conventions().STRATA
    assert names == [strata[k] for k in (0, 1, 2, 3, 3, 4)]


def test_scoring_refuses_other_ids():
    raises(lambda: scoring.score([{"id": "a", "instances": []}], {}), "not those of the rows")


# ---------------------------------------------------------------- panel


def test_panel_selection_of_a_hand_made_manifest():
    big, small = {"text": "A", "polygon": box(0, 0, 100, 40)}, {"text": "b", "polygon": box(0, 0, 100, 10)}
    rows = [{"id": f"first{k}", "instances": [small] * 30} for k in range(40)]
    rows += [{"id": f"plain{k}", "instances": [big]} for k in range(15)]
    rows += [{"id": f"small{k}", "instances": [small] * (1 + k % 2)} for k in range(14)]
    rows += [{"id": f"dense{k}", "instances": [big] * (5 + k)} for k in range(12)]
    before = copy.deepcopy(rows)
    found = panel.select(rows)
    assert rows == before and found["first"] == [f"first{k}" for k in range(40)]
    assert found["dense"] == [f"dense{k}" for k in reversed(range(12))]
    # two small words first, then one, each in manifest order
    assert found["small"] == [f"small{k}" for k in (1, 3, 5, 7, 9, 11, 13, 0, 2, 4, 6, 8)]


def test_the_real_panel_is_the_recorded_one():
    record = panel.panel_record()
    assert record == panel.panel_record() and record["images"] == len(set(record["ids"])) == 64
    assert record["instances"] == 270
    if panel.PANEL_FILE.exists():
        assert json.loads(panel.PANEL_FILE.read_text()) == record


def test_transcriptions_and_crop_answers():
    done = lambda text: {"answer": PREFIX + text, "finished": True}  # noqa: E731
    found = panel.transcribed("a", done('```json\n["Hotel Red", "x"]\n```'))
    assert found["status"] == "parsed" and [w["text"] for w in found["words"]] == ["Hotel", "Red", "x"]
    for text in ("Hotel Red", '["a", 1]', '{"a": 1}'):
        assert panel.transcribed("a", done(text)) == {"id": "a", "status": "unparseable", "words": []}
    assert panel.transcribed("a", {"answer": PREFIX + '["a"]', "finished": False})["status"] == "unfinished"
    assert panel.crop_text(done(" Red \n")) == "Red"
    assert panel.crop_text({"answer": PREFIX + "Red", "finished": False}) is None


def test_crops_are_those_of_the_fixed_crop_score():
    pixels = np.random.default_rng(0).integers(0, 256, (512, 512, 3), dtype=np.uint8)
    image = panel.Image.fromarray(pixels)
    assert tuple(panel.crop_height_width()) == (64, 256)
    crops = panel.word_images(image, [box(100, 200, 256, 64), box(0, 0, 90, 20)])
    assert [crop.size for crop in crops] == [(256, 64)] * 2
    assert np.array_equal(np.asarray(crops[0]), pixels[200:264, 100:356])  # a box of the crop's own size: its pixels


def test_the_four_readings_and_their_summary_on_the_miniature():
    folder = Path(tempfile.mkdtemp(prefix="panel_"))
    pixels = np.random.default_rng(1).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    panel.Image.fromarray(pixels).save(folder / "lq.png")
    drawn().save(folder / "hq.png")
    rows = [{"id": "a", "lq": str(folder / "lq.png"), "hq": str(folder / "hq.png"), "instances": [
        {"text": "OPEN", "polygon": box(60, 80, 200, 70)}, {"text": "&", "polygon": box(60, 300, 20, 20)}]}]  # fmt: skip
    before = panel.read_image
    panel.read_image = lambda reader, image, **more: read_image(reader, image, **{**more, "max_new_tokens": 2})
    try:
        raw = {"a": panel.read_row(reader(), rows[0])}
    finally:
        panel.read_image = before
    raw = json.loads(json.dumps(raw))
    assert [len(raw["a"][mode]) for mode in panel.MODES] == [1, 1, 2, 2]
    assert raw["a"]["spotting"][0]["image_tokens"] == raw["a"]["transcription"][0]["image_tokens"] == 1024
    raw["a"]["spotting"][0].update(answer([("OPEN", (60, 80, 200, 70))]))
    raw["a"]["transcription"][0].update(answer=PREFIX + '["open"]', finished=True)
    raw["a"]["degraded"][0].update(answer=PREFIX + "open", finished=True)
    raw["a"]["clean"][0].update(answer=PREFIX + "OPEN", finished=True)
    result, words = panel.analyze(rows, raw)
    line = result["same_words"]["all"]
    assert line["words"] == 1  # "&" is not read by the crop scores
    assert (line["raw"], line["degraded_normalized"], line["degraded_raw"], line["clean_raw"]) == (1, 1, 0, 1)
    assert line["transcription_strings"]["normalized"]["lower"] == 1 == line["spotting_strings"]["raw"]["upper"]
    assert [w["scored"] for w in words] == [True, False] and result["cost"]["degraded"]["unfinished"] == 1
    assert result["five_views"]["worth_running"] is False
    text = panel.markdown(result, "title")
    assert "| all | 1 | 100.0 / 100.0 |" in text, text


def test_windows_are_mapped_back_and_merged():
    word = {"text": "THE", "polygon": [[0, 0], [256, 0], [256, 128], [0, 128]]}
    (moved, place), = panel.in_frame([word], (224, 224, 512, 512))
    assert place == (224, 224, 368, 296) and moved["polygon"][2] == [368, 296]
    first, again, other = ("THE", (0, 0, 100, 20)), ("THF", (10, 0, 105, 20)), ("THE", (200, 0, 300, 20))
    assert panel.merged([[first], [again, other]]) == ["THE", "THE"]
    assert panel.merged([[first, first]]) == ["THE", "THE"]  # duplicates within one view are the reader's own


# ---------------------------------------------------------------- parity


def record_of(tokens, **more):
    return {"id": "a", "token_ids": tokens, "answer": "x", "finished": True, "prompt_tokens": 5, "image_tokens": 4,
            "image_size": [64, 64], **more}  # fmt: skip


def test_parity_comparison():
    old = record_of([5, 6, 7])
    same = parity.compare(old, record_of([5, 6, 7]))
    assert same["equal"] and same["first_difference"] is None
    changed = parity.compare(old, record_of([5, 9, 7]))
    assert not changed["equal"] and (changed["first_difference"], changed["stored_token"], changed["new_token"]) == (1, 6, 9)
    shorter = parity.compare(old, record_of([5, 6]))
    assert not shorter["equal"] and (shorter["first_difference"], shorter["stored_token"], shorter["new_token"]) == (2, 7, None)
    assert not parity.compare(old, record_of([5, 6, 7], prompt_tokens=6))["equal"]
    good, bad = {"passed": True}, {"passed": False}
    assert parity.verdict([same] * 60, good)["passed"]
    assert not parity.verdict([same] * 59, good)["passed"] and not parity.verdict([same] * 60, bad)["passed"]
    failed = parity.verdict([same] * 59 + [changed], good)
    assert not failed["passed"] and failed["differing"] == ["a"] and failed["equal"] == 59


def test_stored_readings_and_their_inputs():
    stored = parity.stored_readings()
    rows = parity.development_rows(stored)
    assert len(rows) == 60
    parity.low_quality_image(rows[0])  # equal to the image that Phase 1 saved


def test_a_finished_parity_check_is_not_repeated_or_replaced():
    path = Path(tempfile.mkdtemp(prefix="parity_")) / "parity.json"
    assert parity.finished(path, {"code": 1}) is False
    path.write_text(json.dumps({"verdict": {"passed": True}, "identity": {"code": 1}}))
    assert parity.finished(path, {"code": 1}) is True
    raises(lambda: parity.finished(path, {"code": 2}), "move the folder away")
    path.write_text(json.dumps({"verdict": {"passed": False}, "identity": {"code": 1}}))
    raises(lambda: parity.finished(path, {"code": 1}), "move the folder away")


# ---------------------------------------------------------------- launcher (a stand-in for nvidia-smi, no card)


def launch(*arguments, used="2", **more):
    folder = Path(tempfile.mkdtemp(prefix="launcher_"))
    (folder / "nvidia-smi").write_text(f"#!/bin/bash\necho {used}\n")
    (folder / "nvidia-smi").chmod(0o755)
    environment = {**os.environ, "PATH": f"{folder}:{os.environ['PATH']}", "TREE": str(paths.TREE), **more}
    done = subprocess.run([str(LAUNCHER), *arguments], env=environment, capture_output=True, text=True)
    return types.SimpleNamespace(code=done.returncode, lines=done.stdout.strip().split("\n"))


def test_launcher_refusals():
    for arguments, used, reason in (
        (("0",), "2", "refused"), (("1",), "2", "refused"), (("2",), "2", "refused"), ((), "2", "not a card index"),
        (("03",), "2", "not a card index"), (("3,0",), "2", "not a card index"), (("9",), "1001", "in use"),
        (("9",), "[N/A]", "nvidia-smi says"), (("9", "both"), "2", "parity, panel or all"),
    ):  # fmt: skip
        # PRINT_ONLY only where the card check is not what is tested; the refusals come before any program starts.
        result = launch(*arguments, used=used)
        assert result.code == 1 and result.lines[-1] == "READER_PANEL_EXIT 1", (arguments, result)
        assert reason in result.lines[0], (arguments, result)
    shown = launch("9", PRINT_ONLY="1")
    assert shown.code == 0 and "parity.py" in shown.lines[0] and "panel.py run" in shown.lines[1], shown
    assert shown.lines[-1] == "READER_PANEL_EXIT 0"


# ---------------------------------------------------------------- the two programs from start to end


def identity_now(code, tree=paths.TREE):
    digest = paths.phase1("shared").file_sha256
    return {"code": code, "tree": str(tree), "reader_files": {name: digest(paths.HERE / name) for name in ("panel.py", "scoring.py", "reading.py")}}


@contextlib.contextmanager
def on_the_miniature(limit=2):
    """parity.main and panel.run with the miniature model on the CPU, drawn images and two tokens per answer."""
    folder = Path(tempfile.mkdtemp(prefix="programs_"))
    rows = []
    for number in range(limit):
        pixels = np.random.default_rng(number).integers(0, 256, (128, 128, 3), dtype=np.uint8)
        panel.Image.fromarray(pixels).save(folder / f"{number}.png")
        drawn().save(folder / f"{number}.hq.png")
        rows.append({"id": f"r{number}", "lq": str(folder / f"{number}.png"), "hq": str(folder / f"{number}.hq.png"),
                     "instances": [{"text": "OPEN", "polygon": box(60, 80, 200, 70)}]})  # fmt: skip
    short = lambda value, image, **more: read_image(value, image, **{**more, "max_new_tokens": 2})  # noqa: E731
    base = miniature.checkpoint()
    check, load = loading.check_loaded, loading.load_reader
    ids = [row["id"] for row in rows]
    changes = [
        (loading, "load_reader", lambda *_: load("cpu", base)), (loading, "identity", lambda: identity_now(1)),
        (loading, "check_loaded", lambda value: check(value, base)), (panel, "read_image", short), (parity, "read_image", short),
        (panel, "panel_record", lambda: {"ids": ids}), (panel, "panel_rows", lambda: rows), (panel, "PANEL_FILE", folder / "panel.json"),
        (parity, "development_rows", lambda stored: rows), (parity, "low_quality_image", panel.low_quality_image),
        (parity.verdict, "__defaults__", (limit,)),
        (parity, "UNDERSTANDING_TENSORS", len(paths.phase1("loader").understanding_names(paths.phase1("loader").CheckpointTensors(base)))),
    ]  # fmt: skip
    before = [(owner, name, getattr(owner, name)) for owner, name, _ in changes]
    for owner, name, value in changes:
        setattr(owner, name, value)
    try:
        yield folder, rows
    finally:
        for owner, name, value in before:
            setattr(owner, name, value)


def test_the_panel_program_runs_continues_and_refuses_other_code():
    with on_the_miniature() as (folder, rows):
        args = types.SimpleNamespace(device="cpu", output=folder / "out")
        panel.run(args)
        for name in ("panel.json", "run.json", "memory.json", "words.csv", "summary.md", "summary.json", "raw/r0.json", "raw/r1.json"):
            assert (args.output / name).stat().st_size, name
        first = (args.output / "raw/r0.json").read_bytes()
        (args.output / "raw/r1.json").rename(folder / "r1.json")
        panel.run(args)
        assert (args.output / "raw/r0.json").read_bytes() == first and (args.output / "raw/r1.json").exists()
        panel.five_views(args)
        assert json.loads((args.output / "five_views/summary.json").read_text())["windows"]["readings"] == 8
        loading.identity = lambda: identity_now(2)  # put back by on_the_miniature
        raises(lambda: panel.run(args), "other code")


def test_newer_scoring_code_may_summarize_and_newer_reading_code_may_not():
    digest = paths.phase1("shared").file_sha256
    with on_the_miniature() as (folder, rows):
        args = types.SimpleNamespace(device="cpu", output=folder / "out")
        panel.run(args)
        before = {file: file.read_bytes() for file in args.output.rglob("*") if file.is_file()}
        first = json.loads((args.output / "summary.json").read_text())
        saved = json.loads((args.output / "run.json").read_text())

        def read_by(old, new, **files):
            """The records as if a tree with another panel.py (and other digests) had read them."""
            tree = Path(tempfile.mkdtemp(prefix="old_tree_", dir=folder))
            file = tree / "scripts/phase2/reader/panel.py"
            file.parent.mkdir(parents=True)
            text = (paths.HERE / "panel.py").read_text()
            assert old in text
            file.write_text(text.replace(old, new))
            identity = {**saved["identity"], "tree": str(tree)}
            identity["reader_files"] = {**identity["reader_files"], "panel.py": digest(file), **files}
            (args.output / "run.json").write_text(json.dumps({**saved, "identity": identity}))
            return file

        args.summary = folder / "again"
        file = read_by("## Cost", "## Costs", **{"scoring.py": "0" * 64})
        panel.summarize(args)
        second = json.loads((args.summary / "summary.json").read_text())
        assert second["code"]["read_by"]["reader_files"]["scoring.py"] == "0" * 64
        assert second["code"]["summarized_by"]["reader_files"]["panel.py"] == digest(paths.HERE / "panel.py")
        assert {k: v for k, v in first.items() if k != "code"} == {k: v for k, v in second.items() if k != "code"}
        assert "counting predictions that are empty under the rule as wrong" in (args.summary / "summary.md").read_text()
        assert "leaving out predictions" in second["spotting"]["conventions"]["string"]
        assert all(file.read_bytes() == data for file, data in before.items() if file.name != "run.json")

        args.summary = folder / "refused"
        file.write_text(file.read_text() + "\n")
        raises(lambda: panel.summarize(args), "not the file that read")
        read_by('"max_new_tokens": 64}', '"max_new_tokens": 65}')
        raises(lambda: panel.summarize(args), "panel.py: CROP")
        read_by(".round().clamp(0, 255)", ".clamp(0, 255)")
        raises(lambda: panel.summarize(args), "panel.py: word_images")
        read_by("## Cost", "## Costs", **{"reading.py": "0" * 64})
        raises(lambda: panel.summarize(args), "reader_files")
        assert not args.summary.exists()


def test_the_parity_program_passes_on_equal_and_fails_on_other_readings():
    with on_the_miniature() as (folder, rows):
        stored = [{"id": row["id"], **parity.read_image(reader(), panel.low_quality_image(row), reader_scale=2)} for row in rows]
        before, arguments = parity.stored_readings, sys.argv
        parity.stored_readings = lambda: stored
        try:
            sys.argv = ["parity.py", "--device", "cpu", "--output", str(folder / "good")]
            assert parity.main() == 0
            result = json.loads((folder / "good/parity.json").read_text())
            assert result["verdict"]["equal"] == 2 and result["images"][0]["first_position"]["stored_token_is_the_top"]
            assert parity.main() == 0  # finished: not read again
            stored[1]["token_ids"][1] += 1
            sys.argv[-1] = str(folder / "bad")
            assert parity.main() == 1
            assert json.loads((folder / "bad/parity.json").read_text())["verdict"]["differing"] == ["r1"]
        finally:
            parity.stored_readings, sys.argv = before, arguments
