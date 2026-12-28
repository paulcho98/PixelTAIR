"""forward.py, lora.py, train.py on the miniature random model (CPU, float32 where exactness is tested)."""

import contextlib
import copy
import functools
import importlib.util
import itertools
import json
import sys
import tempfile
import types
from pathlib import Path

import data as stream_data
import forward
import labels
import lora
import miniature
import numpy as np
import paths
import reading
import torch
import train
from PIL import Image

ANSWER = '```json\n[\n\t{"bbox_2d": [10, 20, 300, 48], "text_content": "Café \\"5\\""},\n' \
         '\t{"bbox_2d": [7, 500, 1000, 640], "text_content": "42"}\n]\n```'  # fmt: skip
PLAIN = {"answer_head": False, "checkpointing": False}


def raises(function, text, kind=Exception):
    try:
        function()
    except kind as error:
        assert text in str(error), error
    else:
        raise AssertionError(f"Expected an error: {text}")


def folder(name):
    return Path(tempfile.mkdtemp(prefix=f"trainer_{name}_"))


def in_float32(reader):
    language = reader.model.language_model
    language.model.layers.float()
    language.model.norm.float()
    language.lm_head.float()
    return reader


def picture(seed):
    small = np.random.default_rng(seed).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((512, 512))


def adapted_reader(precise=True, random_b=True):
    reader = miniature.reader()
    if precise:
        in_float32(reader)
    lora.inject(reader.model, 5, rank=4, alpha=8)
    if random_b:
        generator = torch.Generator().manual_seed(3)
        with torch.no_grad():
            for name, value in lora.adapter_state(reader.model).items():
                if name.endswith("lora_B"):
                    value.normal_(std=0.05, generator=generator)
    return reader


def gradients(reader):
    return {name: value.grad.clone() for name, value in lora.adapter_state(reader.model).items()}


def clear(reader):
    for value in lora.adapter_state(reader.model).values():
        value.grad = None


@functools.lru_cache(maxsize=1)
def grounded():
    """The reviewed two-pass reference, ../../scripts/phase2/grounded_kv/reading.py."""
    spec = importlib.util.spec_from_file_location("grounded_reading", paths.TREE / "scripts/phase2/grounded_kv/reading.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["grounded_reading"] = module
    spec.loader.exec_module(module)
    return module


def test_answer_tokens():
    tokenizer = miniature.reader().tokenizer
    ids, kinds = forward.answer_tokens(tokenizer, ANSWER)
    assert tokenizer.decode(ids) == ANSWER
    pieces = [(tokenizer.convert_ids_to_tokens(i), kind) for i, kind in zip(ids, kinds)]
    digits = "".join(piece for piece, kind in pieces if kind == "coordinate")
    assert digits == "10203004875001000640", pieces
    texts = "".join(piece for piece, kind in pieces if kind == "transcript")
    assert "Caf" in texts and "42" in texts and "bbox" not in texts and "text" not in texts, texts
    assert forward.answer_tokens(tokenizer, "[]") == ([1294], ["syntax"])
    raises(lambda: forward.answer_tokens(tokenizer, '[{"text_content": "a", "bbox_2d": [1, 2, 3, 4]}]'), "format")
    # The text of a target that looks like an entry stays one transcript.
    trick = labels.serialize([{"box": [1, 2, 3, 4], "text": '"bbox_2d": [5, 6, 7, 8], "text_content": "x"'}])
    kinds = forward.answer_tokens(tokenizer, trick)[1]
    assert kinds.count("coordinate") == 4


def test_loss_by_hand():
    """The logits of position P - 1 + j against answer token j, from the upstream model's own forward."""
    reader = adapted_reader()
    example = forward.encode(reader, picture(0), ANSWER)
    prompt, count = example.prompt_tokens, len(example.token_ids)
    assert prompt == 1112 and example.token_ids[-1] == 151645 and example.kinds[-1] == "syntax"
    loss, parts = forward.answer_loss(reader, example, **PLAIN)
    seen = {}
    handle = reader.model.language_model.lm_head.register_forward_hook(lambda m, i, o: seen.update(logits=o))
    forward.answer_loss(reader, example, **PLAIN)
    handle.remove()
    assert seen["logits"].shape[1] == prompt + count
    by_hand = [
        -torch.log_softmax(seen["logits"][0, prompt - 1 + j].float(), 0)[token].item()
        for j, token in enumerate(example.token_ids)
    ]
    assert abs(sum(by_hand) / count - float(loss)) < 1e-5
    for kind in forward.KINDS:
        wanted = sum(v for v, k in zip(by_hand, example.kinds) if k == kind)
        assert abs(parts["loss_sum"][kind] - wanted) < 1e-3
    assert sum(parts["count"].values()) == count == parts["tokens"]
    # Only those positions carry loss: its gradient with respect to all logits.
    logits = seen["logits"].detach().requires_grad_()
    handle = reader.model.language_model.lm_head.register_forward_hook(lambda m, i, o: logits)
    forward.answer_loss(reader, example, **PLAIN)[0].backward()
    handle.remove()
    used = logits.grad[0].abs().sum(1).nonzero()[:, 0].tolist()
    assert used == list(range(prompt - 1, prompt - 1 + count))


def test_training_forward_is_the_two_pass_reference():
    protocol = paths.phase1("protocol")
    for adapters in (False, True):
        reader = adapted_reader() if adapters else in_float32(miniature.reader())
        for seed, answer in ((0, ANSWER), (1, "[]")):
            example = forward.encode(reader, picture(seed), answer)
            with torch.no_grad():
                parts = forward.answer_loss(reader, example)[1]
            forced = grounded().teacher_forced(reader.native, picture(seed), example.token_ids, protocol)
            assert forced.predicted == parts["predicted"]
            for mine, reference in ((parts["recorded_logits"], forced.recorded_logits),
                                    (parts["highest_logits"], forced.highest_logits)):  # fmt: skip
                largest = max(abs(a - b) for a, b in zip(mine, reference))
                assert largest < 1e-5 * max(1, max(map(abs, reference))), largest


def test_wrong_mask_or_indexes_are_seen():
    """The comparison above notices a causal image and a shifted index."""
    reader = in_float32(miniature.reader())
    example = forward.encode(reader, picture(0), ANSWER)
    with torch.no_grad():
        right = forward.answer_loss(reader, example)[1]["recorded_logits"]
        original = forward.native.create_block_causal_mask
        forward.native.create_block_causal_mask = lambda index: original(torch.arange(len(index)))
        try:
            causal = forward.answer_loss(reader, example)[1]["recorded_logits"]
        finally:
            forward.native.create_block_causal_mask = original
        shifted = copy.copy(example)
        shifted.indexes = example.indexes.clone()
        shifted.indexes[1:] = 0
        flat = forward.answer_loss(reader, shifted)[1]["recorded_logits"]
    for wrong in (causal, flat):
        assert max(abs(a - b) for a, b in zip(right, wrong)) > 1e-3


def test_memory_helpers_change_nothing():
    reader = adapted_reader()
    example = forward.encode(reader, picture(2), ANSWER)
    results = {}
    # Rotary frequencies as load_model rounds them, outside the reading context: checkpointing must run again inside it.
    for _, module in paths.phase1("loader").rotary_modules(reader.model):
        module.inv_freq = module.inv_freq.to(torch.bfloat16)
    for head, layers in itertools.product((False, True), repeat=2):
        clear(reader)
        loss, _ = forward.answer_loss(reader, example, answer_head=head, checkpointing=layers)
        loss.backward()
        results[head, layers] = (float(loss.detach()), gradients(reader))
    plain, wanted = results[False, False]
    assert all(value.abs().max() > 0 for value in wanted.values())
    for loss, found in results.values():
        assert abs(loss - plain) < 1e-6
        for name, value in found.items():
            assert (value - wanted[name]).abs().max() <= 1e-5 * wanted[name].abs().max(), name
    assert not any("forward" in vars(layer) for layer in reader.model.language_model.model.layers)


def items_for(answers):
    return [{"k": i, "id": str(i), "image": picture(i), "answer": answer} for i, answer in enumerate(answers)]


def test_accumulation_is_the_mean_of_the_losses():
    reader = adapted_reader()
    long = labels.serialize([{"box": [1, 2, 3, 4 + i], "text": "W" * i} for i in range(1, 6)])
    items = items_for([ANSWER, "[]", long, "[]"] * 4)
    parameters = list(lora.adapter_state(reader.model).values())
    losses = [forward.answer_loss(reader, forward.encode(reader, i["image"], i["answer"]), **PLAIN)[0] for i in items]
    mean = torch.stack(losses).mean()
    wanted = torch.autograd.grad(mean, parameters)
    norm = float(torch.stack([value.norm() for value in wanted]).norm())
    optimizer = train.make_optimizer(parameters)
    metrics = train.update(reader, optimizer, parameters, items, 0.0, 1e9, {"answer_head": True, "checkpointing": True})
    assert len(items) == train.ACCUMULATION and abs(metrics["loss"] - float(mean)) < 1e-5
    assert abs(metrics["gradient_norm"] - norm) < 1e-4 * norm
    for value, reference in zip(parameters, wanted):
        assert (value.grad - reference).abs().max() <= 1e-4 * reference.abs().max()
    # Clipping scales all of it.
    train.update(reader, optimizer, parameters, items, 0.0, norm / 2, PLAIN)
    clipped = float(torch.stack([value.grad.norm() for value in parameters]).norm())
    assert abs(clipped - norm / 2) < 1e-3 * norm


def test_targets():
    model = miniature.reader().model
    names = {name for name, _ in model.named_modules()}
    assert any("_mot_gen" in name for name in names) and any(name.startswith("vision_model.") for name in names)
    before = {name: value.data_ptr() for name, value in model.named_parameters()}
    targets = lora.inject(model, 1)
    assert len(targets) == 3 * 7 and not any("_mot_gen" in name or "vision" in name for name in targets)
    trainable = {name for name, value in model.named_parameters() if value.requires_grad}
    assert trainable == {f"{name}.{part}" for name in targets for part in ("lora_A", "lora_B")}
    after = {name: value for name, value in model.named_parameters() if name not in trainable}
    assert after.keys() == before.keys() and all(before[n] == v.data_ptr() for n, v in after.items())
    assert all(value.dtype == torch.float32 for value in lora.adapter_state(model).values())
    assert {value.dtype for value in after.values()} == {torch.bfloat16}
    parameters = list(lora.adapter_state(model).values())
    record = lora.trainable_parameters(model, train.make_optimizer(parameters), "x")
    assert record["targets"] == targets and record["adapter_tensors"] == record["adapter_storages"] == 42
    assert record["optimizer_groups"][0]["weight_decay"] == 0.01 and json.dumps(record)
    raises(lambda: lora.trainable_parameters(model, train.make_optimizer(parameters[1:]), "x"), "not the same set")
    raises(lambda: lora.inject(model, 1), "already")
    stray = miniature.reader().model
    stray.language_model.model.layers[1].mlp.up_proj = torch.nn.Identity()
    raises(lambda: lora.inject(stray, 1), "not the target list")


def test_layer_is_the_formula_and_peft():
    from peft import LoraConfig, inject_adapter_in_model

    torch.manual_seed(0)
    base = torch.nn.Linear(24, 40, bias=False).to(torch.bfloat16)
    layer = lora.LoraLinear(base, 4, 8, torch.Generator().manual_seed(1))
    x = torch.randn(2, 7, 24).to(torch.bfloat16)
    assert torch.equal(layer(x), base(x)) and layer(x).dtype == torch.bfloat16  # B is zero
    layer.lora_B.data.normal_()
    a, b = layer.lora_A.detach(), layer.lora_B.detach()
    wanted = (base(x).float() + 2.0 * x.float() @ a.T @ b.T).to(torch.bfloat16)
    assert torch.allclose(layer(x).float(), wanted.float(), rtol=1e-2) and not torch.equal(layer(x), base(x))
    other = torch.nn.Sequential(base)
    inject_adapter_in_model(LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["0"]), other)
    other[0].lora_A.default.weight = torch.nn.Parameter(a.clone())
    other[0].lora_B.default.weight = torch.nn.Parameter(b.clone())
    assert torch.equal(other(x), layer(x))


def test_adapter_off_is_the_model_before():
    reader = miniature.reader()
    image = picture(4)
    read = lambda: reading.read_image(reader, image, max_new_tokens=6)["token_ids"]  # noqa: E731
    tokens = read()

    def logits():
        with torch.no_grad():
            parts = forward.answer_loss(reader, forward.encode(reader, image, ANSWER))[1]
        return parts["recorded_logits"], parts["highest_logits"]

    before = logits()
    hashes = lora.frozen_hashes(reader.model) if lora.adapted(reader.model) else None
    assert hashes is None
    lora.inject(reader.model, 5)
    assert logits() == before and read() == tokens  # B is zero
    with torch.no_grad():
        for name, value in lora.adapter_state(reader.model).items():
            value.normal_(std=0.1)
    on = logits()
    assert on != before
    with lora.disabled(reader.model):
        assert logits() == before and read() == tokens
    assert logits() == on
    assert all(value.requires_grad for value in lora.adapter_state(reader.model).values())


def test_save_and_load():
    reader, place = adapted_reader(precise=False), folder("save")
    example = forward.encode(reader, picture(1), ANSWER)

    def logits(value):
        with torch.no_grad():
            return forward.answer_loss(value, example)[1]["recorded_logits"]

    lora.save(place / "a.safetensors", reader.model, step=7)
    other = miniature.reader()
    before = logits(other)
    assert lora.load(place / "a.safetensors", other.model)["step"] == 7  # injects by itself
    assert logits(other) == logits(reader) != before
    assert set(lora.frozen_hashes(other.model)) == {n for n, _ in miniature.reader().model.named_parameters()}
    lora.load(place / "a.safetensors", other.model)
    wrong = miniature.reader()
    lora.inject(wrong.model, 1, rank=2, alpha=4)
    raises(lambda: lora.load(place / "a.safetensors", wrong.model), "rank")
    short = miniature.reader()
    del short.model.language_model.model.layers[2]
    raises(lambda: lora.load(place / "a.safetensors", short.model), "another list")
    # A changed base parameter is noticed.
    hashes = lora.frozen_hashes(other.model)
    other.model.language_model.model.norm.weight.data[3] += 1
    now = lora.frozen_hashes(other.model)
    assert [name for name in now if now[name] != hashes[name]] == ["language_model.model.norm.weight"]


def test_read_train_read_train():
    """Readings run under inference mode; nothing that they leave behind breaks a training step."""
    reader = miniature.reader()
    embeddings = reader.model.vision_model.embeddings
    embeddings.cos_cached_x = None  # made again inside the first reading, as without load_reader's care
    image = picture(6)
    lora.inject(reader.model, 2, rank=4, alpha=4)
    parameters = list(lora.adapter_state(reader.model).values())
    optimizer = train.make_optimizer(parameters)
    memory = {"answer_head": True, "checkpointing": True}
    item = {"k": 0, "id": "a", "image": image, "answer": ANSWER}
    losses, readings = [], []
    for _ in range(3):
        readings.append(reading.read_image(reader, image, max_new_tokens=4)["token_ids"])
        for options in (memory, PLAIN):
            losses.append(train.update(reader, optimizer, parameters, [item], 1e-2, 1.0, options)["loss"])
    assert all(a > b for a, b in zip(losses, losses[1:])) and losses[-1] < losses[0] - 0.1, losses
    assert not reader.model.training and [len(tokens) for tokens in readings] == [4, 4, 4]


def test_gradients_reach_every_adapter_through_the_prompt():
    """Also the last answer token's loss alone sends gradients through prompt positions, in every layer."""
    reader = adapted_reader()
    example = forward.encode(reader, picture(3), ANSWER)
    reached = {}
    handles = []
    for number, layer in enumerate(reader.model.language_model.model.layers):
        handles.append(layer.self_attn.v_proj.register_full_backward_hook(
            lambda m, i, o, number=number: reached.update({number: o[0][0].abs().sum(1)})))  # fmt: skip
    forward.answer_loss(reader, example, **PLAIN)[0].backward()
    for handle in handles:
        handle.remove()
    image = (example.indexes[1] > 0).nonzero()[:, 0]
    assert len(image) == 992 and set(reached) == {0, 1, 2}
    for value in reached.values():
        assert (value[image] > 0).float().mean() > 0.95 and value[example.prompt_tokens - 1] > 0
    assert all(value.isfinite().all() and value.abs().max() > 0 for value in gradients(reader).values())


def test_image_changes_the_loss():
    reader = adapted_reader()
    losses = [float(forward.answer_loss(reader, forward.encode(reader, image, ANSWER))[0].detach())
              for image in (picture(1), picture(2), Image.new("RGB", (512, 512), (128, 128, 128)))]  # fmt: skip
    assert len({round(value, 5) for value in losses}) == 3


def test_schedule():
    values = [train.schedule(n) for n in (0, 100, 200, 2600, 5000)]
    assert np.allclose(values, [0, 0.5, 1, 0.55, 0.1], atol=1e-12), values
    assert np.isclose(train.OPTIMIZER["lr"] * train.schedule(1), 2.5e-7, atol=0)
    assert all(train.schedule(n) >= train.schedule(n + 1) for n in range(200, 5000))


# ---------------------------------------------------------------- the loop on miniature data


def small_data(count=7):
    """A ReaderData over drawn crops, with the real stream and labels."""
    place = folder("data")
    (place / "images").mkdir()
    records = {}
    for i in range(count):
        name = f"sa_{i}_crop_0"
        picture(100 + i).save(place / "images" / f"{name}.jpg")
        x, y = 20.0 + 10 * i, 40.0
        top = [[x + 20 * j, y] for j in range(8)]
        polygon = top + [[a, y + 50.0] for a, _ in reversed(top)]
        records[name] = {"0": {"text_instances": [{"text": f"W{i}", "polygon": polygon, "bbox": [0, 0, 1, 1]}]}}
    records["sa_99_crop_0"] = records["sa_0_crop_0"]
    (place / "restoration_dataset.json").write_text(json.dumps(records))
    (place / "exclude.txt").write_text("sa_99_crop_0\n")
    digest = stream_data.ids_sha256(["sa_99_crop_0"])
    return stream_data.ReaderData(place, paths.DEGRADATION, place / "exclude.txt", digest, train.SEED)


def small_config(**more):
    config = {
        "seed": train.SEED, "device": "cpu", "stop_after": None, "adapter": {"rank": 4, "alpha": 4},
        "optimizer": train.OPTIMIZER, "schedule": {**train.SCHEDULE, "warmup": 2, "total": 6}, "clip": 1.0,
        "accumulation": 2, "updates": 6, "checkpoint_steps": [3, 6], "rolling_every": 2, "budget": 4,
        "memory": {"answer_head": True, "checkpointing": True}, "loader": {"workers": 2},
        "hashes": {"base_model": "miniature"},
    }  # fmt: skip
    return {**config, **more}


def small_panel(broken=False):
    x = [[30.0 + 20 * j, 60.0] for j in range(8)]
    polygon = x + [[a, 110.0] for a, _ in reversed(x)]
    row = {"id": "a", "instances": [{"text": "OPEN", "polygon": polygon}]}
    target = labels.target(row["instances"])
    return types.SimpleNamespace(rows=[row], images=[None if broken else picture(9)], targets=[target])


def lines(output):
    return [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]


def test_resume_continues_the_same_run():
    data = small_data()
    whole, parts = folder("whole"), folder("parts")
    quiet = lambda place: train.Log(place)  # noqa: E731
    one = miniature.reader()
    train.train(one, data, small_panel(), small_config(), whole, quiet(whole))
    two = miniature.reader()
    train.train(two, data, None, small_config(stop_after=4), parts, quiet(parts))
    assert sorted(p.name for p in (parts / "checkpoints").iterdir()) == ["step-00003", "step-00004"]
    three = miniature.reader()
    train.train(three, data, None, small_config(), parts, quiet(parts), resume=True)
    first, second = lora.adapter_state(one.model), lora.adapter_state(three.model)
    assert all(torch.equal(first[name], second[name]) for name in first)
    assert any(value.abs().max() > 0 for name, value in first.items() if name.endswith("lora_B"))
    kept = ("step", "k", "loss", "gradient_norm", "learning_rate", "answer_tokens")
    rows = [{key: row[key] for key in kept} for row in lines(whole) if "loss" in row]
    again = [{key: row[key] for key in kept} for row in lines(parts) if "loss" in row]
    assert rows == again and [row["step"] for row in rows] == [1, 2, 3, 4, 5, 6] and rows[-1]["k"] == 12
    assert [row for row in lines(parts) if "resumed_from" in row][0]["resumed_from"] == 4
    assert rows[1]["learning_rate"] == 5e-5 and abs(rows[-1]["learning_rate"] - 5e-6) < 1e-12
    # Validation of the first run: steps 3 and 6.
    for step in (3, 6):
        result = json.loads((whole / f"validation/step-0000{step}/validation.json").read_text())
        assert result["retention_adapter_off"]["passed"] and result["frozen_parameters"]["passed"], result
        assert result["teacher_forced_loss"]["images"] == 1
        assert result["free_decoding"].get("complete"), result["free_decoding"]
    found = [row for row in lines(whole) if "validation/loss" in row]
    assert len(found) == 2 and "validation/localized_official_recall_below_32" in found[0]
    # The saved adapter is the trained one; a run that is complete does nothing more.
    four = miniature.reader()
    train.train(four, data, None, small_config(), parts, quiet(parts), resume=True)
    assert all(torch.equal(first[name], value) for name, value in lora.adapter_state(four.model).items())
    assert (parts / "reader_trainable_parameters.json").is_file() and (parts / "baseline.json").is_file()


def test_rolling_and_damaged_checkpoints():
    data, place = small_data(), folder("rolling")
    log = train.Log(place)
    train.train(miniature.reader(), data, None, small_config(checkpoint_steps=[2, 6], stop_after=5), place, log)
    names = lambda: sorted(p.name for p in (place / "checkpoints").iterdir())  # noqa: E731
    assert names() == ["step-00002", "step-00005"]  # rolling-00004 was removed by step 5
    with open(place / "checkpoints/step-00005/state.pt", "ab") as handle:
        handle.write(b"x")
    found, record = train.newest_checkpoint(place, log)
    assert found.name == "step-00002" and record["k"] == 4 and any(n.startswith("damaged-step-00005") for n in names())
    (place / "checkpoints/.step-00006.partial").mkdir()  # an interrupted save is no checkpoint
    assert train.newest_checkpoint(place, log)[0].name == "step-00002"
    train.train(miniature.reader(), data, None, small_config(checkpoint_steps=[2, 6]), place, log, resume=True)
    assert "step-00006" in names() and not any(n.startswith((".", "rolling")) for n in names())


def test_validation_failure_does_not_stop_training():
    data, place = small_data(), folder("broken")
    train.train(miniature.reader(), data, small_panel(broken=True), small_config(updates=3), place, train.Log(place))
    result = json.loads((place / "validation/step-00003/validation.json").read_text())
    assert "failed" in result["teacher_forced_loss"] and "failed" in result["free_decoding"]
    assert result["retention_adapter_off"]["passed"]
    assert "training goes on" in (place / "train.log").read_text()


def test_not_finite_stops():
    reader = adapted_reader()
    parameters = list(lora.adapter_state(reader.model).values())
    optimizer = train.make_optimizer(parameters)
    before = [value.detach().clone() for value in parameters]
    items = items_for([ANSWER, "[]"])
    original = forward.answer_loss

    @contextlib.contextmanager
    def changed(function):
        forward.answer_loss = function
        try:
            yield
        finally:
            forward.answer_loss = original

    def scaled(factor):
        def run(*args, **kwargs):
            loss, parts = original(*args, **kwargs)
            return loss * factor, parts

        return run

    with changed(scaled(float("nan"))):
        raises(lambda: train.update(reader, optimizer, parameters, items, 1.0, 1.0, PLAIN), "loss", train.NotFinite)
    handle = parameters[0].register_hook(lambda value: value * float("inf"))
    raises(lambda: train.update(reader, optimizer, parameters, items, 1.0, 1.0, PLAIN), "norm", train.NotFinite)
    handle.remove()
    assert all(torch.equal(a, b) for a, b in zip(before, parameters))


def test_whole_crops_are_left_out():
    data = small_data()
    tokenizer = miniature.reader().tokenizer
    lengths = {name: len(forward.answer_tokens(tokenizer, data.presentation(k)["answer"])[0]) + 1
               for k, name in ((k, data.presentation(k)["id"]) for k in range(7))}  # fmt: skip
    limit = sorted(lengths.values())[3]
    long = train.exclude_long(data, tokenizer, limit)
    assert long == {name: value for name, value in lengths.items() if value > limit}
    assert {data.presentation(k)["id"] for k in range(20)} == set(data.kept_ids) == lengths.keys() - long.keys()


def test_overfit_selection_and_config():
    data = small_data(9)
    items = train.overfit_items(data)
    assert [item["id"] for item in items] == data.kept_ids[:8]
    first = train.overfit_items(data)[0]
    assert np.array_equal(np.asarray(first["image"]), np.asarray(items[0]["image"]))
    raises(lambda: train.overfit_items(data, {**train.OVERFIT, "short_side": 60}), "Only 0")
    old = {"a": {"b": 1, "c": [1]}, "device": "x"}
    assert train.differences(old, {"a": {"b": 2, "c": [1]}, "device": "x"}) == ["a.b"]
    assert train.comparable(old) == {"a": old["a"]}


def test_all_gpu_checks_run_on_the_miniature():
    """Every check of checks.py runs through without an exception; whether a random model passes is another matter."""
    import checks
    import panel
    import parity

    data, output = small_data(9), folder("checks")
    reader, updates = in_float32(miniature.reader()), train.OVERFIT["updates"]  # float32: far faster on a CPU
    tokenizer = reader.tokenizer
    lengths = sorted(((len(forward.answer_tokens(tokenizer, train.fixed_item(data, i)["answer"])[0]) + 1, i)
                      for i in data.kept), reverse=True)  # fmt: skip
    longest = [{"id": data.dataset.ids[i], "tokens": n, "instances": 1} for n, i in lengths]
    audit = {"decoding_budget": {"budget": 4},
             "training": {"target_tokens_end_of_turn_included": {"longest": longest}}}  # fmt: skip
    ids = forward.answer_tokens(tokenizer, ANSWER)[0] + [151645]
    picture(3).resize((128, 128)).save(output / "small.png")
    row = {"id": "a", "lq": str(output / "small.png"), "hq": "", "instances": small_panel().rows[0]["instances"]}
    replaced = {
        (parity, "stored_readings"): lambda: [{"id": "a", "finished": True, "token_ids": ids}],
        (parity, "development_rows"): lambda stored: [row],
        (parity, "low_quality_image"): lambda row: picture(3),
        (panel, "panel_rows"): lambda: [row],
        (checks.loading, "check_loaded"): lambda reader: {"passed": True},
    }
    before = {key: getattr(*key) for key in replaced}
    try:
        train.OVERFIT["updates"] = 6
        for (owner, name), value in replaced.items():
            setattr(owner, name, value)
        own = checks.Checks(reader, data, audit, output, train.Log(output))
        checks.run(own, [*checks.BEFORE, *checks.AFTER], {"base_model_sha256": "x"})
    finally:
        train.OVERFIT["updates"] = updates
        for (owner, name), value in before.items():
            setattr(owner, name, value)
    result = json.loads((output / "reader_smoke_report.json").read_text())
    broken = {name: value["traceback"] for name, value in result["checks"].items() if "traceback" in value}
    assert not broken, broken
    assert set(result["states"].values()) <= {"PASS", "FAIL"} and len(result["checks"]) == 8
    for name in ("identity_at_the_start", "validation"):
        assert result["states"][name] == "PASS", result["checks"][name]
    updates = result["checks"]["updates_and_time"]
    assert updates["gradients_finite_and_nonzero"] and updates["frozen_parameters_unchanged"], updates
    assert not updates["adapter_tensors_that_did_not_move"] and updates["zero_gradients_per_update"] == [21, 0, 0]
    reload = result["checks"]["overfit_and_reload"]["reload"]
    assert reload["same_tokens_after_reload"] and reload["adapter_off_is_the_baseline"], reload
    assert "NOT RUN" not in (output / "reader_smoke_report.md").read_text()


def test_evaluate():
    import evaluate

    rows = [{"id": name, "instances": small_panel().rows[0]["instances"]} for name in ("a", "b", "c")]
    assert evaluate.chosen_rows(rows, limit=2) == rows[:2] and evaluate.chosen_rows(rows) == rows
    assert evaluate.chosen_rows(rows, ["c", "a"]) == [rows[2], rows[0]]
    raises(lambda: evaluate.chosen_rows(rows, ["x"]), "ids", SystemExit)
    raises(lambda: evaluate.chosen_rows(rows, ["a", "a"]), "ids", SystemExit)
    output = folder("evaluate")
    _, scores = evaluate.evaluate(miniature.reader(), rows[:2], [picture(1), picture(2)], 3, output)
    assert [json.loads(line)["id"] for line in (output / "raw.jsonl").open()] == ["a", "b"]
    assert scores["images"] == 2 and json.loads((output / "scores.json").read_text())["images"] == 2
    raises(lambda: train.prepare_output(output, False), "belong below", SystemExit)
    raises(lambda: train.prepare_output(paths.OUTPUT / "x/none", True), "no run", SystemExit)


def test_panel_image_without_target():
    """A phrase annotation: no teacher-forced loss, everything else goes on."""
    phrase = json.loads(json.dumps(small_panel().rows[0]))
    phrase["id"], phrase["instances"][0]["text"] = "b", "Hotel Red"
    plain = small_panel()
    panel = types.SimpleNamespace(rows=[*plain.rows, phrase], images=[picture(1), picture(2)],
                                  targets=[labels.target(train.as_instances(row)) for row in (*plain.rows, phrase)])  # fmt: skip
    result = train.panel_loss(miniature.reader(), panel, PLAIN)
    assert result["images"] == 1 and result["images_without_target"] == 1 and set(result["per_image"]) == {"a"}
