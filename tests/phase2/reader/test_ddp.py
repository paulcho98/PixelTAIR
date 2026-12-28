"""Training with several processes, layers trained in full, loss weights, other examples, launchers (CPU, miniature model)."""

import functools
import itertools
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import abstention
import data as stream_data
import forward
import gradient_check
import labels
import lora
import miniature
import paths
import ranks
import reading
import torch
import train
from safetensors import safe_open
from test_trainer import ANSWER, PLAIN, folder, in_float32, items_for, lines, picture, raises, small_config, small_data, small_panel

HERE = Path(__file__).resolve().parent
FIRST_RUN_TREE = Path("/storage/pixeltair_phase2_reader/trees/reader_tree_smoke_r1")
LAUNCH = Path("/work/pixeltair_runs/phase2/launch")
CHECKPOINTED = {"answer_head": True, "checkpointing": True}
VISION = ["vision_model.*"]
FULL = {f"vision_model.embeddings.{layer}.full_{part}"
        for layer in ("patch_embedding", "dense_embedding") for part in ("weight", "bias")}  # fmt: skip


@functools.lru_cache(maxsize=1)
def crops():
    return small_data(21).dataset.directory.parent


def crop_data():
    digest = stream_data.ids_sha256(["sa_99_crop_0"])
    return stream_data.ReaderData(crops(), paths.DEGRADATION, crops() / "exclude.txt", digest, train.SEED)


def start(output, processes=1, tree=paths.TREE, **case):
    """Runs a case of ddp_case.py and returns the finished program."""
    case = {"tree": str(tree), "model": str(miniature.checkpoint()), "data": str(crops()), "output": str(output), **case}
    name = folder("case") / "case.json"
    name.write_text(json.dumps(case))
    command = [sys.executable, str(HERE / "ddp_case.py"), str(name)]
    if processes > 1:
        command[1:1] = ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={processes}"]
    environment = {**os.environ, "OMP_NUM_THREADS": "2", "GLOO_SOCKET_IFNAME": "lo", "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run(command, env=environment, capture_output=True, text=True, timeout=900)


def run(output, processes=1, **case):
    done = start(output, processes, **case)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-6000:]
    return output


def config(**more):
    return small_config(accumulation=4, loader={"workers": 1}, **more)


def rows(output):
    return [row for row in lines(output) if "loss" in row]


def adapter_file(path):
    with safe_open(str(path), framework="pt") as handle:
        return {name: handle.get_tensor(name) for name in handle.keys()}, handle.metadata()


def names(place):
    return {str(path.relative_to(place)) for path in place.rglob("*") if path.is_file()}


def final(output, rank=0):
    return torch.load(output / f"final_of_rank_{rank}.pt")


@functools.lru_cache(maxsize=None)
def whole(processes, full=False):
    """The uninterrupted run of 6 updates of 4."""
    more = {"trained_in_full": VISION, "full_lr_multiplier": 0.5} if full else {}
    return run(folder(f"whole_{processes}"), processes, do="train", config=config(**more), panel=True)


def test_one_process_is_the_first_runs_trainer():
    """The new code on one process against the frozen tree of the first run: the same tensors and numbers, bit for bit."""
    old = run(folder("old"), tree=FIRST_RUN_TREE, do="train", config=config(), panel=True)
    new = whole(1)
    assert names(old) == names(new) and "checkpoints/step-00006/state.pt" in names(new), names(new)
    for step in ("step-00003", "step-00006"):
        a, b = old / "checkpoints" / step, new / "checkpoints" / step
        (values, about), (others, about_other) = (adapter_file(place / "adapter.safetensors") for place in (a, b))
        assert about == about_other and values.keys() == others.keys()  # their order in the file is random
        assert all(torch.equal(value, others[name]) for name, value in values.items())
        first, second = (torch.load(place / "state.pt", weights_only=False) for place in (a, b))
        assert first.keys() == second.keys() and (first["step"], first["k"]) == (second["step"], second["k"])
        assert first["optimizer"]["param_groups"] == second["optimizer"]["param_groups"]
        for one, two in zip(first["optimizer"]["state"].values(), second["optimizer"]["state"].values(), strict=True):
            assert one.keys() == two.keys() and all(torch.equal(one[key], two[key]) for key in one)
        # The global random states are not compared: no trainer seeds them, two runs of the old one differ, nothing uses them.
        assert first["random"].keys() == second["random"].keys()
        one, two = (json.loads((place / "checkpoint.json").read_text()) for place in (a, b))
        assert one.keys() == two.keys() and one["config_sha256"] == two["config_sha256"]
        one, two = (json.loads((place / f"validation/{step}/validation.json").read_text()) for place in (old, new))
        for value in (one, two):
            value["frozen_parameters"].pop("seconds")
        assert one == two and "failed" not in json.dumps(one)
    for name in ("baseline.json", "reader_trainable_parameters.json"):
        assert (old / name).read_bytes() == (new / name).read_bytes(), name
    timed = ("seconds", "seconds_waiting", "validation/seconds")
    one, two = ([{k: v for k, v in row.items() if k not in timed} for row in lines(place)] for place in (old, new))
    assert one == two and len(one) == 8 and [list(row) for row in lines(old)] == [list(row) for row in lines(new)]


def largest(one, two):
    assert one.keys() == two.keys()
    return max(float((one[name] - two[name]).norm() / two[name].norm()) for name in two)


def test_gradient_of_two_processes_is_that_of_one():
    """gradient_check.py's own functions: 16 examples as 2 x 8 and 1 x 16, the second update of the stream."""
    for full in ([], VISION):
        output = folder("gradient")
        for processes in (1, 2):
            run(output, processes, do="gradient", number=2, full=full)
        (one, single), (two, first), (_, second) = (
            torch.load(output / f"gradient_{n}.pt", weights_only=False) for n in ("1_0", "2_0", "2_1"))  # fmt: skip
        assert [k for k, _ in one["examples"]] == list(range(16, 32)) and one["examples"] == two["examples"]
        assert all(torch.equal(first[key], second[key]) for key in first)
        found = gradient_check.difference(two, one, first, single)
        print(f"  2 x 8 against 1 x 16, trained in full {full}: { {k: v for k, v in found.items() if 'tensor' in k or k in ('loss', 'gradient_norm')} }")
        assert found["loss"] == 0 and found["gradient_norm"] < 1e-6 and found["largest_tensor"] < 1e-5, found
        assert found["same_answer_tokens"] and not found["tensors_without_gradient"], found
        assert FULL <= single.keys() if full else not FULL & single.keys()
        # The bars notice what must not happen, e.g. a mean of the ranks instead of the sum.
        half = {key: value / 2 for key, value in single.items()}
        assert gradient_check.difference(two, one, half, single)["largest_tensor"] > gradient_check.BARS["largest_tensor"]


def test_two_processes_train_like_one():
    for full in (False, True):
        one, two = (whole(1, True), whole(2, True)) if full else (whole(1), whole(2))
        assert all(torch.equal(final(two, 0)[name], final(two, 1)[name]) for name in final(two))
        kept = ("step", "k", "answer_tokens", "longest_answer", "token_accuracy", "tokens_transcript", "learning_rate")
        assert [[row[key] for key in kept] for row in rows(one)] == [[row[key] for key in kept] for row in rows(two)]
        for a, b in zip(rows(one), rows(two), strict=True):
            assert abs(a["loss"] - b["loss"]) < 1e-5
            assert abs(a["gradient_norm"] - b["gradient_norm"]) < 1e-3 * a["gradient_norm"]
            assert len(b["seconds_before_the_exchange_per_rank"]) == 2
        print(f"  weights after 6 updates, 2 processes against 1: {largest(final(two), final(one)):.2g} relative")
        assert largest(final(two), final(one)) < 1e-3
        # Only rank 0 wrote: one line per update and per validation, one start, the same files as with one process.
        assert [row["step"] for row in rows(two)] == [1, 2, 3, 4, 5, 6]
        assert sum("validation/loss" in row for row in lines(two)) == 2
        text = (two / "train.log").read_text()
        assert text.count("hash of") == 1 and text.count("finished at step 6") == 1 and "rank 1" not in text
        assert names(two) - names(one) == {"final_of_rank_1.pt"} and names(one) <= names(two)
        for step in ("step-00003", "step-00006"):
            result = json.loads((two / f"validation/{step}/validation.json").read_text())
            assert result["retention_adapter_off"]["passed"] and result["frozen_parameters"]["passed"]


def test_resume_with_the_same_and_another_number_of_processes():
    more = {"trained_in_full": VISION, "full_lr_multiplier": 0.5}
    parts = folder("parts")
    run(parts, 2, do="train", config=config(stop_after=4, **more))
    run(parts, 2, do="train", config=config(**more), resume=True)
    assert all(torch.equal(final(parts)[name], value) for name, value in final(whole(2, True)).items())
    kept = ("step", "k", "loss", "gradient_norm", "learning_rate", "answer_tokens")
    assert [[r[key] for key in kept] for r in rows(parts)] == [[r[key] for key in kept] for r in rows(whole(2, True))]
    for before, after in ((2, 1), (1, 2)):
        mixed = folder("mixed")
        run(mixed, before, do="train", config=config(stop_after=4))
        run(mixed, after, do="train", config=config(), resume=True)
        assert [(r["step"], r["k"], r["answer_tokens"]) for r in rows(mixed)] == [
            (r["step"], r["k"], r["answer_tokens"]) for r in rows(whole(1))]  # fmt: skip
        assert largest(final(mixed), final(whole(1))) < 1e-3


def test_the_whole_program_with_two_processes():
    """train.main under torchrun, with stand-ins for the model, the data folder and the panel: start, resume, refusal."""
    output = folder("main") / "run"
    arguments = ["--output", str(output), "--budget", "4", "--checkpoint-steps", "2", "3", "--panel-images", "1",
                 "--run-name", "a_run", "--unfreeze-modules", *VISION, "--unfreeze-lr-multiplier", "0.5"]  # fmt: skip
    run(output, 2, do="main", arguments=[*arguments, "--device", "cpu", "--limit-updates", "2"])
    run(output, 2, do="main", arguments=[*arguments, "--device", "cpu", "--limit-updates", "3", "--resume"])
    found = rows(output)
    assert [(row["step"], row["k"]) for row in found] == [(1, 16), (2, 32), (3, 48)]
    settings = train.yaml.safe_load((output / "reader_config.yaml").read_text())
    assert settings["world_size"] == 2 and settings["trained_in_full"] == VISION and settings["run"] == "a_run"
    about = lora.read_description(output / "checkpoints/step-00003/adapter.safetensors")
    assert about["run"] == "a_run" and len(about["trained_in_full"]) == 2
    assert sorted(path.name for path in (output / "validation").iterdir()) == ["step-00002", "step-00003"]
    text = (output / "train.log").read_text()
    assert text.count("2 processes") == 2 and "RESUMED from step-00002" in text
    done = start(output, 2, do="main", arguments=[*arguments, "--device", "cpu", "--resume", "--loss-weights", "transcript=2"])
    assert done.returncode != 0 and "Not the settings" in done.stderr and "loss_weights" in done.stderr
    done = start(output, 2, do="main", arguments=[*arguments, "--device", "cpu"])
    assert done.returncode != 0 and "exists: name a new folder" in done.stderr
    done = start(output, 3, do="main", arguments=[*arguments, "--device", "cpu", "--resume"])
    assert done.returncode != 0 and "cannot be shared by 3 processes" in done.stderr


def test_the_whole_program_on_stored_inputs_with_two_panels():
    output = folder("main_stored") / "run"
    arguments = ["--output", str(output), "--device", "cpu", "--budget", "4", "--updates", "300", "--checkpoint-steps", "1",
                 "--panel-images", "1", "--stored-input", "low_quality", "--stored-targets", "all_words", "--stored-set", "s",
                 "--stored-panel", "harsh", "--loss-weights", "transcript=4", "--limit-updates", "1"]  # fmt: skip
    done = start(output, 2, do="main", arguments=[*arguments, "--second-stored-panel", "harsh"])
    assert done.returncode != 0 and "names another set" in done.stderr
    run(output, 2, do="main", arguments=[*arguments, "--second-stored-panel", "mild"])
    settings = train.yaml.safe_load((output / "reader_config.yaml").read_text())
    assert settings["stored"]["panel"] == "harsh" and settings["stored"]["second_panel"] == "mild"
    first, second = [row for row in lines(output) if any(key.endswith("/seconds") for key in row)]
    assert (first["validation/readable_words_all"], second["validation_second/readable_words_all"]) == (0, 1)
    (row,) = rows(output)
    assert sum(row[f"tokens_{name}"] for name in (*forward.KINDS, "decision")) == row["answer_tokens"]


def test_a_failure_of_one_rank_ends_all():
    output, began = folder("broken"), time.perf_counter()
    done = start(output, 2, do="train", config=config(), break_rank=1)
    assert done.returncode != 0 and time.perf_counter() - began < 300
    assert "NotFinite: The loss of presentation 1 " in done.stderr, done.stderr[-3000:]
    assert not (output / "checkpoints").exists() and not (output / "metrics.jsonl").exists()


class Numbers:
    """Stands for the examples: the item says only which one it is."""

    def presentation(self, k):
        return {"k": k}


def test_shares_are_the_stream():
    for world, first, updates, workers in ((2, 0, 40, 3), (4, 7, 25, 2), (8, 1, 5, 0), (16, 3, 4, 0), (1, 5, 6, 2)):
        begin, stop = 16 * first, 16 * (first + updates)
        shares = [[item["k"] for item in train.presentations(Numbers(), begin, stop, workers, rank=r, world=world)]
                  for r in range(world)]  # fmt: skip
        assert all(k % world == r for r, share in enumerate(shares) for k in share)
        assert sorted(itertools.chain(*shares)) == list(range(begin, stop))
        each = 16 // world
        for update in range(updates):  # the same 16 in every update
            found = sorted(k for share in shares for k in share[update * each : (update + 1) * each])
            assert found == list(range(begin + 16 * update, begin + 16 * (update + 1)))
    raises(lambda: train.presentations(Numbers(), 1, 17, 0, rank=0, world=2), "whole shares")
    data = crop_data()  # the real stream: a rank's items are those of the one-process run, image included
    for item in train.presentations(data, 16, 32, 2, rank=1, world=2):
        wanted = data.presentation(item["k"])
        assert item["image"].tobytes() == wanted["image"].tobytes() and item["answer"] == wanted["answer"]


# ---------------------------------------------------------------- layers trained in full, loss weights


def adapted(full=(), precise=True):
    reader = miniature.reader()
    if precise:
        in_float32(reader)
    lora.inject(reader.model, 5, rank=4, alpha=8, full=full)
    return reader


def draw_b(reader):
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, value in lora.adapter_state(reader.model).items():
            if name.endswith("lora_B"):
                value.normal_(std=0.05, generator=generator)


def test_full_copies_start_as_the_model_and_switch_off():
    image, plain, reader = picture(4), adapted(precise=False), adapted(VISION, precise=False)

    def logits(value):
        example = forward.encode(value, image, ANSWER)  # with gradients on: the features are computed again
        return forward.answer_loss(value, example)[1]["recorded_logits"]

    before, tokens = logits(plain), reading.read_image(plain, image, max_new_tokens=5)["token_ids"]
    assert logits(reader) == before
    state, common = lora.adapter_state(reader.model), lora.adapter_state(plain.model)
    assert state.keys() - common.keys() == FULL
    assert all(torch.equal(state[key], value) for key, value in common.items())  # the same draws as without
    assert all(value.dtype == torch.float32 for value in state.values())
    frozen = lora.frozen_hashes(reader.model)
    assert frozen == lora.frozen_hashes(plain.model)
    with torch.no_grad():
        for key in FULL:
            state[key].add_(torch.randn(state[key].shape, generator=torch.Generator().manual_seed(1)))
    assert logits(reader) != before
    with lora.disabled(reader.model):
        assert logits(reader) == before
        assert reading.read_image(reader, image, max_new_tokens=5)["token_ids"] == tokens
    assert lora.frozen_hashes(reader.model) == frozen
    with torch.no_grad():  # then the features are those of the reading itself
        quiet = logits(reader)
    assert quiet == logits(reader)
    place = folder("full") / "a.safetensors"
    lora.save(place, reader.model)
    other = miniature.reader()
    lora.load(place, other.model)
    assert logits(other) == quiet and len(lora.read_description(place)["trained_in_full"]) == 2
    raises(lambda: lora.load(place, plain.model), "trained in full")
    assert "trained_in_full" not in lora.description(plain.model)


def test_gradients_with_and_without_checkpointing():
    """The two agree; every trained tensor gets a gradient, no frozen one does."""
    for full in ((), VISION):
        reader, results = adapted(full), []
        draw_b(reader)
        for memory in (PLAIN, CHECKPOINTED):
            for value in reader.model.parameters():
                value.grad = None
            forward.answer_loss(reader, forward.encode(reader, picture(2), ANSWER), **memory)[0].backward()
            results.append({key: value.grad.clone() for key, value in lora.adapter_state(reader.model).items()})
        for key, value in results[1].items():
            assert value.isfinite().all() and value.any(), key
            assert (value - results[0][key]).abs().max() <= 1e-5 * results[0][key].abs().max(), key
        trained = {id(value) for value in lora.adapter_state(reader.model).values()}
        for value in reader.model.parameters():
            assert (id(value) in trained) == value.requires_grad and (value.requires_grad or value.grad is None)
        assert (FULL <= results[0].keys()) == bool(full)


def test_vision_gradient_is_the_slope_of_the_loss():
    reader = adapted(VISION)
    vision = reader.model.vision_model.embeddings
    for layer in (vision.patch_embedding, vision.dense_embedding):  # no rounding: a slope can be measured
        layer.weight.data, layer.bias.data = layer.weight.data.float(), layer.bias.data.float()
    vision.patch_embedding.register_forward_pre_hook(lambda module, inputs: (inputs[0].float(),))
    # The features are written into bfloat16 embeddings; the token embedding is made float32 for the same reason.
    reader.model.language_model.model.embed_tokens.float()
    for layer in (vision.patch_embedding, vision.dense_embedding):
        parameter = layer.full_weight

        def loss():
            return forward.answer_loss(reader, forward.encode(reader, picture(2), ANSWER))[0]

        parameter.grad = None
        loss().backward()
        gradient = parameter.grad.clone()
        direction, values, start_value = gradient / gradient.norm(), [], parameter.detach().clone()
        size = 1e-3 * float(start_value.norm())
        for sign in (1, -1):
            with torch.no_grad():
                parameter.copy_(start_value + sign * size * direction)
            values.append(float(loss().detach()))
        with torch.no_grad():
            parameter.copy_(start_value)
        slope, wanted = (values[0] - values[1]) / (2 * size), float(gradient.norm())
        assert abs(slope - wanted) < 0.05 * wanted, (slope, wanted)


def test_updates_move_every_trained_tensor_and_nothing_else():
    reader = adapted(VISION, precise=False)
    frozen, state = lora.frozen_hashes(reader.model), lora.adapter_state(reader.model)
    before = {name: value.detach().clone() for name, value in state.items()}
    optimizer = train.make_optimizer(lora.optimizer_groups(reader.model, 0.1))
    losses = [train.update(reader, optimizer, list(state.values()), items_for([ANSWER]), 1e-3, 1.0, CHECKPOINTED)["loss"]
              for _ in range(4)]  # fmt: skip
    assert losses[-1] < losses[0] and lora.frozen_hashes(reader.model) == frozen
    assert not [name for name, value in state.items() if torch.equal(value, before[name])]
    assert [group["lr"] for group in optimizer.param_groups] == [1e-3, 1e-4]
    record = lora.trainable_parameters(reader.model, optimizer, "x")
    assert len(record["trained_in_full"]) == 2 and record["adapter_tensors"] == 42 + 4
    assert set(record["optimizer_groups"][1]["tensors"]) == FULL
    plain = lora.optimizer_groups(adapted().model)
    assert isinstance(plain, list) and all(isinstance(value, torch.nn.Parameter) for value in plain)


def test_patterns_that_are_refused():
    for pattern, text in (("nothing.*", "No layer"), ("*.q_proj", "has an adapter"),
                          ("language_model.model.norm", "only linear"),
                          ("fm_modules.*patch_embedding", "no layer of the understanding")):  # fmt: skip
        raises(lambda: lora.inject(miniature.reader().model, 1, full=[pattern]), text)


def test_decision_tokens():
    """With the real tokenizer: the token of the opening quote, for plain, empty, signed and escaped texts."""
    tokenizer = miniature.reader().tokenizer
    texts = ["OPEN", "", "$5", '"x"', "(a", "é", "", '"bbox_2d": [1, 2, 3, 4], "text_content": ""', "\\", ""]
    answer = labels.serialize([{"box": [1, 2, 3, 4 + i], "text": text} for i, text in enumerate(texts)])
    ids, kinds = forward.answer_tokens(tokenizer, answer)
    found = forward.decision_tokens(tokenizer, answer)
    assert [empty for _, empty in found] == [not text for text in texts]
    pieces = [tokenizer.decode([ids[place]]) for place, _ in found]
    print("  decision tokens:", list(zip(texts, pieces)))
    assert pieces[0] == ' "' and pieces[1] == ' ""},\n' and pieces[-1] == ' ""}\n', pieces
    before = [tokenizer.decode(ids[place - 3 : place]) for place, _ in found]
    assert set(before) == {before[0]} and before[0].endswith('content":')  # the same tokens lead to every decision
    assert all(kinds[place] == "syntax" for (place, empty), text in zip(found, texts) if empty or text == "OPEN")
    assert forward.decision_tokens(tokenizer, "[]") == []


ABSTAINING = labels.serialize([{"box": [10, 20, 300, 48], "text": "HOTEL"}, {"box": [7, 500, 100, 540], "text": ""}])


def test_loss_weights():
    reader = adapted()
    example = forward.encode(reader, picture(0), ABSTAINING)  # the first of items_for
    plain, parts = forward.answer_loss(reader, example, **PLAIN)
    ones, _ = forward.answer_loss(reader, example, **PLAIN, weights=train.loss_weights([]) or
                                  dict.fromkeys((*forward.KINDS, "decision"), 1.0))  # fmt: skip
    assert abs(float(plain.detach()) - float(ones.detach())) < 1e-6
    weights = {"syntax": 0.5, "coordinate": 1.0, "transcript": 3.0, "decision": 7.0}
    weighted, same = forward.answer_loss(reader, example, **PLAIN, weights=weights)
    decided = sum(loss for loss, _, _ in parts["decisions"])
    total = sum(weights[kind] * parts["loss_sum"][kind] for kind in forward.KINDS) + (7.0 - 0.5) * decided
    count = sum(weights[kind] * parts["count"][kind] for kind in forward.KINDS) + (7.0 - 0.5) * 2
    assert abs(float(weighted.detach()) - total / count) < 1e-5 and len(parts["decisions"]) == 2
    # What is logged is not weighted; the four classes divide the answer, without weights there are the first run's three.
    assert same["decisions"] == parts["decisions"] and parts["loss_sum"].keys() == set(forward.KINDS)
    assert same["count"] == {**parts["count"], "syntax": parts["count"]["syntax"] - 2, "decision": 2}
    assert abs(same["loss_sum"]["decision"] - decided) < 1e-9 and same["loss_sum"]["transcript"] == parts["loss_sum"]["transcript"]
    assert abs(sum(same["loss_sum"].values()) - sum(parts["loss_sum"].values())) < 1e-6
    assert train.loss_weights([]) is None and train.loss_weights(["transcript=1"]) is None
    assert train.loss_weights(["transcript=4"]) == {"syntax": 1.0, "coordinate": 1.0, "transcript": 4.0, "decision": 1.0}
    for wrong in ("text=2", "transcript=-1", "transcript=nan", "syntax=0", "syntax"):
        raises(lambda: train.loss_weights([wrong]), "")
    parameters, both = list(lora.adapter_state(reader.model).values()), []
    for memory in (PLAIN, {**PLAIN, "weights": weights}):
        both.append(train.update(reader, train.make_optimizer(parameters), parameters, items_for([ABSTAINING, "[]"]),
                                 0.0, 1.0, memory))  # fmt: skip
    assert abs(both[1]["loss_unweighted"] - both[0]["loss"]) < 1e-6 and abs(both[1]["loss"] - both[0]["loss"]) > 1e-3
    assert all(both[0][f"loss_{kind}"] == both[1][f"loss_{kind}"] for kind in ("coordinate", "transcript"))
    assert both[1]["tokens_syntax"] == both[0]["tokens_syntax"] - 2
    assert sum(both[1][f"tokens_{name}"] for name in (*forward.KINDS, "decision")) == both[1]["answer_tokens"]
    assert [both[1][f"tokens_decision{end}"] for end in ("", "_abstain", "_write")] == [2, 1, 1]
    assert abs(both[1]["loss_decision"] - decided / 2) < 1e-6 and not any("decision" in key for key in both[0])


def test_a_sign_that_shares_the_decision_token():
    """"$200": its first token ` "$` is a decision and no transcript, in the weight and in the numbers."""
    reader = adapted()
    boxes = [[10, 20, 300, 48], [7, 500, 100, 540], [7, 600, 100, 640]]
    answer = labels.serialize([{"box": box, "text": text} for box, text in zip(boxes, ("$200", "", "HOTEL"))])
    example = forward.encode(reader, picture(1), answer)
    place = example.decisions[0][0]
    assert example.token_ids[place] == 5201 and example.kinds[place] == "transcript"
    assert [empty for _, empty in example.decisions] == [False, True, False]
    classes = forward.token_classes(example)
    assert [i for i, name in enumerate(classes) if name == "decision"] == [i for i, _ in example.decisions]
    assert all(a == b for i, (a, b) in enumerate(zip(classes, example.kinds)) if classes[i] != "decision")
    weights = {"syntax": 1.0, "coordinate": 1.0, "decision": 1.0, "transcript": 4.0}
    plain, before = forward.answer_loss(reader, example, **PLAIN)
    weighted, parts = forward.answer_loss(reader, example, **PLAIN, weights=weights)
    each = [weights[name] for name in classes]
    assert each[place] == 1.0
    with torch.no_grad():
        seen = {}
        handle = reader.model.language_model.lm_head.register_forward_hook(lambda m, i, o: seen.update(logits=o))
        forward.answer_loss(reader, example, answer_head=True, checkpointing=False)
        handle.remove()
        table = torch.log_softmax(seen["logits"][0].float(), 1)
        losses = [-float(table[i, token]) for i, token in enumerate(example.token_ids)]
    assert abs(float(weighted.detach()) - sum(w * v for w, v in zip(each, losses)) / sum(each)) < 1e-5
    assert sum(parts["count"].values()) == parts["tokens"] == len(classes) and parts["count"]["decision"] == 3
    assert parts["count"]["transcript"] == before["count"]["transcript"] - 1
    assert parts["count"]["syntax"] == before["count"]["syntax"] - 2
    for name, value in parts["loss_sum"].items():
        assert abs(value - sum(v for v, k in zip(losses, classes) if k == name)) < 1e-4, name


# ---------------------------------------------------------------- reader version 2


def raw(entries):
    """A raw reading that answers [(box in thousandths, text)]."""
    prefix = paths.phase1("protocol").PROMPT["answer_prefix"]
    return {"finished": True, "answer": prefix + labels.serialize([{"box": box, "text": text} for box, text in entries])}


def test_abstention_numbers_by_hand():
    def word(text, box):
        x0, y0, x1, y1 = (0.512 * value for value in box)
        top = [[x0 + (x1 - x0) * i / 7, y0] for i in range(8)]
        return {"text": text, "polygon": top + [[x, y1] for x, _ in reversed(top)]}

    large, small, faint, other = [100, 100, 400, 200], [100, 300, 200, 330], [500, 300, 600, 330], [500, 500, 900, 600]
    rows_ = [{"id": "a", "instances": [word("BIG", large), word("tiny", small), word("faint", faint)]},
             {"id": "b", "instances": [word("MORE", other)]}, {"id": "c", "instances": [word("CUT", large)]}]  # fmt: skip
    readable = {"a": [True, True, False], "b": [True], "c": [True]}
    records = {
        "a": raw([(large, "BIG"), (small, ""), (faint, ""), ([10, 900, 100, 930], ""), ([700, 700, 900, 800], "GHOST")]),
        "b": raw([(other, "")]),
        "c": {"finished": False, "answer": ""},
    }
    scores = train.scoring.score(rows_, {name: reading.prediction(name, record) for name, record in records.items()})
    found = abstention.numbers(rows_, records, scores, readable)
    wanted = {"boxes_answered": (6, 3), "boxes_located": (4, 2), "written_predictions": (2, 0), "written_precision": (0.5, 0),
              "recall": (0.2, 0), "readable_words": (4, 1), "recall_readable": (0.25, 0), "abstentions": (4, 3),
              "abstentions_on_readable": (2, 1), "abstentions_on_unreadable": (1, 1), "abstentions_on_no_word": (1, 1)}  # fmt: skip
    for name, (every, below) in wanted.items():
        assert (found[f"{name}_all"], found[f"{name}_below_32"]) == (every, below), (name, found)
    detected = scores["localized"]["all"]["matched"]
    assert detected == 1  # what the first run's "regions matched" makes of the same answers


def test_a_run_of_version_two():
    """The loop with abstaining targets and a panel with readability labels, by two processes and the one-process path."""

    class Stored(type(crop_data())):
        """Stands for v2_data.StoredData: every second crop's word is not readable."""

        def presentation(self, k):
            item = super().presentation(k)
            empty = int(item["id"].split("_")[1]) % 2
            records = [{**record, "text": "" if empty else record["text"]} for record in item["records"]]
            return {**item, "answer": labels.serialize(records), "records": records}

    data = crop_data()
    data.__class__ = Stored
    plain = small_panel()
    panel = types.SimpleNamespace(rows=plain.rows, images=plain.images, readable={"a": [False]},
                                  targets=[types.SimpleNamespace(answer=ABSTAINING, quarantine=None)])  # fmt: skip
    settings = small_config(updates=3, stored={"input": "low_quality"}, loader={"workers": 0},
                            loss_weights=train.loss_weights(["transcript=4"]))  # fmt: skip
    output = folder("version_two")
    train.train(miniature.reader(), data, panel, settings, output, train.Log(output))
    # A second panel: its own folder and names; what the first panel gives and the training stay the same.
    twice = folder("two_panels")
    other = types.SimpleNamespace(**{**vars(panel), "images": [picture(11)], "readable": {"a": [True]}})
    train.train(miniature.reader(), data, panel, settings, twice, train.Log(twice), second_panel=other)
    assert all(torch.equal(value, adapter_file(twice / "checkpoints/step-00003/adapter.safetensors")[0][name]) for name, value
               in adapter_file(output / "checkpoints/step-00003/adapter.safetensors")[0].items())  # fmt: skip
    first, second = [row for row in lines(twice) if any(key.endswith("/seconds") for key in row)]
    (alone,) = [row for row in lines(output) if "validation/seconds" in row]
    assert {k: v for k, v in first.items() if k != "validation/seconds"} == {
        k: v for k, v in alone.items() if k != "validation/seconds"}  # fmt: skip
    assert {key.replace("validation_second/", "validation/") for key in second} == set(first) and second["step"] == 3
    assert second["validation_second/readable_words_all"] == 1 and first["validation/readable_words_all"] == 0
    # An interruption between the two: only the missing one is made again.
    (twice / "validation_second/step-00003/validation.json").rename(twice / "aside.json")
    train.train(miniature.reader(), data, panel, settings, twice, train.Log(twice), resume=True, second_panel=other)
    assert (twice / "validation_second/step-00003/validation.json").is_file()
    assert sum("validation/seconds" in row for row in lines(twice)) == 1
    assert all(row["tokens_decision"] == row["tokens_decision_abstain"] + row["tokens_decision_write"] == 2 for row in rows(output))
    (numbers,) = [row for row in lines(output) if "validation/seconds" in row]
    assert "validation/loss" not in numbers and numbers["validation/loss_own_targets"] > 0
    assert numbers["validation/readable_words_all"] == 0 and "validation/boxes_located_below_32" in numbers
    assert "validation/localized_official_recall_all" in numbers


def test_the_stored_data_fits_the_hook():
    """v2_data's classes take the arguments that train.main gives them, and the trainer's shares work on them."""
    import inspect

    import v2_data

    inspect.signature(v2_data.StoredData).bind("low_quality", "abstain_unreadable", train.SEED, Path("x"))
    inspect.signature(v2_data.DevelopmentPanel).bind("low_quality", "abstain_unreadable", 4, Path("x"))
    trial = paths.OUTPUT / "v2/trial_400"
    if not (trial / "set.json").is_file():
        print("  no trial set: only the signatures were looked at")
        return
    data = v2_data.StoredData("low_quality", "all_words", train.SEED, trial)
    shares = [list(train.presentations(data, 16, 32, 2, rank=rank, world=2)) for rank in (0, 1)]
    assert sorted(item["k"] for share in shares for item in share) == list(range(16, 32))
    assert all(item["image"].size == (512, 512) and data.presentation(item["k"])["answer"] == item["answer"]
               for share in shares for item in share)  # fmt: skip


def test_settings():
    """The settings of a run without any of the new switches have the names and values of the first run's."""
    first = train.yaml.safe_load(
        Path("/storage/pixeltair_phase2_reader/runs/native_reader_lq_lora/reader_config.yaml").read_text()
    )
    plain = dict(device="cuda:0", limit_updates=None, budget=768, max_answer_tokens=None, no_checkpointing=False,
                 run_name=train.NAME, unfreeze_modules=[], unfreeze_lr_multiplier=1.0, loss_weights=None,
                 checkpoint_steps=train.CHECKPOINTS, rolling_every=train.ROLLING_EVERY, panel_images=None,
                 stored_input=None, updates=train.UPDATES)  # fmt: skip
    split, base = first["data"]["split"], first["hashes"]["base_model"]
    plainly = lambda *a: json.loads(json.dumps(train.make_config(*a)))  # noqa: E731
    changed = train.differences(train.comparable(first), train.comparable(plainly(types.SimpleNamespace(**plain), split, base)))
    assert changed and all(name.startswith("hashes.code.") for name in changed), changed
    more = {**plain, "unfreeze_modules": VISION, "panel_images": 4, "updates": 3000, "stored_input": "preview",
            "stored_targets": "abstain_unreadable", "stored_set": Path("x"), "stored_panel": Path("y"), "second_stored_panel": Path("z")}
    new = plainly(types.SimpleNamespace(**more), split, base, 2)
    assert new["trained_in_full"] == VISION and new["world_size"] == 2 and "train_data" not in new["data"]
    assert new["schedule"]["total"] == new["updates"] == 3000 and new["loss_weights"]["decision"] == 1
    assert "world_size" not in train.comparable(new)


def test_start_without_torchrun():
    assert "WORLD_SIZE" not in os.environ and ranks.start("cuda:3") == (ranks.ALONE, "cuda:3")
    os.environ["WORLD_SIZE"] = "2"
    try:
        raises(lambda: ranks.start("cuda:0"), "one card per process", SystemExit)
    finally:
        del os.environ["WORLD_SIZE"]


# ---------------------------------------------------------------- launchers, with stand-ins for nvidia-smi and python


def launch(script, *arguments, used=3, process="", guard="4,5", tree=None, free=None, existing=(), **more):
    """(output, the commands that the stand-in for python was given)."""
    place = folder("launch")
    programs, output = place / "bin", place / "out"
    programs.mkdir(), output.mkdir()
    (programs / "nvidia-smi").write_text(
        f'#!/bin/bash\ncase "$*" in *query-gpu*) echo "GPU-of-card-$2, {used}";; *) echo "{process}";; esac\n')
    (programs / "python").write_text(f'#!/bin/bash\necho "$CUDA_VISIBLE_DEVICES|$TMPDIR|$*" >> {place}/calls\nexit $CODE\n')
    if free is not None:
        (programs / "df").write_text(f"#!/bin/bash\necho Avail; echo {free}\n")
    (place / "run_guarded.sh").write_text('#!/bin/bash\nshift 2\n"$@"\necho "code $?"\n')
    for file in [*programs.iterdir(), place / "run_guarded.sh"]:
        file.chmod(0o755)
    if tree is None:
        tree = place / "tree"
        tree.mkdir()
        (tree / "FROZEN_INFO.txt").write_text("kind=test\n")
    for name in existing:
        (output / name).mkdir(parents=True)
        (output / name / "reader_config.yaml").write_text("")
    environment = {**os.environ, "PATH": f"{programs}:{os.environ['PATH']}", "TREE": str(tree), "CODE": "0",
                   "READER_DDP_PY": str(programs / "python"), "READER_DDP_OUTPUT": str(output), **more}  # fmt: skip
    command = [str(LAUNCH / script), *arguments]
    if guard:
        command = [str(place / "run_guarded.sh"), guard, "a_name", *command]
    done = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=60)
    calls = (place / "calls").read_text().splitlines() if (place / "calls").exists() else []
    return done.stdout + done.stderr, calls


def test_launchers():
    text, calls = launch("reader_train_ddp.sh", "4,5", "new_run", "--loss-weights", "transcript=2")
    assert "READER_TRAIN_EXIT 0\ncode 0" in text and len(calls) == 1, text
    cards, temporary, command = calls[0].split("|")
    assert cards == "GPU-of-card-4,GPU-of-card-5" and temporary.startswith("/storage/")
    assert "--nproc_per_node=2" in command and command.endswith("--run-name new_run --loss-weights transcript=2")
    text, _ = launch("reader_train_ddp.sh", "4,5", "new_run", CODE="7")
    assert "READER_TRAIN_EXIT 7\ncode 7" in text
    text, calls = launch("reader_train_ddp.sh", "4,5", "old", "--resume", existing=["runs/old"])
    assert "READER_TRAIN_EXIT 0" in text and calls[0].endswith("--resume")
    text, calls = launch("reader_smoke_ddp.sh", "4,5", "s1", "--unfreeze-modules", "vision_model.*")
    assert "READER_SMOKE_EXIT 0" in text and len(calls) == 5 and calls[-1].endswith("--limit-updates 25 --resume"), text
    assert "--compare" in calls[2] and "nproc" not in calls[1] and all("vision_model.*" in calls[i] for i in (0, 1, 3, 4))
    text, calls = launch("reader_smoke_ddp.sh", "4,5", "s1", CODE="1")
    assert "READER_SMOKE_EXIT 1" in text and len(calls) == 1
    text, calls = launch("reader_smoke_ddp.sh", "4,5", "s1", TRAIN_ARGUMENTS="--updates 3000 --loss-weights transcript=4")
    assert ["--updates 3000 --loss-weights transcript=4" in call for call in calls] == [False, False, False, True, True]
    refused = [
        (dict(used=500), ("4,5", "x"), "in use"), (dict(process="123"), ("4,5", "x"), "has a process"),
        (dict(guard="4"), ("4,5", "x"), "under run_guarded.sh"), (dict(guard=None), ("4,5", "x"), "under run_guarded.sh"),
        (dict(guard="3,4"), ("3,4", "x"), "not for this launcher"), (dict(guard="4,4"), ("4,4", "x"), "named twice"),
        (dict(guard="4,5,6"), ("4,5,6", "x"), "cannot be shared"), (dict(guard="4;5"), ("4;5", "x"), "not a list"),
        (dict(free=59), ("4,5", "x"), "60 needed"), (dict(tree=paths.TREE), ("4,5", "x"), "frozen tree"),
        (dict(), ("4,5", "a/b"), "not a run name"), (dict(), ("4,5",), "not a run name"),
        (dict(), ("4,5", "native_reader_lq_lora", "--resume"), "first run"),
        (dict(), ("4,5", "x", "--resume"), "no run to resume"), (dict(existing=["runs/x"]), ("4,5", "x"), "exists"),
    ]  # fmt: skip
    for settings, arguments, reason in refused:
        text, calls = launch("reader_train_ddp.sh", *arguments, **settings)
        assert reason in text and "READER_TRAIN_EXIT 1" in text and not calls, (settings, arguments, text)
