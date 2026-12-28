import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import arms
import frozen
import injection
import numpy as np
import reading
import rotary
import run_arms
import torch
from arms import BLANK, CORRECT, GROUNDED, TEXT_ONLY, WRONG
from helpers import Forced, changed, files, in_float32, new_folder, prober, raises, shared_prober
from spans import RULES

from scalesr.models import backbone
from scalesr.models import text as text_module

# tests/pixeltair has a module of the same name.
spec = importlib.util.spec_from_file_location("grounded_checks", frozen.HERE / "checks.py")
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)


def error(a, b):
    return float(checks.relative(a, b).max())


def test_modules_come_from_this_tree():
    modules = frozen.phase1()
    frozen.check_tree()
    assert all(Path(m.__file__).parent == frozen.READER_CODE for m in modules.values())
    assert not any("ScaleSR-p1" in entry for entry in sys.path)
    assert set(frozen.phase1_files()) == {str(frozen.READER_CODE / f"{n}.py") for n in modules}
    assert frozen.check_restoration_code()
    assert frozen.frozen_inputs()["weights"]["path"].endswith("bind_ocr_loss/weights/ema-step-5000.safetensors")


def compare_with_generate(own, name, limit, **options):
    """Forced in one pass against generate, which feeds the same tokens one by one."""
    record = own.records[name]
    process = Forced(record["token_ids"])
    slow, layers = reading.generated_with_cache(
        own.reader, own.recorded_image(name), own.protocol, logits_processor=[process]
    )
    assert slow["token_ids"] == record["token_ids"]
    forced = reading.teacher_forced(
        own.reader, own.recorded_image(name), record["token_ids"], own.protocol, keep_prompt=True, **options
    )
    assert not reading.prompt_differences(forced.record, record)
    length, count = record["prompt_tokens"], len(record["token_ids"]) - 1
    errors = []
    for (key, value), (all_keys, all_values), own_key, own_value in zip(forced.prompt, layers, forced.keys, forced.values):
        assert all_keys.shape[1] == length + count and own_key.shape[1] == count + 1
        if not options:
            assert torch.equal(key, all_keys[:, :length]) and torch.equal(value, all_values[:, :length])
        errors += [error(own_key[:, :count], all_keys[:, length:]), error(own_value[:, :count], all_values[:, length:])]
    assert max(errors) < limit, f"not the keys and values of generate: {errors}"
    return forced, [int(scores.argmax()) for scores in process.seen]


def test_forced_pass_is_generate():
    own = in_float32(prober())
    for name in (files().first, files().second):
        forced, best = compare_with_generate(own, name, 1e-4)
        assert forced.predicted == best
        agreement = forced.agreement()
        assert agreement["positions"] == len(best)
        assert agreement["agree"] == sum(a == b for a, b in zip(best, own.records[name]["token_ids"]))
        assert agreement["agree_counting_ties"] >= agreement["agree"]
        assert forced.first_index == own.records[name]["prompt_tokens"] - 1024 + 1  # the image takes one index
    raises(lambda: compare_with_generate(own, name, 1e-4, shift=1), "not the keys", AssertionError)
    # A mask that hides the token itself, or shows the next one, is found too.
    mask = reading.forced_mask

    def ahead(prompt, count, device):
        value = mask(prompt, count, device)
        value[0, 0, 3, prompt + 4] = 0
        return value

    with changed(reading, "forced_mask", ahead):
        raises(lambda: compare_with_generate(own, name, 1e-4), "not the keys", AssertionError)
    assert "generate" not in vars(own.pipe.model.language_model)


def test_agreement_of_a_real_answer():
    """What the model says by itself is agreed with, in the working precision of the reader."""
    own = shared_prober()
    image = own.recorded_image(files().first)
    record = own.reader.read(image, **{**reading.decoding(own.protocol), "max_new_tokens": 12})
    found = reading.teacher_forced(own.reader, image, record["token_ids"], own.protocol).agreement()
    assert found["positions"] == 12 and found["agree_counting_ties"] >= 11, found
    wrong = [(token + 1) % 1000 for token in record["token_ids"]]
    assert reading.teacher_forced(own.reader, image, wrong, own.protocol).agreement()["agree"] < 6


def test_disagreements():
    """Every position that argmax does not give to the recorded token, with the logits that generate saw."""
    own, name = in_float32(prober()), files().first
    process, tokenizer = Forced(own.records[name]["token_ids"]), own.reader.tokenizer
    reading.generated_with_cache(own.reader, own.recorded_image(name), own.protocol, logits_processor=[process])
    forced = own.read(CORRECT, name)
    found, agreement = checks.disagreements(name, forced, tokenizer), forced.agreement()
    assert len(found) == agreement["positions"] - agreement["agree"] > 0
    for one in found:
        scores, (token, text), (best, _) = process.seen[one["position"]], one["recorded"], one["argmax"]
        assert token == own.records[name]["token_ids"][one["position"]] and text == tokenizer.decode([token])
        assert best == int(scores.argmax()) != token
        assert abs(one["margin"] - float(scores.max() - scores[token])) < 1e-3 and one["margin"] >= 0
        assert one["tie"] == (one["margin"] == 0)
    for value in (1.0, 1.99, 2.0, 21.5, 40.0, -3.0):
        step = checks.spacing(value)
        start = 2.0 ** np.floor(np.log2(abs(value)))
        near = torch.tensor([start, start + step, start + step / 4], dtype=torch.bfloat16)
        assert near[1] > near[0] and near[2] == near[0], value


def test_rule_of_u2():
    """99 % with ties and 98 % strict, on the correct image only and over the cases together."""

    def passed(strict, tied, other=0):
        agreement = {"positions": 500, "agree": strict, "agree_counting_ties": tied}
        gap = {"margin": 0.25, "bfloat16_spacing": 0.125, "highest_logit": 30.0, "tie": False}
        case = {check: {"ok": True} for check in ("U1_prompt", "U3_spans", "U4_rotary", "U5_injection")}
        case.update(U6_visibility={"ok": True}, arms_differ={"ok": True})
        case["U2_teacher_forcing"] = {arm: agreement for arm in GROUNDED}
        case["U2_teacher_forcing"] |= {BLANK: {**agreement, "agree": other, "agree_counting_ties": other}}
        case["U2_disagreements"] = {CORRECT: [gap, {**gap, "margin": 0.0, "tie": True}], BLANK: [gap], WRONG: []}
        result = checks.summarize({"a": case, "b": case}, 2, {})["U2_teacher_forcing"]
        found = result["all_cases_together"]
        assert found[CORRECT]["share"] == strict / 500 and found[CORRECT]["share_counting_ties"] == tied / 500
        assert found[CORRECT]["disagreements"]["count"] == 4 and found[CORRECT]["disagreements"]["ties"] == 2
        assert found[CORRECT]["disagreements"]["largest_margin_in_spacings"] == 2
        assert found[CORRECT]["disagreements"]["median_margin"] == 0.125
        assert found[WRONG]["disagreements"] == {"count": 0, "ties": 0}
        assert len(result["disagreements_on_the_correct_image"]) == 4
        assert not checks.summarize({"a": case}, 2, {})["U2_teacher_forcing"]["passed"], "a case is missing"
        return result["passed"]

    assert passed(490, 495) and passed(500, 500)
    assert not passed(489, 495) and not passed(490, 494)


def test_moving_keys():
    own = in_float32(prober())
    name = files().first
    forced, shifted = own.read(CORRECT, name), own.read(CORRECT, name, shift=100)
    count = forced.keys[0].shape[1]
    source = torch.arange(forced.first_index, forced.first_index + count)
    plain, moved = own.rotations.unrotated(forced.keys, source), own.rotations.unrotated(shifted.keys, source + 100)
    assert max(error(a, b) for a, b in zip(moved, plain)) < 2e-3
    assert max(error(a, b) for a, b in zip(shifted.values, forced.values)) < 2e-3
    assert min(error(rotary.temporal(a), rotary.temporal(b)) for a, b in zip(shifted.keys, forced.keys)) > 0.1
    # Against the definition: what the projections give before any rotation.
    layer = own.pipe.model.language_model.model.layers[0]
    ids = torch.tensor(own.records[name]["token_ids"])
    hidden = layer.input_layernorm(own.pipe.model.language_model.model.embed_tokens(ids))
    keys = layer.self_attn.k_proj(hidden).view(count, -1, layer.self_attn.head_dim)
    expected = layer.self_attn.k_norm(keys.chunk(2, -1)[0]).transpose(0, 1)
    assert error(plain[0], expected) < 1e-5
    # The spatial half is not touched, and the frequencies of the restoration path are back.
    target = torch.arange(count) + own.stock.attach
    result = own.rotations.move(forced.keys, source, target)
    half = result[0].shape[-1] // 2
    assert all(torch.equal(a[..., half:], b[..., half:]) for a, b in zip(result, forced.keys))
    assert layer.self_attn.rotary_emb.inv_freq.dtype == torch.bfloat16
    raises(lambda: own.rotations.move(forced.keys, source, target[1:]), "One source and one target")


def test_words_match_the_stock_encoding_in_layer_0():
    """Layer 0 sees the token alone: the moved keys must be those of encode_branches at attach, attach + 1, ..."""
    own = in_float32(prober())
    for name in (files().first, files().second):
        forced = own.read(CORRECT, name)
        cache = [(k.float(), v.float()) for k, v in backbone.prompt_prefix_cache(own.pipe.model, own.pipe.input_ids)]
        for rule in RULES:
            given = own.words(forced, name, rule)
            assert [len(ids) for ids in given.token_ids] == [len(w["spans"][rule]) for w in own.candidates[name]]
            stock = text_module.encode_branches(own.pipe.model, cache, own.stock.attach, given.token_ids)[0]
            for moved, whole in zip(given.layers[0], stock):
                expected = torch.cat([whole[k, :, : len(ids)] for k, ids in enumerate(given.token_ids)], 1)
                assert error(moved[0], expected) < 1e-4
            native = own.words(forced, name, rule, "native_index")
            assert error(native.layers[0][0][0], given.layers[0][0][0]) > 0.1
            assert torch.equal(native.layers[0][1], given.layers[0][1])
    raises(lambda: own.words(forced, name, "quoted", "other"), "position must be")


def checker():
    return checks.Checker(shared_prober())


def test_injection_is_the_stock_path():
    own, name = shared_prober(), files().first
    items = own.rows[name]["instances"]
    _, layers, visible = checker().conditioned(own.stock, items)
    _, injected, seen = checker().injected(injection.stock_words, items)
    assert torch.equal(visible, seen) and visible.dtype == seen.dtype
    for old, new in zip(layers, injected):
        assert all(torch.equal(a, b) and a.dtype == b.dtype for a, b in zip(old, new))
    assert checker().injection(name)["ok"]
    assert checker().injection(files().second)["ok"]
    assert own.pipe.model.conditioner is own.stock and own.injecting.provider is None
    stock_words = injection.stock_words

    def altered(*arguments):
        ids, layers = stock_words(*arguments)
        layers[-1][1][:, :, 0] *= 2
        return ids, layers

    with changed(injection, "stock_words", altered):
        assert not checker().injection(name)["ok"]


def test_visibility():
    own, name = shared_prober(), files().first
    forced = own.read(CORRECT, name)
    given = {rule: own.words(forced, name, rule) for rule in RULES}
    found = checker().visibility(name, given)
    assert found["ok"], found
    assert found["tokens"]["quoted"] != found["tokens"]["word"]
    branches = injection.InjectingConditioner.branches

    def faulty(change):
        def replaced(self, model, selected, cache, length, grid):
            layers, visible, times = branches(self, model, selected, cache, length, grid)
            return layers, change(visible.clone(), length), times

        return replaced

    def one_column_late(visible, length):
        visible[..., length:] = visible[..., length:].roll(1, -1)
        return visible

    def everywhere(visible, length):
        return torch.ones_like(visible)

    def hidden_prompt(visible, length):
        visible[0, 5, 7] = False
        return visible

    for change in (one_column_late, everywhere, hidden_prompt):
        with changed(injection.InjectingConditioner, "branches", faulty(change)):
            assert not checker().visibility(name, given)["ok"], change


def test_refusals_of_the_conditioner():
    own, name, other = shared_prober(), files().first, files().second
    given = own.words(own.read(CORRECT, name), name, "quoted")
    items, ids, layers = given.items, given.token_ids, given.layers
    words = injection.GivenWords
    raises(lambda: own.restore(own.rows[other], given), "not the ones")
    raises(lambda: checker().injected(None, own.rows[name]["instances"]), "No words were prepared")
    raises(lambda: own.restore(own.rows[name], words(items[::-1], ids[::-1], layers)), "not the ones")
    short = words(items, ids, [(k[:, :, 1:], v[:, :, 1:]) for k, v in layers])
    raises(lambda: own.restore(own.rows[name], short), "Expected")
    raises(lambda: own.restore(own.rows[name], words(items, ids, layers[1:])), "every layer")
    wide = words(items, ids, [(k.float(), v.float()) for k, v in layers])
    raises(lambda: own.restore(own.rows[name], wide), "Expected")
    raises(lambda: injection.InjectingConditioner(own.injecting), "stock conditioner")
    assert own.pipe.model.conditioner is own.stock
    for key, value, text in (("image_sha256", "0", "not the one that was read"), ("prompt_tokens", 1, "recorded prompt")):
        with changed(own, "records", {**own.records, name: {**own.records[name], key: value}}):
            raises(lambda: own.read(CORRECT, name), text)
    raises(lambda: own.read(TEXT_ONLY, name), "nothing to force")
    raises(lambda: arms.folder_name(TEXT_ONLY, "word", "reindexed"), "exists once")
    assert arms.folder_name(CORRECT, "word", "reindexed") == "correct_image_grounded_kv__word_span"


def test_arms_use_their_images():
    own, first, second = shared_prober(), files().first, files().second
    seen, read = [], own.reader.read

    def watched(image, *arguments, **options):
        seen.append(np.asarray(image))
        return read(image, *arguments, **options)

    with changed(own.reader, "read", watched):
        forced = {arm: own.read(arm, first) for arm in GROUNDED}
    assert (seen[0] == 128).all() and seen[0].shape == (512, 512, 3)
    assert np.array_equal(seen[1], np.asarray(own.recorded_image(first)))
    assert np.array_equal(seen[2], np.asarray(own.recorded_image(second)))
    for arm in (BLANK, WRONG):
        assert error(forced[arm].values[-1], forced[CORRECT].values[-1]) > 0
        assert forced[arm].record["token_ids"] == own.records[first]["token_ids"]


def fixture(folder):
    """Phase-1's restorations of the miniature by scripts/oracle_text.py, and what frozen.prepare would give."""
    found, oracle = files(), frozen.load_oracle()
    command = ["oracle_text", "--manifest", found.folder / "candidates.jsonl", "--output", folder / "restored"]
    command += ["--cells", "C4", "--base-model", found.base, "--weights", found.weights, "--device", "cpu"]
    with changed(sys, "argv", [str(part) for part in command]), contextlib.redirect_stdout(io.StringIO()):
        oracle.main()
    donors = {"donors": found.donors, "donors_sha256": "d"}
    identity = {
        "weights": {"path": str(found.weights), "sha256": "w"},
        "base_model": {"path": str(found.base), "sha256": "b"},
        "candidates": {"path": str(found.folder / "candidates.jsonl"), "sha256": "c"},
        "code_sha256": oracle.code_sha256(),
    }
    inputs = {"rows": found.rows, "records": dict(found.records), "candidates": dict(found.candidates),
              "report": {}, "donors": donors}  # fmt: skip
    return inputs, identity


def start(program, *arguments):
    output = io.StringIO()
    with changed(sys, "argv", ["program", "--device", "cpu", *arguments]), contextlib.redirect_stdout(output):
        code = program.main()
    return code, output.getvalue()


@contextlib.contextmanager
def miniature_run():
    folder = new_folder("run")
    inputs, identity = fixture(folder)
    with (
        changed(frozen, "HARD_STRINGS", folder),
        changed(frozen, "OUTPUT", folder / "out"),
        changed(frozen, "prepare", lambda: (inputs, identity)),
        changed(frozen, "model_states", lambda: {}),
    ):
        yield folder / "out", identity


def test_checks_program():
    """The whole program on the miniature: every check but U2 (a random model does not say these answers) passes."""
    answer = files().records[files().first]["token_ids"]
    reader = frozen.phase1()["loader"].NativeReader
    read = reader.read

    def scripted(self, image, question, **options):
        """A real reading, which happens for the drawn image only, "reads" the first answer."""
        generate = vars(self.model.language_model).get("generate")
        if generate is None or generate.__name__ == "kept":
            options["logits_processor"] = [Forced(answer)]
        return read(self, image, question, **options)

    with miniature_run() as (output, identity):
        with changed(reader, "read", scripted):
            code, text = start(checks)
        path = next((output / "checks").glob("checks_*.json"))
        found = json.loads(path.read_text())
        print(json.dumps(found["cases"]["drawn_image"]["U4_rotary"]))
        print(json.dumps(found["information_forced_against_generated"]))
        failed = [name for name, check in found["checks"].items() if not check["passed"]]
        assert failed == ["U2_teacher_forcing"] and code == 3 and not found["passed"], (failed, text)
        assert found["checks"]["U2_teacher_forcing"]["disagreements_on_the_correct_image"]
        assert len(found["cases"]) == 3 and found["checks"]["U7_reproduction"]["without_candidates"] == 1
        assert found["information_forced_against_generated"]["prompt_bit_identical"]
        # A run must not start on checks that failed or that belong to other files.
        raises(lambda: start(run_arms), "did not pass")
        frozen.write_json(path, {**found, "passed": True, "identity": {**identity, "code_sha256": "other"}})
        raises(lambda: start(run_arms), "other files")


def test_run_program():
    with miniature_run() as (output, identity):
        raises(lambda: start(run_arms), "No checks")
        (output / "checks").mkdir()
        frozen.write_json(output / "checks/checks_1.json", {"passed": True, "identity": identity})
        # Stopped in the middle of the second arm, then continued.
        run, seen = arms.Prober.run, []

        def stopping(self, arm, row, *arguments):
            if len(seen) == 4:
                raise KeyboardInterrupt
            seen.append((arm, row["id"]))
            return run(self, arm, row, *arguments)

        with changed(arms.Prober, "run", stopping):
            raises(lambda: start(run_arms), "", KeyboardInterrupt)
        folder = output / "conditions"
        assert (folder / TEXT_ONLY / "COMPLETE").read_text() == "3\n"
        assert not (folder / BLANK / "COMPLETE").exists() and len(list((folder / BLANK / "C4").iterdir())) == 1
        # An image whose record was not written yet is made again.
        name = files().rows[1]["id"]
        (folder / BLANK / "C4" / f"{name}.png").write_bytes(b"unfinished")
        done = []

        def counted(self, arm, row, *arguments):
            done.append((arm, row["id"]))
            return run(self, arm, row, *arguments)

        with changed(arms.Prober, "run", counted):
            start(run_arms)
        assert len(done) == 8 and not set(done) & set(seen)
        first, last = files().first, files().rows[2]["id"]
        for arm in arms.ARMS:
            assert sorted(p.name for p in (folder / arm).iterdir()) == [
                "C4", "COMPLETE", "hints.jsonl", "records", "run.json", "summary.json"]  # fmt: skip
            hints = (folder / arm / "hints.jsonl").read_bytes()
            assert hints == (files().folder / "candidates.jsonl").read_bytes()
            with arms.Image.open(folder / arm / "C4" / f"{last}.png") as image:
                assert arms.same_pixels(image, arms.reference(last))
            summary = json.loads((folder / arm / "summary.json").read_text())
            assert (summary["teacher_forcing"] is None) == (arm == TEXT_ONLY)
        assert len({(folder / arm / "C4" / f"{first}.png").read_bytes() for arm in arms.ARMS}) == 4
        assert json.loads((folder / WRONG / "run.json").read_text())["donors"]["donors"] == files().donors
        assert "every arm is finished" in start(run_arms)[1]
        # The secondary rule has its own folders and no text_only_kv.
        raises(lambda: start(run_arms, "--span-rule", "word", "--arms", TEXT_ONLY), "exists once")
        start(run_arms, "--span-rule", "word")
        assert sorted(p.name for p in folder.iterdir() if p.is_dir()) == sorted(
            [*arms.ARMS, *(f"{arm}__word_span" for arm in GROUNDED)])  # fmt: skip
        other = json.loads((folder / f"{CORRECT}__word_span/records/{first}.json").read_text())
        assert other["spans"] == [w["spans"]["word"] for w in files().candidates[first]]
        # Another run is never mixed in.
        identity["code_sha256"] = "changed"
        frozen.write_json(output / "checks/checks_2.json", {"passed": True, "identity": identity})
        raises(lambda: start(run_arms), "belongs to another run")


def test_first_difference_stops_the_run():
    with miniature_run() as (output, identity):
        frozen.write_json(output_checks(output) / "checks_1.json", {"passed": True, "identity": identity})
        path = arms.reference(files().rows[1]["id"])
        with arms.Image.open(path) as image:
            pixels = np.array(image)
        pixels[3, 3, 0] ^= 1
        arms.Image.fromarray(pixels).save(path)
        raises(lambda: start(run_arms), "U7")
        folder = output / "conditions" / TEXT_ONLY
        assert len(list((folder / "C4").iterdir())) == 1 and not (folder / "COMPLETE").exists()


def output_checks(output):
    (output / "checks").mkdir(parents=True)
    return output / "checks"
