"""The checks U1 to U7 of the grounded word KV probe on the GPU (spec 2.2), before any Real-Text score.

    python checks.py --device cuda:0          -> <track folder>/checks/checks_<time>.json, exit 0 only if all passed

Cases: a drawn image with four words (read for real first), the first 16 images with candidates, and for U7 the first
4 images without. Both span rules are checked. Every measured value is recorded, also when a check fails.
"""

import argparse
import json
import math
import sys
import time
import traceback

import arms
import frozen
import injection
import numpy as np
import reading
import torch
from arms import BLANK, CORRECT, GROUNDED, TEXT_ONLY, WRONG
from rotary import rotated, temporal
from spans import GRID, RULES, candidates, span_problem

from scalesr.infer import prepare_input
from scalesr.instances import polygon_cells, text_config
from scalesr.models.backbone import prompt_prefix_cache
from scalesr.models.text import encode_branches

DRAWN = "drawn_image"
# U2, ruling of the planning session after the first run of the checks and before any Real-Text score: one pass and
# token-by-token generation round differently in bfloat16, so that near-ties can change sides.
AGREEMENT = 0.99  # the recorded token has the highest logit, alone or tied
STRICT_AGREEMENT = 0.98  # it is the token that argmax returns
# Relative errors are |a - b| / |b| of one token's vector in one head. bfloat16 has 8 significant bits: one rounding
# is at most 2^-8 = 0.0039 of an element.
ROUND_TRIP = 2**-8  # U4a: undone and redone in float32, one final rounding: at most one unit in the last place
FIRST_LAYER = 0.02  # U4b, U4c: keys of layer 0 depend on the token alone, so only the few roundings of the rotation
ALL_LAYERS = 0.15  # U4b: mean over all layers; deeper keys also carry the rounding noise of the whole forward pass
CONTROL = 3.0  # U4b, U4c: leaving the rotation out must give at least this many times the error
SHIFT = 100  # U4b


def relative(a, b):
    """[heads, tokens] relative error of the vectors."""
    a, b = a.float(), b.float()
    return (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)


def statistics(errors):
    """errors: per layer [heads, tokens]."""
    return {
        "first_layer_largest": float(errors[0].max()),
        "mean": float(torch.stack([error.mean() for error in errors]).mean()),
        "largest_layer_mean": float(max(error.mean() for error in errors)),
        "largest": float(max(error.max() for error in errors)),
    }


def spacing(value):
    """Distance between neighbouring bfloat16 numbers (8 significant bits) of the size of value."""
    return 2.0 ** (math.frexp(value)[1] - 8)


def disagreements(name, forced, tokenizer):
    """Every position where argmax is not the recorded token; the margin is the highest logit minus the recorded one's."""
    found = []
    for position, (token, best) in enumerate(zip(forced.record["token_ids"], forced.predicted)):
        if token != best:
            recorded, highest = forced.recorded_logits[position], forced.highest_logits[position]
            found.append(
                {
                    "case": name,
                    "position": position,
                    "recorded": [token, tokenizer.decode([token])],
                    "argmax": [best, tokenizer.decode([best])],
                    "recorded_logit": recorded,
                    "highest_logit": highest,
                    "margin": highest - recorded,
                    "bfloat16_spacing": spacing(highest),
                    "tie": highest == recorded,
                }
            )
    return found


def margins(found):
    """Statistics of disagreements; in_spacings: each margin divided by the bfloat16 spacing at its highest logit."""
    if not found:
        return {"count": 0, "ties": 0}
    values, units = [d["margin"] for d in found], [d["margin"] / d["bfloat16_spacing"] for d in found]
    return {
        "count": len(found),
        "ties": sum(d["tie"] for d in found),
        "median_margin": float(np.median(values)),
        "largest_margin": max(values),
        "median_margin_in_spacings": float(np.median(units)),
        "largest_margin_in_spacings": max(units),
        "bfloat16_spacing_smallest_and_largest": [f(d["bfloat16_spacing"] for d in found) for f in (min, max)],
        "highest_logit_smallest_and_largest": [f(d["highest_logit"] for d in found) for f in (min, max)],
    }


class Checker:
    def __init__(self, prober):
        self.prober = prober
        self.pipe, self.model = prober.pipe, prober.pipe.model
        self.length = self.pipe.input_ids.shape[1]

    def restoration_context(self):
        return torch.autocast(self.pipe.device.type, dtype=torch.bfloat16)

    def conditioned(self, conditioner, items):
        """(layers, visible) that the generator gets from a conditioner."""
        with torch.inference_mode(), self.restoration_context():
            cache = prompt_prefix_cache(self.model, self.pipe.input_ids)
            layers, visible, times = conditioner(self.model, [items], cache, self.length, GRID)
        if times is not None:
            raise RuntimeError("bind visibility has no temporal indexes")
        return cache, layers, visible

    def injected(self, provider, items):
        self.prober.injecting.provider = provider
        try:
            return self.conditioned(self.prober.injecting, items)
        finally:
            self.prober.injecting.provider = None

    # ------------------------------------------------------------ one case

    def prompt(self, name, forced):
        """U1 of every grounded arm."""
        record = self.prober.records[name]
        differences = {arm: reading.prompt_differences(f.record, record) for arm, f in forced.items()}
        digest = arms.pixels_sha256(self.prober.recorded_image(name))
        return {
            "prompt_tokens": [record["prompt_tokens"], forced[CORRECT].record["prompt_tokens"]],
            "image_tokens": [record["image_tokens"], forced[CORRECT].record["image_tokens"]],
            "image_sha256": [record["image_sha256"], digest],
            "differences": differences,
            "ok": digest == record["image_sha256"] and not any(differences.values()),
        }

    def spans(self, name):
        """U3."""
        record, words = self.prober.records[name], self.prober.candidates[name]
        problems = {
            word["text"]: problem
            for word in words
            if (problem := span_problem(word, record["token_ids"], self.prober.reader.tokenizer))
        }
        return {
            "candidates": [[w["text"], *(len(w["spans"][rule]) for rule in RULES)] for w in words],
            "problems": problems,
            "ok": bool(words) and not problems,
        }

    def rotation(self, name, forced):
        """U4: a round trip at one index, b shifted indexes, c layer 0 against the stock encoding of the same tokens."""
        rotations, keys, dtype = self.prober.rotations, forced.keys, forced.keys[0].dtype
        count, device = keys[0].shape[1], keys[0].device
        source = torch.arange(forced.first_index, forced.first_index + count, device=device)
        with torch.inference_mode():
            plain, factors = rotations.unrotated(keys, source), rotations.reading(source, dtype)
            back = [rotated(part, *pair).to(dtype) for part, pair in zip(plain, factors)]
            trip = [relative(a, temporal(key)) for a, key in zip(back, keys)]
            identical = float(np.mean([float((a == temporal(k)).float().mean()) for a, k in zip(back, keys)]))
            shifted = self.prober.read(CORRECT, name, shift=SHIFT)
            if shifted.first_index != forced.first_index + SHIFT:
                raise RuntimeError("The indexes were not shifted")
            moved = rotations.unrotated(shifted.keys, source + SHIFT)
            shift = [relative(a, b) for a, b in zip(moved, plain)]
            unmoved = [relative(temporal(a), temporal(b)) for a, b in zip(shifted.keys, keys)]
            values = [relative(a, b) for a, b in zip(shifted.values, forced.values)]
        a = {**statistics(trip), "share_of_identical_elements": identical}
        b = {
            "shift": SHIFT,
            "unrotated_keys": statistics(shift),
            "values": statistics(values),
            "control_keys_as_cached": statistics(unmoved),
        }
        c = self.first_layer(name, forced)
        a["ok"] = a["largest"] <= ROUND_TRIP
        b["ok"] = (
            b["unrotated_keys"]["first_layer_largest"] <= FIRST_LAYER
            and b["unrotated_keys"]["mean"] <= ALL_LAYERS
            and b["control_keys_as_cached"]["mean"] >= CONTROL * b["unrotated_keys"]["mean"]
        )
        return {"round_trip": a, "shifted": b, "first_layer": c, "ok": a["ok"] and b["ok"] and c["ok"]}

    def first_layer(self, name, forced):
        """In layer 0 a key and a value depend on the token alone, so that the moved ones must be those that the stock
        encoding gives the same tokens at the same indexes. This covers indexes, frequencies and order at once."""
        rule = "quoted"
        given = self.prober.words(forced, name, rule)
        tokens, source, target = self.prober.places(forced, name, rule)
        with torch.inference_mode(), self.restoration_context():
            cache = prompt_prefix_cache(self.model, self.pipe.input_ids)
            encoded = encode_branches(self.model, cache, self.prober.stock.attach, given.token_ids)[0]
        stock = [torch.cat([t[k, :, : len(ids)] for k, ids in enumerate(given.token_ids)], 1) for t in encoded]
        key, value = (tensor[0] for tensor in given.layers[0])
        with torch.inference_mode():
            read = [layer[:, tokens] for layer in forced.keys]
            other = self.prober.rotations.reading(target, key.dtype)
            wrong = self.prober.rotations.move(read, source, target, other)[0]
        found = {
            "keys": float(relative(key, stock[0]).max()),
            "values": float(relative(value, stock[1]).max()),
            "control_keys_as_cached": float(relative(read[0], stock[0]).max()),
            "information_float32_frequencies_at_the_target": float(relative(wrong, stock[0]).max()),
        }
        found["ok"] = (
            max(found["keys"], found["values"]) <= FIRST_LAYER
            and found["control_keys_as_cached"] >= CONTROL * found["keys"]
        )
        return found

    def injection(self, name):
        """U5: the network's output before it becomes an image, with the stock and with the injecting conditioner."""
        row = self.prober.rows[name]
        with arms.Image.open(row["lq"]) as image:
            pixels, size = prepare_input(image.convert("RGB"), self.pipe.device)
        outputs = []
        for conditioner, provider in ((self.prober.stock, None), (self.prober.injecting, injection.stock_words)):
            self.prober.injecting.provider = provider
            try:
                with injection.installed(self.model, conditioner):
                    outputs.append(self.pipe.predict(pixels, size, row["instances"]))
            finally:
                self.prober.injecting.provider = None
        plain = self.pipe.predict(pixels, size)
        return {
            "largest_difference": float((outputs[0] - outputs[1]).abs().max()),
            "effect_of_the_words": float((outputs[0] - plain).abs().max()),
            "ok": torch.equal(*outputs) and not torch.equal(outputs[0], plain),
        }

    def visibility(self, name, given):
        """U6. given: {label: GivenWords}."""
        items = self.prober.rows[name]["instances"]
        cache, _, visible = self.conditioned(self.prober.stock, items)
        sizes = [len(self.prober.stock.instance_tokens(item)) for item in items]
        stock = [part[0] for part in visible[:, :, self.length :].split(sizes, 2)]  # per word [cells, tokens]
        expected = [torch.from_numpy(polygon_cells(item["polygon"], GRID)).flatten() for item in items]
        result = {"stock_tokens": sizes, "cells": [int(cells.sum()) for cells in expected], "tokens": {}, "problems": []}
        if not all((part.cpu() == cells[:, None]).all() for part, cells in zip(stock, expected)):
            result["problems"].append("the stock path does not show a word to the cells of its box")
        for label, words in given.items():
            _, layers, seen = self.injected(words, items)
            sizes = result["tokens"][label] = [len(ids) for ids in words.token_ids]
            if seen.shape != (1, GRID[0] * GRID[1], self.length + sum(sizes)) or len(sizes) != len(items):
                result["problems"].append(f"{label}: the columns are not the tokens")
                continue
            parts = seen[0, :, self.length :].split(sizes, 1)
            if not all((part == cells[:, :1]).all() for part, cells in zip(parts, stock)):
                result["problems"].append(f"{label}: a token is not seen by exactly the cells of its candidate")
            if not seen[..., : self.length].all():
                result["problems"].append(f"{label}: the prompt is not visible everywhere")
            for old, new in zip(cache, layers):
                if not all(torch.equal(a, b[:, :, : self.length]) for a, b in zip(old, new)):
                    result["problems"].append(f"{label}: the prompt has other keys or values")
                    break
        result["ok"] = not result["problems"]
        return result

    def differences(self, name, given):
        """The arms are really different: keys, values and restorations against those on the correct image."""
        row, wanted = self.prober.rows[name], given[f"{CORRECT} quoted"]
        images = {arm: np.asarray(self.prober.restore(row, given[f"{arm} quoted"])[0]).astype(int) for arm in GROUNDED}
        images[TEXT_ONLY] = np.asarray(self.prober.restore(row)[0]).astype(int)
        result = {}
        for arm in (BLANK, WRONG):
            pairs = list(zip(given[f"{arm} quoted"].layers, wanted.layers))
            result[arm] = {
                "keys": float(np.mean([float(relative(a[0], b[0]).mean()) for a, b in pairs])),
                "values": float(np.mean([float(relative(a[1], b[1]).mean()) for a, b in pairs])),
            }
        result["mean_absolute_pixel_difference_from_the_correct_image"] = {
            arm: float(np.abs(image - images[CORRECT]).mean()) for arm, image in images.items() if arm != CORRECT
        }
        result["ok"] = all(result[arm][part] > 0 for arm in (BLANK, WRONG) for part in ("keys", "values"))
        return result

    def case(self, name):
        started = time.perf_counter()
        forced = {arm: self.prober.read(arm, name) for arm in GROUNDED}
        given = {
            f"{arm} {rule}": self.prober.words(reading_, name, rule) for arm, reading_ in forced.items() for rule in RULES
        }
        result = {
            "U1_prompt": self.prompt(name, forced),
            "U2_teacher_forcing": {arm: f.agreement() for arm, f in forced.items()},
            "U2_disagreements": {
                arm: disagreements(name, f, self.prober.reader.tokenizer) for arm, f in forced.items()
            },
            "U3_spans": self.spans(name),
            "U4_rotary": self.rotation(name, forced[CORRECT]),
            "U5_injection": self.injection(name),
            "U6_visibility": self.visibility(name, given),
            "arms_differ": self.differences(name, given),
        }
        return {**result, "seconds": time.perf_counter() - started}

    # ------------------------------------------------------------ others

    def reproduced(self, names):
        """U7: images with candidates by text_only_kv, images without by every arm, against Phase-1's files."""
        different = []
        for name in names:
            row = self.prober.rows[name]
            for arm in (TEXT_ONLY,) if row["instances"] else arms.ARMS:
                if not arms.same_pixels(self.prober.run(arm, row)[0], arms.reference(name)):
                    different.append([arm, name])
        without = sum(not self.prober.rows[name]["instances"] for name in names)
        return {"images": names, "without_candidates": without, "different": different,
                "ok": bool(without) and without < len(names) and not different}  # fmt: skip

    def generated(self, name):
        """Information: how the forced keys differ from those that a real, token-by-token reading cached."""
        record, layers = reading.generated_with_cache(
            self.prober.reader, self.prober.recorded_image(name), self.prober.protocol
        )
        forced = self.prober.read(CORRECT, name, keep_prompt=True)
        length, count = record["prompt_tokens"], len(record["token_ids"]) - 1
        same = all(
            torch.equal(a, b[:, :length]) for pair, whole in zip(forced.prompt, layers) for a, b in zip(pair, whole)
        )
        parts = [
            [relative(own[part][:, :count], whole[part][:, length:]) for own, whole in zip(zip(forced.keys, forced.values), layers)]
            for part in (0, 1)
        ]
        return {
            "same_tokens_as_before": record["token_ids"] == self.prober.records[name]["token_ids"],
            "prompt_bit_identical": same,
            "answer_keys": statistics(parts[0]),
            "answer_values": statistics(parts[1]),
        }


def add_drawn_image(prober, path, donor):
    """Read the drawn image of Phase-1's loader check for real, and make it a case like the others."""
    image = frozen.phase1()["loader"].drawn_image()
    image.resize((128, 128), arms.Image.Resampling.LANCZOS).save(path)
    record = {"id": DRAWN, "image_sha256": arms.pixels_sha256(image), **prober.protocol.read(prober.reader, image)}
    conditioning = text_config(frozen.load_oracle().CELLS[frozen.CELL])
    words = prober.protocol.parse_answer(record)["words"]
    chosen = frozen.phase1()["predicted_manifest"].choose_words(words, conditioning)[0]
    if not chosen:
        raise RuntimeError(f"No word was read on the drawn image: {record['answer']!r}")
    prober.rows[DRAWN] = {"id": DRAWN, "lq": str(path), "instances": chosen}
    prober.images[DRAWN], prober.records[DRAWN], prober.donors[DRAWN] = image, record, donor
    prober.candidates[DRAWN] = candidates(record, chosen, prober.reader.tokenizer)
    return record


def plain(value):
    """JSON has no NaN: a value that is not finite becomes its name (and its check has failed)."""
    if isinstance(value, dict):
        return {str(key): plain(part) for key, part in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(part) for part in value]
    return repr(value) if isinstance(value, float) and not math.isfinite(value) else value


def attempt(function, *arguments):
    try:
        return function(*arguments)
    except Exception:  # recorded, and the check has failed
        traceback.print_exc()
        return {"ok": False, "error": traceback.format_exc()}


def summarize(cases, expected, more):
    """{check: {"passed", ...}} from {name: result of a case}. A case that stopped fails every check of the cases."""
    complete = len(cases) == expected and not any("error" in case for case in cases.values())
    result = {}
    for check in ("U1_prompt", "U3_spans", "U4_rotary", "U5_injection", "U6_visibility", "arms_differ"):
        parts = {name: case.get(check, {"ok": False}) for name, case in cases.items()}
        result[check] = {
            "passed": complete and all(part["ok"] for part in parts.values()),
            "failed_cases": [name for name, part in parts.items() if not part["ok"]],
        }
    totals, apart, finished = {}, {}, [case for case in cases.values() if "error" not in case]
    for arm in GROUNDED:
        found = [case["U2_teacher_forcing"][arm] for case in finished]
        apart[arm] = [one for case in finished for one in case["U2_disagreements"][arm]]
        totals[arm] = {key: sum(f[key] for f in found) for key in ("positions", "agree", "agree_counting_ties")}
        for share, key in (("share", "agree"), ("share_counting_ties", "agree_counting_ties")):
            totals[arm][share] = totals[arm][key] / totals[arm]["positions"] if found else None
        totals[arm]["disagreements"] = margins(apart[arm])
    result["U2_teacher_forcing"] = {
        "passed": complete
        and totals[CORRECT]["share_counting_ties"] >= AGREEMENT
        and totals[CORRECT]["share"] >= STRICT_AGREEMENT,
        "all_cases_together": totals,
        "disagreements_on_the_correct_image": apart[CORRECT],
    }
    for name, value in more.items():
        result[name] = {**value, "passed": bool(value["ok"])}
    return dict(sorted(result.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", required=True, help="cuda:N")
    args = parser.parse_args()
    folder = frozen.OUTPUT / "checks"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"checks_{time.strftime('%Y%m%d_%H%M%S')}.json"
    started = time.perf_counter()
    inputs, identity = frozen.prepare()
    prepared = time.perf_counter()
    base = identity["base_model"]["path"]
    pipe, reader = arms.load_pipeline(identity["weights"]["path"], args.device, base)
    loaded = time.perf_counter()
    rows = {row["id"]: row for row in inputs["rows"]}
    names = [name for name, row in rows.items() if row["instances"]][:16]
    without = [name for name, row in rows.items() if not row["instances"]][:4]
    prober = arms.Prober(
        pipe, reader, rows, inputs["records"], inputs["candidates"], dict(inputs["donors"]["donors"])
    )
    checker, cases, loader = Checker(prober), {}, frozen.phase1()["loader"]
    drawn = attempt(add_drawn_image, prober, path.with_suffix(".drawn_image.png"), names[0])
    for name in ([DRAWN] if DRAWN in prober.candidates else []) + names:
        cases[name] = attempt(checker.case, name)
        print(name, "done" if "error" not in cases[name] else "FAILED", flush=True)
    generated = attempt(checker.generated, DRAWN)
    more = {
        "U3_all_847_images": {"report": inputs["report"], "ok": True},  # extraction stops the program otherwise
        "U7_reproduction": attempt(checker.reproduced, names + without),
    }
    weights = attempt(loader.check_understanding_weights, pipe, reader, base)
    more["understanding_weights"] = {**weights, "ok": weights.get("passed", False)}
    checks = summarize(cases, 1 + len(names), more)
    result = {
        "passed": all(check["passed"] for check in checks.values()),
        "checks": checks,
        "tolerances": {
            "U2_agreement_counting_ties": AGREEMENT,
            "U2_strict_agreement": STRICT_AGREEMENT,
            "U4a_round_trip": ROUND_TRIP,
            "U4b_U4c_first_layer": FIRST_LAYER,
            "U4b_mean_of_all_layers": ALL_LAYERS,
            "U4b_U4c_control_factor": CONTROL,
        },
        "cases": cases,
        "drawn_image_reading": drawn,
        "information_forced_against_generated": generated,
        "seconds": {"digests_and_spans": prepared - started, "load": loaded - prepared,
                    "checks": time.perf_counter() - loaded},  # fmt: skip
        "memory": loader.memory(args.device),
        "identity": identity,
    }
    frozen.write_json(path, plain(result))
    print(json.dumps({"checks": checks, "memory": result["memory"], "seconds": result["seconds"]}, indent=2))
    print(f"{path}\npassed={result['passed']}", flush=True)
    return 0 if result["passed"] else 3


if __name__ == "__main__":
    sys.exit(main())
