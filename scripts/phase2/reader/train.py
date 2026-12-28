"""reader_train: LoRA training of the native reader on low-quality crops (run native_reader_lq_lora).

    python train.py --output NEWDIR --device cuda:0            the run of the plan: 5,000 updates of 16
    python train.py --output DIR --device cuda:0 --resume       goes on at the newest complete checkpoint
    python train.py --output NEWDIR --device cuda:0 --dry-run   resolved settings, first presentations
    ... --limit-updates N     stops after N updates, with the schedule of the full run, and saves there
    ... --overfit             the overfit test of the plan (8 fixed crops, 60 updates) instead of the run
    torchrun --standalone --nproc_per_node=2 train.py --output NEWDIR --device cuda ...      one process per card

One update: 16 presentations one after another, the gradient of (loss / 16) added up, clipped, one AdamW step. Update
number n (from 1) uses the learning rate lr * schedule(n). A loss or gradient norm that is not finite ends the run.

SEVERAL CARDS (ranks.py): update n consists of presentations 16(n-1) to 16n-1 whatever the number of processes; rank r
computes those with k % world == r and the gradients are summed. Rank 0 alone writes, validates and saves; the others wait.
A run may be resumed with another number of processes: the examples stay the same, the numbers up to float rounding.

VARIANTS, all recorded in reader_config.yaml and off by default (= native_reader_lq_lora): --unfreeze-modules
(layers trained in full, see lora.py) with --unfreeze-lr-multiplier, --loss-weights, --run-name, --updates, and
--stored-input with --stored-targets: reader version 2 (v2_data.py), whose examples and panels are stored images, with one
of three rules for words that the input does not show. Its validation adds the numbers of abstention.py, and its
teacher-forced loss is that of its OWN targets, "loss_own_targets": two rules or inputs are not compared by it, but by
the free-decoding scores against the true words. --second-stored-panel is validated after the first one, by the same
checks, into validation_second/, with "validation_second/" before the names of its numbers.

TOKEN CLASSES in metrics.jsonl, never weighted. Without --loss-weights and stored inputs: syntax, coordinate, transcript,
as in the first run. With them, four that divide the answer: decision (the token that opens a text or leaves it empty,
forward.decision_tokens) is taken out of syntax, or out of transcript if it holds the first sign of the text.

OUTPUT: reader_config.yaml, reader_trainable_parameters.json, baseline.json (what the untrained reader reads in Phase-1's
drawn image, hashes of the frozen parameters), metrics.jsonl, train.log, checkpoints/step-NNNNN and (every 250 updates, only
the newest is kept, for --resume) checkpoints/rolling-NNNNN, each with adapter.safetensors, state.pt and checkpoint.json;
validation/step-NNNNN. A checkpoint folder gets its name when it is complete.
"""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

import paths  # first: it puts this tree on the path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

import data as stream_data
import forward
import labels
import lora
import ranks
import reading
import scoring

NAME = "native_reader_lq_lora"
SEED = 123
UPDATES, ACCUMULATION = 5000, 16
CHECKPOINTS = [500, 1000, 2000, 3000, 4000, 5000]
ROLLING_EVERY = 250
VALIDATION_SECONDS = 3600  # reading the panel stops there, so that endless answers cannot hold up the run
THREADS = 4
OPTIMIZER = {"name": "AdamW", "lr": 5e-5, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.01,
             "amsgrad": False, "foreach": False, "fused": False}  # fmt: skip
SCHEDULE = {"warmup": 200, "total": UPDATES, "final": 0.1, "shape": "linear to 1 at warmup, cosine to final at total"}
OVERFIT = {"crops": 8, "instances": [1, 6], "short_side": 32, "lr": 2e-4, "updates": 60}
FREE_TO_CHANGE = ("device", "stop_after", "cuda_visible_devices", "world_size")  # between a start and its resume


def schedule(update, settings=SCHEDULE):
    """The factor of the learning rate for update number `update` (1 is the first)."""
    warmup, total, final = settings["warmup"], settings["total"], settings["final"]
    if update <= warmup:
        return update / warmup
    progress = min((update - warmup) / (total - warmup), 1)
    return final + (1 - final) * 0.5 * (1 + math.cos(math.pi * progress))


def make_optimizer(parameters, settings=OPTIMIZER):
    options = {key: value for key, value in settings.items() if key != "name"}
    return torch.optim.AdamW(parameters, **{**options, "betas": tuple(options["betas"])})


# ---------------------------------------------------------------- one update


class NotFinite(RuntimeError):
    pass


def update(reader, optimizer, parameters, items, lr, clip, memory, group=ranks.ALONE):
    """One optimizer step on the items (presentations): the mean of their losses. Returns the metrics.

    With several ranks, items are this rank's share (all shares are equally long), and the step, the metrics and any
    refusal are those of all of them, the same on every rank.
    """
    kinds = (*forward.KINDS, "decision") if memory.get("weights") else forward.KINDS  # see TOKEN CLASSES at the top
    start, sums = time.perf_counter(), {kind: [0.0, 0] for kind in kinds}
    total, tokens, right, seen, longest = 0.0, 0, 0, [], 0
    count, rows = len(items) * group.world, []
    optimizer.zero_grad(set_to_none=True)
    for item in items:
        example = forward.encode(reader, item["image"], item["answer"])
        loss, parts = forward.answer_loss(reader, example, **memory)
        value = float(loss.detach())
        rows.append({"k": item["k"], "id": item["id"], "loss": value, "loss_sum": parts["loss_sum"],
                     "count": parts["count"], "tokens": parts["tokens"], "decisions": parts["decisions"],
                     "right": sum(a == b for a, b in zip(parts["predicted"], example.token_ids))})  # fmt: skip
        if not math.isfinite(value):
            break
        (loss / count).backward()
    own_seconds = time.perf_counter() - start
    if group.world > 1:
        rows = sorted((row for part in group.gather(rows) for row in part), key=lambda row: row["k"])
    for row in rows:
        value = row["loss"]
        if not math.isfinite(value):
            raise NotFinite(f"The loss of presentation {row['k']} ({row['id']}) is {value}")
        total += value / count
        tokens += row["tokens"]
        longest = max(longest, row["tokens"])
        right += row["right"]
        for kind in kinds:
            sums[kind][0] += row["loss_sum"][kind]
            sums[kind][1] += row["count"][kind]
        seen.append(row["id"])
    group.sum_gradients(parameters)
    norm = float(torch.nn.utils.clip_grad_norm_(parameters, clip))
    if not math.isfinite(norm):
        raise NotFinite(f"The gradient norm is {norm} (presentations {rows[0]['k']} to {rows[-1]['k']}: {seen})")
    for part in optimizer.param_groups:
        part["lr"] = lr * part.get("lr_multiplier", 1)
    optimizer.step()
    metrics = {"loss": total, "answer_tokens": tokens, "longest_answer": longest, "token_accuracy": right / tokens}
    for kind, (value, count) in sums.items():  # per token of the kind, over the whole update
        metrics[f"loss_{kind}"] = value / count if count else None
        metrics[f"tokens_{kind}"] = count
    if memory.get("weights"):  # "loss" is the weighted one that is trained on; all others are not weighted
        metrics["loss_unweighted"] = sum(sum(row["loss_sum"].values()) / row["tokens"] for row in rows) / len(rows)
        decisions = [decision for row in rows for decision in row["decisions"]]
        for name, part in (("decision", decisions), ("decision_abstain", [d for d in decisions if d[2]]),
                           ("decision_write", [d for d in decisions if not d[2]])):  # fmt: skip
            if name != "decision":  # which has both already
                metrics[f"tokens_{name}"] = len(part)
                metrics[f"loss_{name}"] = sum(d[0] for d in part) / len(part) if part else None
            metrics[f"accuracy_{name}"] = sum(d[1] for d in part) / len(part) if part else None
    metrics.update(gradient_norm=norm, learning_rate=lr, seconds=time.perf_counter() - start)
    peaks = {}
    if reader.device.type == "cuda":
        peaks["peak_allocated_gib"] = torch.cuda.max_memory_allocated(reader.device) / 2**30
        peaks["peak_reserved_gib"] = torch.cuda.max_memory_reserved(reader.device) / 2**30
    if group.world == 1:
        return {**metrics, **peaks}
    every = group.gather({**peaks, "seconds_before_the_exchange": own_seconds})
    metrics.update({name: max(value[name] for value in every) for name in peaks})
    metrics.update({f"{name}_per_rank": [value[name] for value in every] for name in every[0]})
    return metrics


# ---------------------------------------------------------------- checkpoints


def file_sha256(path):
    from scalesr.fingerprint import file_sha256 as digest

    return digest(path)


def write_json(path, value):
    path = Path(path)
    partial = path.with_name(f".{path.name}.partial")
    with open(partial, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=1, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, path)


def random_states():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }


def restore_random_states(states):
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if states["cuda"] and torch.cuda.is_initialized():  # the run may go on with another number of cards
        for index, state in enumerate(states["cuda"][: torch.cuda.device_count()]):
            torch.cuda.set_rng_state(state, index)


def save_checkpoint(output, kind, step, k, model, optimizer, config_sha256, run=NAME):
    """checkpoints/<kind>-<step>, complete as soon as it has that name. kind: step or rolling."""
    folder = Path(output) / "checkpoints"
    final, partial = folder / f"{kind}-{step:05d}", folder / f".{kind}-{step:05d}.partial"
    if final.exists():
        raise FileExistsError(final)
    partial.mkdir(parents=True, exist_ok=True)  # what an interrupted attempt left is overwritten
    lora.save(partial / "adapter.safetensors", model, run=run, step=step, k=k, config_sha256=config_sha256)
    torch.save(
        {"optimizer": optimizer.state_dict(), "step": step, "k": k, "random": random_states()}, partial / "state.pt"
    )
    names = ("adapter.safetensors", "state.pt")
    for name in names:
        with open(partial / name, "rb") as handle:
            os.fsync(handle.fileno())
    record = {
        "step": step,
        "k": k,
        "config_sha256": config_sha256,
        "sha256": {name: file_sha256(partial / name) for name in names},
    }
    write_json(partial / "checkpoint.json", record)
    os.rename(partial, final)
    for old in folder.glob("rolling-*"):  # a newer checkpoint is complete: this one is
        if old != final:
            for name in (*names, "checkpoint.json"):
                (old / name).unlink(missing_ok=True)
            old.rmdir()
    return final


def newest_checkpoint(output, log=print):
    """(folder, record) of the newest checkpoint whose files are the ones it was completed with, or None."""
    folders = [p for p in (Path(output) / "checkpoints").glob("*-*") if p.name.startswith(("step-", "rolling-"))]
    for folder in sorted(folders, key=lambda p: int(p.name.rpartition("-")[2]), reverse=True):
        try:
            record = json.loads((folder / "checkpoint.json").read_text())
            if all(file_sha256(folder / name) == value for name, value in record["sha256"].items()):
                return folder, record
            problem = "its files changed"
        except (OSError, ValueError, KeyError) as error:
            problem = repr(error)
        aside = folder.with_name(f"damaged-{folder.name}-{int(time.time())}")
        log(f"WARNING: {folder} is not usable ({problem}); moved to {aside.name}")
        folder.rename(aside)
    return None


def load_checkpoint(folder, model, optimizer):
    metadata = lora.load(folder / "adapter.safetensors", model)
    state = torch.load(folder / "state.pt", map_location="cpu", weights_only=False)  # our own file, hash checked
    if (metadata["step"], metadata["k"]) != (state["step"], state["k"]):
        raise ValueError(f"{folder}: adapter and state are of different steps")
    optimizer.load_state_dict(state["optimizer"])
    restore_random_states(state["random"])
    return state["step"], state["k"]


# ---------------------------------------------------------------- validation during the run


def as_instances(row):
    """The instances of a manifest row in the form of SATextDataset.instances, which labels.target takes."""
    return [{"text": item["text"], "polygon": np.asarray(item["polygon"], dtype=np.float32).reshape(16, 2)}
            for item in row["instances"]]  # fmt: skip


class Panel:
    """The 64 development images of the plan. An image with a phrase annotation (5 of them) has no target: it is read
    and scored like the others, and has no teacher-forced loss."""

    def __init__(self, rows):
        low_quality = paths.phase1("low_quality_inputs").low_quality
        self.rows = rows
        self.images = [low_quality(row["lq"]) for row in rows]
        self.targets = [labels.target(as_instances(row)) for row in rows]


def read_drawn_image(reader, budget):
    """The token ids of Phase-1's drawn image with the adapter OFF."""
    with lora.disabled(reader.model):
        return reading.read_image(reader, paths.phase1("loader").drawn_image(), max_new_tokens=budget)["token_ids"]


def read_rows(reader, rows, images, budget, seconds=math.inf):
    """({id: raw record}, {id: prediction}) of the rows that were read within the time."""
    records, predictions, start = {}, {}, time.perf_counter()
    for row, image in zip(rows, images):
        if time.perf_counter() - start > seconds:
            break
        records[row["id"]] = reading.read_image(reader, image, max_new_tokens=budget)
        predictions[row["id"]] = reading.prediction(row["id"], records[row["id"]])
    return records, predictions


def panel_loss(reader, panel, memory):
    """The mean over the panel images of the answer loss, as in training."""
    values, skipped = {}, {}
    with torch.no_grad():
        for row, image, target in zip(panel.rows, panel.images, panel.targets):
            if target.answer is None:
                skipped[row["id"]] = target.quarantine
                continue
            example = forward.encode(reader, image, target.answer)
            values[row["id"]] = float(forward.answer_loss(reader, example, **memory)[0])
    return {"mean": sum(values.values()) / len(values), "images": len(values), "images_without_target": len(skipped),
            "per_image": values, "without_target": skipped}  # fmt: skip


def validate(reader, panel, config, baseline, folder, log):
    """Every part by itself: a failure is logged and recorded, and training goes on. Returns numbers for metrics.jsonl."""
    folder, results, numbers = Path(folder), {}, {}

    def retention():
        tokens = read_drawn_image(reader, config["budget"])
        return {"passed": tokens == baseline["drawn_image_token_ids"], "token_ids": tokens}

    def frozen():
        start, now = time.perf_counter(), lora.frozen_hashes(reader.model)
        before = baseline["frozen_sha256"]
        changed = sorted(name for name in before.keys() | now.keys() if before.get(name) != now.get(name))
        return {"passed": not changed, "changed": changed, "tensors": len(now), "sha256": lora.combined(now),
                "seconds": time.perf_counter() - start}  # fmt: skip

    def teacher_forced():
        return panel_loss(reader, panel, config["memory"])

    def free():
        records, predictions = read_rows(reader, panel.rows, panel.images, config["budget"], VALIDATION_SECONDS)
        lines = [json.dumps({"id": name, **record}, ensure_ascii=False) + "\n" for name, record in records.items()]
        (folder / "raw.jsonl").write_text("".join(lines), encoding="utf-8")
        rows = [row for row in panel.rows if row["id"] in predictions]
        result = {"complete": len(rows) == len(panel.rows), "scores": scoring.score(rows, predictions)}
        if config.get("stored") and panel.readable:
            import abstention

            result["with_abstentions"] = abstention.numbers(rows, records, result["scores"], panel.readable)
        return result

    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    for name, function in (("retention_adapter_off", retention), ("frozen_parameters", frozen),
                           ("teacher_forced_loss", teacher_forced), ("free_decoding", free)):  # fmt: skip
        try:
            results[name] = function()
            if results[name].get("passed") is False or results[name].get("complete") is False:
                log(f"WARNING: validation {name}: {'NOT PASSED' if 'passed' in results[name] else 'stopped by time'}")
        except Exception:
            results[name] = {"failed": traceback.format_exc()}
            log(f"WARNING: validation {name} failed, training goes on:\n{traceback.format_exc()}")
        lora.switch(reader.model, True)
        if reader.device.type == "cuda":
            torch.cuda.empty_cache()
    try:
        write_json(folder / "validation.json", results)
        for name in ("retention_adapter_off", "frozen_parameters"):
            if "passed" in results[name]:
                numbers[f"validation/{name}_ok"] = int(results[name]["passed"])
        if "mean" in results["teacher_forced_loss"]:
            loss = "loss_own_targets" if config.get("stored") else "loss"  # see the top
            numbers[f"validation/{loss}"] = results["teacher_forced_loss"]["mean"]
            numbers["validation/loss_images"] = results["teacher_forced_loss"]["images"]
        if results["free_decoding"].get("complete"):  # a part of the panel is no comparable number
            scores = results["free_decoding"]["scores"]
            for size, title in (("all", "all"), (scoring.BELOW_32, "below_32")):
                table = scores["localized"][size]
                for rule in scoring.RULES:  # official (Phase-1's own) is the primary one
                    for key in ("precision", "recall", "f1"):
                        numbers[f"validation/localized_{rule}_{key}_{title}"] = table[rule][key]
            for name, value in results["free_decoding"].get("with_abstentions", {}).items():
                numbers[f"validation/{name}"] = value
            for key in ("parsed", "unparseable", "unfinished"):
                numbers[f"validation/{key}"] = scores["answers"][f"{key}_answers"]
    except Exception:
        log(f"WARNING: the validation record failed, training goes on:\n{traceback.format_exc()}")
    numbers["validation/seconds"] = time.perf_counter() - start
    return numbers


# ---------------------------------------------------------------- the run


class Log:
    """Rank 0 writes the files of the run; what another rank says is only printed."""

    def __init__(self, output, rank=0):
        self.output, self.rank = Path(output), rank

    def __call__(self, text):
        line = f"{time.strftime('%F %T')} {text}"
        if self.rank:
            print(f"[rank {self.rank}] {line}", flush=True)
            return
        print(line, flush=True)
        with open(self.output / "train.log", "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def metrics(self, **values):
        if self.rank:
            return
        with open(self.output / "metrics.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(values) + "\n")


def worker_start(number):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)


def presentations(data, start, stop, workers, timeout=900, rank=0, world=1):
    """The items start to stop - 1 of the stream, of which rank r of several gets those with k % world == r, in order.

    An item is a function of k alone, and the loader returns items in the order of the dataset: neither the number of
    workers nor what they have prefetched when a run ends can change which items a rank gets. The workers are new processes, not forks: a fork of a process whose OpenCV or OpenMP
    threads have run hangs at the first use of theirs (seen in the tests), and this one also holds a CUDA context."""
    options = {}
    if workers:
        options = {"prefetch_factor": 4, "timeout": timeout, "multiprocessing_context": "spawn"}
    dataset = stream_data.Presentations(data, start, stop)
    if world > 1:
        if start % world or stop % world:
            raise ValueError(f"Presentations {start} to {stop} are no whole shares of {world} ranks")
        dataset = torch.utils.data.Subset(dataset, range(rank, len(dataset), world))
    return iter(
        DataLoader(
            dataset, batch_size=None, shuffle=False, num_workers=workers, worker_init_fn=worker_start, **options
        )
    )


def same_everywhere(group, what, model):
    """Every rank has the same bits in its trained parameters."""
    if group.world > 1:
        state = {name: lora.tensor_sha256(value) for name, value in lora.adapter_state(model).items()}
        if len(set(group.gather(lora.combined(state)))) != 1:
            raise RuntimeError(f"The ranks have different trained parameters {what}")


def train(reader, data, panel, config, output, log, resume=False, group=ranks.ALONE, second_panel=None):
    """The loop. reader: without adapters. Returns (optimizer, last step)."""
    output, model, first_rank = Path(output), reader.model, group.rank == 0
    config_sha256 = hashlib.sha256(json.dumps(comparable(config), sort_keys=True).encode()).hexdigest()
    settings, accumulation = config["optimizer"], config["accumulation"]  # over all ranks
    if accumulation % group.world:
        raise ValueError(f"{accumulation} presentations per update cannot be shared by {group.world} ranks")
    memory, run = config["memory"], config.get("run", NAME)
    if config.get("loss_weights"):
        memory = {**memory, "weights": config["loss_weights"]}
    adapter = config["adapter"]
    lora.inject(model, config["seed"], adapter["rank"], adapter["alpha"], config.get("trained_in_full", ()))
    parameters = list(lora.adapter_state(model).values())
    optimizer = make_optimizer(lora.optimizer_groups(model, config.get("full_lr_multiplier", 1.0)), settings)
    step = k = 0
    start, frozen = time.perf_counter(), lora.frozen_hashes(model)
    log(f"hash of {len(frozen)} frozen tensors: {lora.combined(frozen)} ({time.perf_counter() - start:.1f} s)")
    if len(set(group.gather(lora.combined(frozen)))) != 1:
        raise RuntimeError("The ranks have different frozen parameters")
    if not first_rank:
        baseline = None
    elif resume and (output / "baseline.json").is_file():
        baseline = json.loads((output / "baseline.json").read_text())
        if baseline["frozen_sha256"] != frozen:
            raise ValueError("The frozen parameters are not those that the run started with")
    else:
        baseline = {"drawn_image_token_ids": read_drawn_image(reader, config["budget"]), "frozen_sha256": frozen}
        write_json(output / "baseline.json", baseline)
        record = lora.trainable_parameters(model, optimizer, config["hashes"]["base_model"])
        write_json(output / "reader_trainable_parameters.json", record)
    baseline = group.share(baseline)
    if resume:
        found = group.share(newest_checkpoint(output, log) if first_rank else None)
        if found:
            step, k = load_checkpoint(found[0], model, optimizer)
        log(f"RESUMED from {found[0].name if found else 'the beginning (no checkpoint)'}: step {step}, k {k}")
        log.metrics(resumed_from=step, k=k, time=time.strftime("%F %T"))
    if len(set(group.gather((step, k)))) != 1:
        raise RuntimeError("The ranks do not start at the same step")
    same_everywhere(group, "at the start", model)
    if k != step * accumulation:
        raise ValueError(f"Step {step} and presentation {k} do not belong together")
    last = min(config["stop_after"] or config["updates"], config["updates"])

    def validation():
        if not first_rank:  # rank 0 validates, however long it takes; see ranks.WAITING_TIMEOUT
            return
        for name, images in (("validation", panel), ("validation_second", second_panel)):
            folder = output / f"{name}/step-{step:05d}"
            if images is None or step not in config["checkpoint_steps"] or (folder / "validation.json").exists():
                continue
            numbers = validate(reader, images, config, baseline, folder, log)
            numbers = {f"{name}/{key.removeprefix('validation/')}": value for key, value in numbers.items()}
            log.metrics(step=step, **numbers)
            log(f"{name} at step {step}: {json.dumps(numbers)}")

    def save(kind):
        same_everywhere(group, f"at step {step}", model)
        if first_rank:
            log(f"saved {save_checkpoint(output, kind, step, k, model, optimizer, config_sha256, run)}")

    validation()  # of a checkpoint whose validation was interrupted
    group.wait()
    if step >= last:
        log(f"nothing to do: step {step} of {last}")
        return optimizer, step
    if reader.device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(reader.device)
    source = presentations(data, k, last * accumulation, config["loader"]["workers"], rank=group.rank, world=group.world)
    began, first = time.perf_counter(), step
    while step < last:
        waiting = time.perf_counter()
        items = [next(source) for _ in range(accumulation // group.world)]
        waiting = time.perf_counter() - waiting
        if [item["k"] for item in items] != list(range(k + group.rank, k + accumulation, group.world)):
            raise RuntimeError(f"The data stream is not at presentation {k}: {[item['k'] for item in items]}")
        lr = settings["lr"] * schedule(step + 1, config["schedule"])
        values = update(reader, optimizer, parameters, items, lr, config["clip"], memory, group)
        step, k = step + 1, k + accumulation
        log.metrics(step=step, k=k, **values, seconds_waiting=waiting)
        if step % 10 == 0 or step == first + 1:
            hours = (time.perf_counter() - began) / (step - first) * (last - step) / 3600
            log(f"step {step}: loss {values['loss']:.4f}, gradient norm {values['gradient_norm']:.3f}, lr {lr:.3g}, "
                f"{values['seconds']:.1f} s, about {hours:.1f} h left")  # fmt: skip
        if step in config["checkpoint_steps"] or step == last:
            save("step")
            validation()
            group.wait()
        elif step % config["rolling_every"] == 0:
            save("rolling")
            group.wait()
    changed = lora.combined(lora.frozen_hashes(model)) != lora.combined(baseline["frozen_sha256"])
    log(f"finished at step {step}; frozen parameters {'HAVE CHANGED' if changed else 'unchanged'}")
    if any(group.gather(changed)):
        raise RuntimeError("The frozen parameters have changed")
    return optimizer, step


# ---------------------------------------------------------------- overfit test (plan, section 3)


def fixed_item(data, index, k=0):
    """A crop (index into data.dataset.ids) with the degradation of epoch 0, whatever its place in the stream."""
    dataset, instances = data.dataset, data.dataset.instances(index)
    name = dataset.ids[index]
    seed = stream_data.lq_seed(data.seed, 0, name)
    image = stream_data.low_quality(dataset.degradation, dataset.directory / f"{name}.jpg", seed)
    rows = [{"text": item["text"], "polygon": np.asarray(item["polygon"]).tolist()} for item in instances]
    return {"k": k, "id": name, "seed": seed, "image": image, "instances": rows,
            "answer": labels.target(instances).answer}  # fmt: skip


def overfit_items(data, settings=OVERFIT):
    """The first kept crops in sorted id order with 1 to 6 instances, all of at least 32 px; epoch-0 degradation."""
    items = []
    low, high = settings["instances"]
    for index in data.kept:
        instances = data.dataset.instances(index)
        if not low <= len(instances) <= high:
            continue
        if min(scoring.size_of(item["polygon"])[0] for item in instances) < settings["short_side"]:
            continue
        items.append(fixed_item(data, index, len(items)))
        if len(items) == settings["crops"]:
            return items
    raise ValueError(f"Only {len(items)} crops fit the overfit test")


def overfit(reader, items, config, log, settings=OVERFIT):
    """Trains the adapters that the model has on the items and returns the record of the test, with "passed"."""

    def read():
        rows = [{"id": item["id"], "instances": item["instances"]} for item in items]
        records, predictions = read_rows(reader, rows, [item["image"] for item in items], config["budget"])
        return {"records": records, "scores": scoring.score(rows, predictions),
                "parsed": sum(value["status"] == "parsed" for value in predictions.values())}  # fmt: skip

    with lora.disabled(reader.model):
        before = read()
    parameters = list(lora.adapter_state(reader.model).values())
    optimizer = make_optimizer(parameters, {**config["optimizer"], "lr": settings["lr"]})
    history = []
    for number in range(settings["updates"]):
        history.append(update(reader, optimizer, parameters, items, settings["lr"], config["clip"], config["memory"]))
        if number % 10 == 0 or number + 1 == settings["updates"]:
            log(f"overfit update {number + 1}: loss {history[-1]['loss']:.4f}")
    after = read()
    first, final = history[0]["loss"], sum(value["loss"] for value in history[-5:]) / len(history[-5:])
    exact = {rule: [value["scores"]["localized"]["all"][rule]["exact"] for value in (before, after)]
             for rule in scoring.RULES}  # fmt: skip
    rules = {
        "mean loss of the last 5 updates is at most half of the first": final <= first / 2,
        "every free-decoded answer parses": after["parsed"] == len(items),
        "more words read exactly in place than with the adapter OFF": exact["official"][1] > exact["official"][0],
    }
    return {
        "settings": settings,
        "crops": [{key: item[key] for key in ("id", "seed", "answer")} for item in items],
        "first_loss": first,
        "mean_loss_of_the_last_5": final,
        "exact_words_adapter_off_and_after_by_rule": exact,  # the official rule decides
        "ground_truth_words": after["scores"]["localized"]["all"]["ground_truth"],
        "parsed_after": after["parsed"],
        "rules": rules,
        "passed": all(rules.values()),
        "losses": [value["loss"] for value in history],
        "gradient_norms": [value["gradient_norm"] for value in history],
        "answers_adapter_off": {name: value["answer"] for name, value in before["records"].items()},
        "answers_after": {name: value["answer"] for name, value in after["records"].items()},
    }


# ---------------------------------------------------------------- settings


def comparable(config):
    return {key: value for key, value in config.items() if key not in FREE_TO_CHANGE}


def stored_files(folder, image_input):
    """{file: sha256} of what a panel of stored inputs is made from."""
    names = ("set.json", "manifest.jsonl", "previews.json", f"readings_{image_input}.json")
    return {name: file_sha256(Path(folder) / name) for name in names if (Path(folder) / name).is_file()}


def exclude_long(data, tokenizer, limit):
    """Leaves whole crops out of the stream whose answer, end token included, is longer than limit. Never cuts one."""
    long = {}
    for start in range(0, len(data.kept), 4096):
        part = data.kept[start : start + 4096]
        answers = [labels.target(data.dataset.instances(index)).answer for index in part]
        for index, ids in zip(part, tokenizer(answers, add_special_tokens=False)["input_ids"]):
            if len(ids) + 1 > limit:
                long[data.dataset.ids[index]] = len(ids) + 1
    data.kept = [index for index in data.kept if data.dataset.ids[index] not in long]
    data.kept_ids = [data.dataset.ids[index] for index in data.kept]
    data._permutation = (None, None)
    data.split.update(kept=len(data.kept), kept_ids_sha256=stream_data.ids_sha256(data.kept_ids),
                      excluded_as_too_long=dict(sorted(long.items())))  # fmt: skip
    return long


def code_files():
    """{file: sha256} of the reader scripts and of scalesr in this tree."""
    files = [*sorted(paths.HERE.glob("*.py")), *sorted((paths.TREE / "scalesr").rglob("*.py"))]
    return {str(path.relative_to(paths.TREE)): file_sha256(path) for path in files}


def make_config(args, split, base_sha256, world=1):
    """The settings of the run. What the first run did not have is only written where it is used."""
    protocol, more = paths.phase1("protocol"), {}
    if world > 1:
        more["world_size"] = world
    if args.unfreeze_modules:
        more.update(trained_in_full=args.unfreeze_modules, full_lr_multiplier=args.unfreeze_lr_multiplier)
    if args.loss_weights or args.stored_input:
        more["loss_weights"] = args.loss_weights or dict.fromkeys((*forward.KINDS, "decision"), 1.0)
    if args.panel_images:
        more["panel_images"] = args.panel_images
    source = {
        "train_data": str(paths.TRAIN_DATA),
        "degradation": str(paths.DEGRADATION.relative_to(paths.TREE)),
        "degradation_settings_sha256": file_sha256(paths.DEGRADATION),
        "exclude_ids": str(paths.EXCLUDE_IDS),
        "exclude_ids_sha256": paths.EXCLUDE_SHA256,
    }
    if args.stored_input:
        source = {"stored": "v2_data.StoredData"}
        more["stored"] = {"input": args.stored_input, "targets": args.stored_targets, "set": str(args.stored_set),
                          "panel": str(args.stored_panel),
                          "panel_files": stored_files(args.stored_panel, args.stored_input)}  # fmt: skip
        if args.second_stored_panel:
            more["stored"].update(second_panel=str(args.second_stored_panel),
                                  second_panel_files=stored_files(args.second_stored_panel, args.stored_input))  # fmt: skip
    return {
        "run": args.run_name,
        "seed": SEED,
        "device": args.device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "stop_after": args.limit_updates,
        "adapter": {"rank": lora.RANK, "alpha": lora.ALPHA, "dropout": 0.0, "dtype": "float32",
                    "initialization": lora.INITIALIZATION, "layers": [*lora.ATTENTION, *lora.MLP],
                    "where": "every language_model.model.layers.N.self_attn / .mlp, understanding stream"},
        "base_dtype": "bfloat16, no autocast, float32 rotary frequencies",
        "optimizer": OPTIMIZER,
        "schedule": {**SCHEDULE, "total": args.updates},
        "clip": 1.0,
        "microbatch": 1,
        "accumulation": ACCUMULATION,
        "updates": args.updates,
        "checkpoint_steps": args.checkpoint_steps,
        "rolling_every": args.rolling_every,
        "budget": args.budget,
        "max_answer_tokens": args.max_answer_tokens,
        "memory": {"answer_head": True, "checkpointing": not args.no_checkpointing},
        "loader": {"workers": 4, "prefetch_factor": 4, "threads_per_worker": 1, "start": "spawn"},
        "threads": THREADS,
        "protocol": protocol.description(),
        "labels": labels.VERSION,
        "data": {
            **source,
            "split": split,
            "development_manifest": str(paths.DEV_MANIFEST),
            "development_manifest_sha256": file_sha256(paths.DEV_MANIFEST),
        },
        "hashes": {
            "base_model": base_sha256,
            "phase1_files": paths.phase1_hashes(),
            "code": code_files(),
        },
        "versions": {"torch": torch.__version__, "numpy": np.__version__, "python": sys.version.split()[0]},
        **more,
    }  # fmt: skip


def differences(old, new, prefix=""):
    """The names of the settings that differ between two configurations."""
    if isinstance(old, dict) and isinstance(new, dict):
        return [name for key in sorted(old.keys() | new.keys(), key=str)
                for name in differences(old.get(key), new.get(key), f"{prefix}{key}.")]  # fmt: skip
    return [] if old == new else [prefix.rstrip(".")]


def prepare_output(output, resume):
    output = Path(output).resolve()
    if paths.OUTPUT.resolve() not in output.parents:
        raise SystemExit(f"Outputs belong below {paths.OUTPUT}: {output}")
    if resume:
        if not (output / "reader_config.yaml").is_file():
            raise SystemExit(f"{output} holds no run to resume")
    elif output.exists():
        raise SystemExit(f"{output} exists: name a new folder, or give --resume")
    return output


def audited():
    """The budget B that the data audit fixed (plan, section 3)."""
    value = json.loads((paths.RECORDS / "reader_data_audit.json").read_text())["decoding_budget"]["budget"]
    if not value:
        raise SystemExit("The data audit names no decoding budget")
    return value


def loss_weights(texts):
    """{kind: weight} of ["transcript=3", ...], the others 1; None if all are 1."""
    weights = dict.fromkeys((*forward.KINDS, "decision"), 1.0)
    for text in texts:
        kind, _, value = text.partition("=")
        if kind not in weights:
            raise argparse.ArgumentTypeError(f"No kind of token: {text!r} (KIND=WEIGHT with {', '.join(weights)})")
        weights[kind] = float(value)
    if not all(math.isfinite(value) and value >= 0 for value in weights.values()) or not weights["syntax"]:
        raise argparse.ArgumentTypeError("Weights are not negative, and that of syntax, which every answer has, is not 0")
    return weights if set(weights.values()) != {1.0} else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", required=True, help="cuda:N (or cpu); under torchrun cuda")
    parser.add_argument("--budget", type=int, help="new tokens of free decoding (default: B of the data audit)")
    parser.add_argument("--max-answer-tokens", type=int, help="leave out whole crops with longer answers")
    parser.add_argument("--no-checkpointing", action="store_true", help="keep all activations in memory")
    parser.add_argument("--limit-updates", type=int)
    parser.add_argument("--overfit", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-name", default=NAME, help="written into the settings and the adapter files")
    parser.add_argument("--unfreeze-modules", nargs="+", default=[], metavar="PATTERN", help="layers trained in full")
    parser.add_argument("--unfreeze-lr-multiplier", type=float, default=1.0, help="their learning rate over the adapters'")
    parser.add_argument("--updates", type=int, default=UPDATES, help="length of the run and of the schedule")
    parser.add_argument("--stored-input", choices=("low_quality", "preview"), help="reader version 2: what it is shown")
    parser.add_argument("--stored-targets", choices=("all_words", "abstain_unreadable", "drop_unreadable"))
    parser.add_argument("--stored-set", type=Path, default=paths.OUTPUT / "v2/training")
    parser.add_argument("--stored-panel", type=Path, default=paths.OUTPUT / "v2/development")
    parser.add_argument("--second-stored-panel", type=Path, help="also validate on the panel images of this set")
    parser.add_argument("--loss-weights", nargs="+", default=[], metavar="KIND=WEIGHT", help="per token, default 1")
    parser.add_argument("--checkpoint-steps", nargs="+", type=int, default=CHECKPOINTS, help="saved, validated, kept")
    parser.add_argument("--rolling-every", type=int, default=ROLLING_EVERY, help="updates between resumable states")
    parser.add_argument("--panel-images", type=int, help="validate on the first N panel images only (smoke)")
    args = parser.parse_args()
    try:
        args.loss_weights = loss_weights(args.loss_weights)
    except (argparse.ArgumentTypeError, ValueError) as error:
        parser.error(str(error))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if ACCUMULATION % world:
        parser.error(f"{ACCUMULATION} presentations per update cannot be shared by {world} processes")
    if args.overfit and (args.loss_weights or args.unfreeze_modules):
        parser.error("--overfit takes neither --loss-weights nor --unfreeze-modules")
    if bool(args.stored_input) != bool(args.stored_targets) or args.stored_input and args.overfit:
        parser.error("--stored-input and --stored-targets belong together, and --overfit has no stored examples")
    if args.second_stored_panel and (not args.stored_input or args.second_stored_panel.resolve() == args.stored_panel.resolve()):
        parser.error("--second-stored-panel is for --stored-input and names another set than --stored-panel")
    if not 0 < args.unfreeze_lr_multiplier < math.inf:
        parser.error("--unfreeze-lr-multiplier is positive")
    if world > 1 and (args.overfit or args.dry_run):
        parser.error("--overfit and --dry-run take one process")
    if min(args.checkpoint_steps) < 1 or args.rolling_every < 1 or (args.panel_images or 1) < 1:
        parser.error("Steps and counts are positive")
    if args.limit_updates is not None and not 0 < args.limit_updates <= args.updates:
        parser.error(f"--limit-updates lies between 1 and {args.updates}")
    if args.updates <= SCHEDULE["warmup"] or max(args.checkpoint_steps) > args.updates and args.updates != UPDATES:
        parser.error(f"--updates is more than the warm-up of {SCHEDULE['warmup']} and not less than a checkpoint step")
    if args.overfit and (args.resume or args.limit_updates):
        parser.error("--overfit takes neither --resume nor --limit-updates")
    args.budget = args.budget or audited()
    group, device = ranks.start(args.device)
    # Rank 0 decides about the folder; if it refuses, it ends and torchrun ends the others.
    output = group.share(prepare_output(args.output, args.resume) if group.rank == 0 else None)
    torch.set_num_threads(THREADS)
    shared = paths.phase1("shared")  # sets OpenCV's threads
    cv2.setNumThreads(1)
    if args.stored_input:
        import v2_data

        data = v2_data.StoredData(args.stored_input, args.stored_targets, SEED, args.stored_set)
        if group.rank == 0:  # before the output folder is made: a set without its readings is refused here
            stored_panels = [
                v2_data.DevelopmentPanel(args.stored_input, args.stored_targets, args.panel_images, folder)
                for folder in (args.stored_panel, args.second_stored_panel) if folder
            ]  # fmt: skip
    else:
        data = stream_data.ReaderData(
            paths.TRAIN_DATA, paths.DEGRADATION, paths.EXCLUDE_IDS, paths.EXCLUDE_SHA256, SEED
        )
    if args.max_answer_tokens or args.dry_run:
        from transformers import Qwen2TokenizerFast

        tokenizer = Qwen2TokenizerFast.from_pretrained(paths.BASE_MODEL, local_files_only=True)
        if args.max_answer_tokens:
            exclude_long(data, tokenizer, args.max_answer_tokens)
    base = "not computed (dry run)"
    if not args.dry_run:
        base = group.share(shared.base_identity(paths.BASE_MODEL) if group.rank == 0 else None)
    config = json.loads(json.dumps(make_config(args, data.split, base, group.world)))  # plain types only
    text = yaml.safe_dump(config, sort_keys=False, allow_unicode=True, width=120)
    config = yaml.safe_load(text)
    if args.dry_run:
        print(text)
        for k in range(4):
            item = data.presentation(k)
            ids, kinds = forward.answer_tokens(tokenizer, item["answer"])
            counts = {kind: kinds.count(kind) for kind in forward.KINDS}
            print({**{key: item.get(key) for key in ("k", "epoch", "id", "seed", "answer")}, "tokens": len(ids) + 1, **counts})
        return
    if len(set(group.gather(lora.combined(comparable(config))))) != 1:
        raise SystemExit("The processes have different settings, data or code")
    if group.rank:
        pass  # rank 0 looks at the files and writes them
    elif args.resume:
        old = yaml.safe_load((output / "reader_config.yaml").read_text())
        changed = differences(comparable(old), comparable(config))
        if changed:
            raise SystemExit(f"Not the settings, data or code that {output} was started with: {changed}")
    else:
        if shutil.disk_usage(paths.OUTPUT).free < 20 * 2**30:
            raise SystemExit(f"Less than 20 GiB free on {paths.OUTPUT}")
        output.mkdir(parents=True)
        (output / "reader_config.yaml").write_text(text)
    group.wait()
    log = Log(output, group.rank)
    log(f"process {os.getpid()}, arguments {sys.argv[1:]}{f', {group.world} processes' if group.world > 1 else ''}")
    try:
        import loading
        from panel import panel_rows

        panel = second = None
        if not args.overfit and not group.rank:
            if args.stored_input:
                panel, second = (*stored_panels, None)[:2]
            else:
                panel = Panel(panel_rows()[: args.panel_images])
        reader = loading.load_reader(device)
        log(f"loaded: {json.dumps(reader.inventory['memory_after_loading'])}")
        if args.overfit:
            lora.inject(reader.model, SEED)
            result = overfit(reader, overfit_items(data), config, log)
            write_json(output / "overfit.json", result)
            log(f"overfit test {'PASSED' if result['passed'] else 'FAILED'}: {result['rules']}")
            return 0 if result["passed"] else 1
        train(reader, data, panel, config, output, log, args.resume, group, second)
        group.close()
    except BaseException:
        log(f"STOPPED:\n{traceback.format_exc()}")
        raise


if __name__ == "__main__":
    sys.exit(main())
