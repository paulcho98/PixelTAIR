import logging
import os
import random
import sys
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import torch

# accelerate imports wandb if it is installed. It has no place in the process that trains: it draws
# from the random generators, starts threads and handles signals and exits (see scalesr/upload.py).
sys.modules.setdefault("wandb", None)
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs, broadcast_object_list, set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from scalesr.checkpoint import (
    latest_state,
    load_checkpoint,
    restore_random_state,
    save_checkpoint,
)
from scalesr.data.dataset import TrainingDataset, loader_seeds
from scalesr.data.satext import SATextDataset, collate_instances
from scalesr.experiment import check_resume, experiment
from scalesr.instances import CELL, drop_instances, select_instances
from scalesr.logbook import REPORTS, Audit, Logbook, Window, check_logging
from scalesr.losses.discriminator import HaarDiscriminator
from scalesr.losses.objectives import discriminator_losses, generator_losses
from scalesr.losses.ocr import Gate, OCRLoss, load_recognizer
from scalesr.losses.perceptual import HaarDISTS
from scalesr.models.training import (
    initialise_weights,
    own_prompt_device,
    place_model,
    predict,
    training_model,
    weight_config,
)
from scalesr.models.weights import read_config
from scalesr.optimization import EMA, optimizers, scheduler
from scalesr.validation import Validation, load_inputs, untouched_random_state


@contextmanager
def frozen(module):
    states = [(parameter, parameter.requires_grad) for parameter in module.parameters()]
    try:
        for parameter, _ in states:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, requires_grad in states:
            parameter.requires_grad_(requires_grad)


def require_finite(accelerator, loss, name):
    invalid = (~torch.isfinite(loss.detach())).to(torch.int32)
    if accelerator.reduce(invalid, reduction="sum").item():
        raise FloatingPointError(f"Non-finite {name} loss on one or more ranks")


def places(annotations, chosen):
    """Per image, the positions of the chosen instances in its annotations: the very same objects."""
    known = [{id(item): n for n, item in enumerate(items)} for items in annotations]
    return [[numbers[id(item)] for item in items] for numbers, items in zip(known, chosen, strict=True)]


def hinted_instances(kept, config, size):
    """What the model is conditioned on: the selection of TextConditioner, on the same grid."""
    grid = tuple(length // CELL for length in size)
    return [[item for item, _ in select_instances(items, config, grid)] for items in kept]


def training_dataset(config):
    if config.data.kind == "satext":
        return SATextDataset(
            config.paths.train_data,
            config.data.degradation,
            config.data.exclude_ids,
            config.data.exclude_ids_sha256,
        )
    return TrainingDataset(
        config.paths.train_data,
        config.data.degradation,
        config.data.min_scale,
        config.data.ivpm.min_region_size,
        config.data.ivpm.max_view_offset,
    )


def train(config, resume=False):
    check_logging(config, resume)
    inputs = None
    if config.validation.every:
        inputs = load_inputs(config.validation.inputs, config.validation.inputs_sha256)
    output = Path(config.paths.output_dir)
    accelerator = Accelerator(
        gradient_accumulation_steps=config.train.gradient_accumulation_steps,
        mixed_precision="bf16",
        kwargs_handlers=[
            InitProcessGroupKwargs(
                timeout=timedelta(seconds=config.train.distributed_timeout_seconds)
            )
        ],
    )
    prompt_card = own_prompt_device(
        config, accelerator.process_index, accelerator.num_processes, accelerator.device
    )
    exists = [None]
    if accelerator.is_main_process and not resume:
        left = [name for name in ("train.log", *REPORTS) if (output / name).exists()]
        exists = [", ".join(left)]
    broadcast_object_list(exists)
    if exists[0]:
        raise ValueError(
            f"Training output already exists: {output} ({exists[0]}); use --resume or a new directory"
        )
    dataset = training_dataset(config)
    identity = [experiment(config, dataset) if accelerator.is_main_process else None]
    broadcast_object_list(identity)
    metadata = weight_config(config, identity[0])
    record = output / "config.yaml"
    if resume:
        directory = latest_state(output)
        check_resume(directory, read_config(directory / "model.safetensors"), identity[0])
        record = output / f"config.resume-{int(directory.name.removeprefix('step-'))}.yaml"
    output.mkdir(parents=True, exist_ok=True)
    accelerator.dataloader_config.dispatch_batches = False
    logger = logging.getLogger("scalesr")
    logger.setLevel(logging.INFO)
    if accelerator.is_main_process:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)
        logger.addHandler(logging.FileHandler(output / "train.log"))
        logger.addHandler(logging.StreamHandler())
        OmegaConf.save(config, record)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    set_seed(config.train.seed)
    model, input_ids = training_model(config)
    perceptual = HaarDISTS(
        config.paths.convnextv2_weights,
        config.loss.haar_weight,
        config.loss.stat_window.size,
        config.loss.stat_window.stride,
    )
    discriminator = HaarDiscriminator(
        config.paths.dinov3_weights, config.loss.origin_probability, config.loss.keep_heads
    )
    if config.train.init_weights and not resume:
        initialise_weights(model, config)
    place_model(model, accelerator.device, prompt_card)
    ocr = None
    if config.loss.ocr.ce > 0 or config.loss.ocr.feat > 0:
        ocr = OCRLoss(
            config.loss.ocr, load_recognizer(config.loss.ocr.checkpoint, accelerator.device)
        )
    perceptual.to(accelerator.device).eval()
    discriminator.to(accelerator.device).train()
    if config.train.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(config.train.seed)
    parameters, disc_parameters, optimizer, disc_optimizer = optimizers(
        model, discriminator, config.train
    )
    if accelerator.is_main_process and config.data.kind == "satext":
        logger.info("satext: %d images, %d excluded", len(dataset), dataset.excluded)
        if config.data.exclude_ids_sha256 is None:
            logger.warning("satext: data.exclude_ids_sha256 is not set, the split was not verified")
    generator, seed_worker = loader_seeds(config.train.seed, accelerator.process_index)
    loader = DataLoader(
        dataset,
        batch_size=config.data.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        persistent_workers=config.data.persistent_workers and config.data.num_workers > 0,
        pin_memory=config.data.pin_memory,
        generator=generator,
        worker_init_fn=seed_worker,
        prefetch_factor=2 if config.data.num_workers > 0 else None,
        collate_fn=collate_instances if config.data.kind == "satext" else None,
    )
    schedule = scheduler(optimizer, config.train.warmup_steps, accelerator.num_processes)
    disc_schedule = scheduler(disc_optimizer, config.train.warmup_steps, accelerator.num_processes)
    model, discriminator, optimizer, loader, schedule, disc_optimizer, disc_schedule = (
        accelerator.prepare(
            model,
            discriminator,
            optimizer,
            loader,
            schedule,
            disc_optimizer,
            disc_schedule,
            device_placement=[prompt_card is None, True, True, False, True, True, True],
        )
    )
    ema = EMA(parameters, config.train.ema_decay)
    step = 0
    if resume:
        state, resumed_rank = load_checkpoint(
            latest_state(output),
            accelerator,
            model,
            discriminator,
            (optimizer, disc_optimizer),
            (schedule, disc_schedule),
            ema,
        )
        step = state["step"]
        generator.manual_seed(config.train.seed + step * 1000003 + 4096)
        restore_random_state(resumed_rank["rng"])
    # What was hinted and supervised, by every process.
    audit = None
    if ocr is not None:
        audit = Audit(output, accelerator.process_index, logger, step if resume else None)
    # Reports, on the main process only. They read the training and leave no trace in it.
    logbook = validation = window = None
    cards = [accelerator.device] if prompt_card is None else [accelerator.device, prompt_card]
    if accelerator.is_main_process and (config.logging.wandb or config.validation.every):
        with untouched_random_state():
            logbook = Logbook(config, identity[0], logger, step if resume else None)
            if config.validation.every:
                recognizer = (
                    load_recognizer(config.loss.ocr.checkpoint, accelerator.device)
                    if ocr is None
                    else ocr.recognizer
                )
                validation = Validation(
                    config, dataset, inputs, recognizer, perceptual, cards, output
                )
                logger.info(
                    "validation: %d images, %d words, inputs %s",
                    len(validation.ids),
                    len(validation.texts),
                    config.validation.inputs_sha256[:16],
                )

    def validate():
        """At the start, every validation.every steps and at the end, unless it was done before."""
        if step % config.validation.every and step < config.train.max_steps:
            return
        subject = validation.subject(parameters)
        if not logbook.validated(step, subject):
            base = accelerator.unwrap_model(model)
            values, pictures = validation(base, input_ids, parameters, ema, step)
            logbook.add(step, {**values, "validation_of": subject}, pictures)

    if validation is not None:
        validate()
    if logbook is not None:
        window = Window(cards)
    while step < config.train.max_steps:
        for batch_index, batch in enumerate(loader):
            with accelerator.accumulate(model, discriminator):
                lq = batch["lq"].float().flatten(0, 1).to(accelerator.device)
                hq = batch["hq"].float().flatten(0, 1).to(accelerator.device)
                origin_seed = (
                    config.train.seed
                    + step * 1000003
                    + batch_index * 1009
                    + accelerator.process_index
                )
                origin = accelerator.unwrap_model(discriminator).sample_origin(origin_seed)
                instances = None
                if config.text.mode != "none":
                    rng = random.Random(origin_seed + 777767777)
                    instances = drop_instances(batch["instances"], config.text, rng)
                prediction, auxiliary = predict(model, input_ids, lq, hq, instances)
                extra, counts = {}, {}
                if ocr is not None:
                    kept = [[] for _ in lq] if instances is None else instances
                    hinted = hinted_instances(kept, config.text, lq.shape[-2:])
                    gate = Gate(
                        config.loss.ocr.gate,
                        places(batch["instances"], hinted),
                        random.Random(origin_seed + 999989999),
                    )
                    rng = random.Random(origin_seed + 888878888)
                    extra, counts = ocr(prediction, hq, batch["instances"], rng, gate)
                    audit.append(
                        {
                            "step": step + 1,
                            "micro_batch": batch_index,
                            "rank": accelerator.process_index,
                            "ids": batch["id"],
                            "kept": places(batch["instances"], kept),
                            "hinted": gate.hinted,
                            "common": gate.common,
                            "supervised": gate.supervised,
                            "eligible": gate.eligible,
                        }
                    )
                with frozen(discriminator):
                    total, items = generator_losses(
                        prediction,
                        hq,
                        batch.get("origins"),
                        auxiliary,
                        perceptual,
                        discriminator,
                        origin,
                        config.loss,
                        extra,
                    )
                    require_finite(accelerator, total, "generator")
                    accelerator.backward(total)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(parameters, config.train.max_grad_norm)
                disc_total, disc_items = discriminator_losses(
                    prediction, hq, discriminator, origin, config.loss.discriminator
                )
                require_finite(accelerator, disc_total, "discriminator")
                rate = optimizer.param_groups[0]["lr"]
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
                accelerator.backward(disc_total)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(disc_parameters, config.train.max_grad_norm)
                disc_optimizer.step()
                disc_schedule.step()
                disc_optimizer.zero_grad(set_to_none=True)
            if window is not None:
                totals = {"generator_total": total, "discriminator_total": disc_total}
                window.add({**items, **disc_items, **counts, **totals}, len(lq))
            if accelerator.sync_gradients:
                step += 1
                ema.update(parameters)
                if window is not None:
                    results = window.results(rate, accelerator.num_processes)
                if step % config.train.save_every == 0 or step == config.train.max_steps:
                    save_checkpoint(
                        accelerator,
                        model,
                        discriminator,
                        (optimizer, disc_optimizer),
                        (schedule, disc_schedule),
                        ema,
                        config,
                        metadata,
                        {"step": step},
                    )
                if window is not None:
                    logbook.add(step, results)
            if accelerator.is_main_process and accelerator.sync_gradients:
                values = {
                    **items,
                    **disc_items,
                    **counts,
                    "generator_total": total,
                    "discriminator_total": disc_total,
                }
                fields = " ".join(
                    f"{name}={value.detach().item():.6g}" for name, value in values.items()
                )
                logger.info(
                    "step=%d lr=%.6g %s",
                    step,
                    schedule.get_last_lr()[0],
                    fields,
                )
                if validation is not None:
                    validate()
                if window is not None:
                    window = Window(cards)
            if step >= config.train.max_steps:
                break
    if logbook is not None:
        logbook.close()
    accelerator.wait_for_everyone()
    accelerator.end_training()
