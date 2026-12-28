"""What a training run reports: a local record, OUTPUT/metrics.jsonl, and pictures.

The training never talks to Weights & Biases. If that is switched on, a separate process (upload.py)
reads the record and uploads it, with random numbers, signal handlers and exit handlers of its own.
Nothing here can stop training: an output that fails is reported once and switched off.
"""

import json
import os
import secrets
import signal
import subprocess
import sys
import time
from importlib.machinery import PathFinder
from pathlib import Path

import torch

from scalesr import upload

AUDIT = "ocr_audit"
REPORTS = (upload.RECORD, upload.RUN, "validation", AUDIT)  # what a run leaves in its output folder
CLOSE_SECONDS = 180  # how long the end of the training waits for the last uploads


def destination(config):
    """Entity and project of the W&B run, from the configuration or the environment."""
    return {
        name: config.logging[name] or os.environ.get(f"WANDB_{name.upper()}") or None
        for name in ("entity", "project")
    }


def check_logging(config, resume=False):
    """Before anything is loaded: logging that is asked for has to be possible, and to lead there."""
    if not config.logging.wandb:
        return
    wanted = destination(config)
    for name, value in wanted.items():
        if not value:
            raise ValueError(
                f"logging.wandb needs logging.{name}=... or the environment variable WANDB_{name.upper()}: "
                "otherwise the run would go wherever the key found on this machine leads"
            )
    if upload.foreign_context():
        raise ValueError(
            f"This is started inside a W&B sweep or launch ({', '.join(upload.foreign_context())}), "
            "where wandb ignores entity, project and run id. Unset these variables"
        )
    if PathFinder.find_spec("wandb") is None:
        raise RuntimeError(
            "logging.wandb is on, but the package wandb is not installed. Install it in the training "
            "environment or start without logging.wandb=true. Training has not started."
        )
    path = Path(config.paths.output_dir) / upload.RUN
    if resume:
        try:
            stored = upload.read_run(path)
        except (OSError, ValueError):
            return  # none yet, or one that cannot be read: Logbook.prepare tells them apart
        changed = [f"{n}: {stored[n]} -> {wanted[n]}" for n in wanted if stored[n] != wanted[n]]
        if changed:
            raise ValueError(
                f"This run is logged somewhere else ({'; '.join(changed)}). To start another W&B run "
                f"there on purpose, move {path} away first"
            )


class Window:
    """The micro-batches of one optimizer step: mean of every value, time and peak memory."""

    def __init__(self, devices):
        self.devices = [device for device in devices if device.type == "cuda"]
        for device in self.devices:
            torch.cuda.reset_peak_memory_stats(device)
        self.start, self.batches, self.images, self.sums = time.perf_counter(), 0, 0, {}

    def add(self, values, images):
        self.batches += 1
        self.images += images
        for name, value in values.items():
            self.sums[name] = self.sums.get(name, 0) + value.detach().double()

    def results(self, learning_rate, processes):
        values = {f"train/{n}": (total / self.batches).item() for n, total in self.sums.items()}
        seconds = time.perf_counter() - self.start
        values["train/learning_rate"] = learning_rate
        values["speed/seconds_per_step"] = seconds
        values["speed/images_per_second"] = self.images * processes / seconds
        return {**values, **peak_memory(self.devices, "memory")}


def peak_memory(devices, name):
    """Largest memory of each card since its statistics were reset, in GiB."""
    result = {}
    for number, device in enumerate(devices):
        result[f"{name}/card_{number}_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
        result[f"{name}/card_{number}_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2**30
    return result


class Logbook:
    """resumed_from: the step of the checkpoint that training continues, None for a new run."""

    what = "The record metrics.jsonl"

    def __init__(self, config, identity, logger, resumed_from=None):
        self.output, self.logger = Path(config.paths.output_dir), logger
        self.path, self.recording, self.uploads = self.output / upload.RECORD, True, None
        if resumed_from is not None:
            self.recording = self.attempt(
                self.what,
                lambda: self.path.is_file() and self.write({"resumed_from": resumed_from}),
            )
        if config.logging.wandb:
            self.offline = config.logging.offline or os.environ.get("WANDB_MODE") == "offline"
            self.attempt("W&B", lambda: self.prepare(config, identity))

    def attempt(self, what, action):
        """Whether action succeeded. Reporting is never worth a training run."""
        try:
            action()
            return True
        except Exception as problem:
            self.logger.warning(
                "%s is switched off, training goes on: %s: %s", what, type(problem).__name__, problem
            )
            return False

    def append(self, row):
        """One line. After an interrupted write the new line starts behind the damaged one."""
        if self.recording:
            self.recording = self.attempt(self.what, lambda: self.write(row))

    def write(self, row):
        line = json.dumps(row).encode() + b"\n"
        with open(self.path, "ab+") as handle:
            if handle.tell():
                handle.seek(-1, os.SEEK_END)
                line = line if handle.read(1) == b"\n" else b"\n" + line
            handle.write(line)

    def add(self, step, values, pictures=None):
        pictures = {
            name: (str(Path(path).relative_to(self.output)), caption)
            for name, (path, caption) in (pictures or {}).items()
        }
        self.append({"step": step, **values, **({"pictures": pictures} if pictures else {})})

    def validated(self, step, subject):
        """Whether this training, with these weights, has this validation in its record."""
        try:
            rows = upload.read_rows(self.path)[0] if self.path.is_file() else []
        except OSError:
            return False
        history = []
        for row in filter(None, rows):
            if "resumed_from" in row:  # what came after that checkpoint belongs to another training
                history = [old for old in history if old["step"] <= row["resumed_from"]]
            elif "step" in row:
                history.append(row)
        return any(r["step"] == step and r.get("validation_of") == subject for r in history)

    def prepare(self, config, identity):
        path = self.output / upload.RUN
        if path.exists():
            upload.read_run(path)  # never replaced: what cannot be read may name a run
        else:
            name = config.logging.name or self.output.resolve().name
            run = {**destination(config), "id": secrets.token_hex(4), "name": name, "config": identity}
            upload.write_atomically(path, run)
        self.start()

    def start(self):
        command = [sys.executable, "-u", upload.__file__, str(self.output), "--follow"]
        with open(self.output / "upload.log", "ab") as log:
            self.uploads = subprocess.Popen(
                [*command, "--offline"] if self.offline else command,
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                start_new_session=True,  # Ctrl-C is for the training
            )

    def close(self):
        """Give the uploads a last chance, for CLOSE_SECONDS at most, and then end them.

        wandb's own service process has another session; it ends itself when the upload is gone.
        """
        if self.uploads is not None and not self.attempt("W&B", self.finish):
            self.logger.warning("Upload the rest with: python scalesr/upload.py %s", self.output)

    def finish(self):
        if self.uploads.poll() is not None:  # it died on the way: one more start
            self.start()
        try:
            self.uploads.communicate(b"finish\n", timeout=CLOSE_SECONDS)
            state = f"ended with code {self.uploads.returncode}"
        except subprocess.TimeoutExpired:
            state = f"did not finish within {CLOSE_SECONDS} s"
        finally:
            for number in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(self.uploads.pid, number)
                    self.uploads.wait(5)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    pass
        if self.uploads.returncode:
            raise RuntimeError(f"the upload {state}, see {self.output / 'upload.log'}")


class Audit(Logbook):
    """OUTPUT/ocr_audit/rank-N.jsonl: what the text and the OCR loss used, one line per micro-batch.

    Every process writes its own file. It is not uploaded, and is compared between runs by
    scripts/phase2/training/compare_audits.py. A resumed run first notes the step it continues.
    """

    def __init__(self, output, rank, logger, resumed_from=None):
        self.logger, self.path = logger, Path(output) / AUDIT / f"rank-{rank}.jsonl"
        self.what, self.recording = f"The record {AUDIT}/{self.path.name}", True
        self.recording = self.attempt(self.what, lambda: self.path.parent.mkdir(exist_ok=True))
        if resumed_from is not None:
            self.append({"resumed_from": resumed_from})
