"""Uploads the local record of a training run to Weights & Biases, in a process of its own.

    python scalesr/upload.py OUTPUT          # a run that has ended, or whose upload stopped

Training only writes OUTPUT/metrics.jsonl and pictures, and starts this script with --follow. It shares
nothing with the training but those files, a pipe that says when to finish, and its parent's process
id. Line n of the record is step n of the history at W&B, so the service itself knows what it has: every
start continues behind that, and nothing is sent twice. OUTPUT/wandb_delivered.json notes the last
complete delivery. Needs the standard library and wandb only.
"""

import os
import sys

if sys.path and os.path.realpath(sys.path[0]) == os.path.dirname(os.path.realpath(__file__)):
    del sys.path[0]  # the modules next to this script are not for the packages it imports

import argparse  # noqa: E402
import fcntl  # noqa: E402
import json  # noqa: E402
import select  # noqa: E402
import signal  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

RECORD, RUN, DELIVERED = "metrics.jsonl", "wandb_run.json", "wandb_delivered.json"
POLL_SECONDS = 2
RETRY_SECONDS = 60
LAST_SECONDS = 300  # how long it may go on when the training has finished or died
IDENTITY = ("entity", "project", "id")
# In such an environment wandb ignores the entity, the project and the id that it is given.
FOREIGN = ("WANDB_SWEEP_ID", "WANDB_SWEEP_PARAM_PATH", "WANDB_LAUNCH")


def foreign_context():
    return sorted(name for name, value in os.environ.items() if value and name.startswith(FOREIGN))


def write_atomically(path, content):
    path = Path(path)
    partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
    partial.write_text(json.dumps(content, indent=1) + "\n")
    os.replace(partial, path)


def read_rows(path, offset=0):
    """The complete lines from offset on, None for one that is damaged, and the offset behind them."""
    with open(path, "rb") as handle:
        handle.seek(offset)
        data = handle.read()
    data = data[: data.rfind(b"\n") + 1]
    rows = []
    for line in data.split(b"\n")[:-1]:
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        rows.append(row if isinstance(row, dict) else None)
    return rows, offset + len(data)


def read_run(path):
    """The destination of a run. Raises if the file is not there, damaged or incomplete."""
    run = json.loads(Path(path).read_text())
    if not isinstance(run, dict) or not all(isinstance(run.get(name), str) for name in IDENTITY):
        raise ValueError(f"{path} does not name a W&B run")
    return run


class Refused(Exception):
    """An upload that would go, or go on, to the wrong place. Not tried again."""


class Control:
    """When to finish: at once without --follow, else when the training says so or is gone.

    A thread watches for that whatever wandb is doing, and ends this process some time later.
    """

    def __init__(self, follow):
        self.finish, self.clean = threading.Event(), True
        if follow:
            threading.Thread(target=self.watch, args=(os.getppid(),), daemon=True).start()
        else:
            self.finish.set()

    def watch(self, parent):
        while True:
            ready, _, _ = select.select([0], [], [], 1)
            if ready or os.getppid() != parent:
                break
        self.clean = bool(ready and os.read(0, 100))  # an end without a word is a crash
        self.finish.set()
        time.sleep(LAST_SECONDS)
        print(f"not finished {LAST_SECONDS} s after the training ended: given up", flush=True)
        if os.getpgrp() == os.getpid():
            os.killpg(os.getpid(), signal.SIGKILL)
        os._exit(1)


def check_destination(output, destination):
    """The run file still names the run that this upload started with."""
    try:
        now = read_run(output / RUN)
    except (OSError, ValueError) as problem:
        raise Refused(f"{RUN} is gone or damaged ({problem})") from problem
    if any(now[name] != destination[name] for name in IDENTITY):
        raise Refused(f"{RUN} names another W&B run now")


def deliver(output, destination, offline, control):
    """Everything that the service does not have yet; with --follow also what is still to come."""
    import wandb

    context = wandb.setup().settings  # with what the settings files of the machine and the folder say
    if context.sweep_id or context.launch:
        raise Refused("the settings files of wandb put this run into a sweep or launch")
    check_destination(output, destination)
    run = wandb.init(
        entity=destination["entity"],
        project=destination["project"],
        id=destination["id"],
        name=destination["name"],
        config=destination["config"],
        resume="allow",
        mode="offline" if offline else "online",
        dir=str(output),
        settings=wandb.Settings(
            init_timeout=60, console="off", x_disable_stats=True, x_disable_machine_info=True
        ),
    )
    found = {name: getattr(run, name) for name in IDENTITY}
    if any(found[name] != destination[name] for name in IDENTITY):
        raise Refused(f"wandb opened {found} instead of the run in {RUN}; nothing was logged")
    run.define_metric("step")
    run.define_metric("*", step_metric="step")
    present = 0 if offline else run.step  # an offline copy always holds the whole record
    print(f"{run.entity}/{run.project}/{run.id}: {present} lines are there already", flush=True)
    number, offset, part = 0, 0, 1
    while True:
        finishing = control.finish.is_set()  # asked before reading, so that no line is missed
        rows, offset = read_rows(output / RECORD, offset) if (output / RECORD).is_file() else ([], 0)
        # Asked after reading: lines written for another destination come after the change of the file.
        check_destination(output, destination)
        for row in rows:
            if row is not None and "resumed_from" in row:
                part += 1
            elif row is not None and number >= present:
                run.log({**uploaded_values(row, output, wandb.Image), "part": part}, step=number)
            number += 1
        if finishing:
            break
        control.finish.wait(POLL_SECONDS)
    run.finish(exit_code=0 if control.clean else 1)
    note = {"lines": number, "offline": offline, "time": time.strftime("%F %T")}
    write_atomically(output / DELIVERED, {**note, **found})
    print(f"delivered: {number} lines", flush=True)


def uploaded_values(row, output, image):
    values = {name: value for name, value in row.items() if isinstance(value, (int, float))}
    if "validation_of" in row:
        values["validation/images"] = row["validation_of"]["images"]
    for name, (path, caption) in row.get("pictures", {}).items():
        if (output / path).is_file():
            values[name] = image(str(output / path), caption=caption)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("output", type=Path, help="The output folder of the training run")
    parser.add_argument("--follow", action="store_true", help="Used by the training itself")
    parser.add_argument(
        "--offline", action="store_true", help="Write to OUTPUT/wandb only; also with WANDB_MODE=offline"
    )
    args = parser.parse_args()
    output, control = args.output.resolve(), Control(args.follow)
    offline = args.offline or os.environ.get("WANDB_MODE") == "offline"
    if foreign_context():
        sys.exit(f"Unset {', '.join(foreign_context())}: wandb would send the run somewhere else")
    with open(output / "upload.lock", "w") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not args.follow:
                    sys.exit("Another upload of this run is still going on")
                control.finish.wait(POLL_SECONDS)
                time.sleep(0.1)
        destination = read_run(output / RUN)  # by now an earlier upload has let go of it
        while True:
            try:
                return deliver(output, destination, offline, control)
            except Refused as problem:
                sys.exit(f"upload refused: {problem}")
            except Exception as problem:
                print(f"upload failed: {type(problem).__name__}: {problem}", flush=True)
            if not args.follow:
                sys.exit(1)
            # The training ends this process when its time is up; until then every try may succeed.
            control.finish.wait(RETRY_SECONDS)
            time.sleep(5 if control.finish.is_set() else 0)


if __name__ == "__main__":
    main()
