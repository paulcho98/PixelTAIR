"""Logging and validation: they report on a training run and leave no trace in it."""

import contextlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from accelerate.state import GradientState
from omegaconf import OmegaConf
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from test_conditioning import patched, raises
from test_data import SATEXT, TEST_IDS, write_dataset
from test_trainer import cell, frozen_copy, read_log, working_directory
from tiny import ROOT
from tiny_training import small_networks, small_recognizer

import scalesr.trainer
from scalesr import logbook as logbook_module
from scalesr import upload
from scalesr import validation as validation_module
from scalesr.config import DEFAULTS, VALIDATION_DEFAULTS, check_report_options
from scalesr.data.satext import SATextDataset, read_ids, source_image
from scalesr.experiment import OPERATIONAL, flatten
from scalesr.losses.objectives import generator_losses
from scalesr.models import training as training_module
from scalesr.models.backbone import prompt_modules
from scalesr.models.training import initialise_weights, predict, training_model
from scalesr.models.weights import load_weights

DIRECTORY = tempfile.TemporaryDirectory()
# Nothing in these tests may reach the service or use a key that this machine has: the upload runs a
# stand-in, or the package itself offline.
os.environ.update(WANDB_ENTITY="nobody", WANDB_PROJECT="test", NETRC="/dev/null")
for unwanted in ("WANDB_API_KEY", "WANDB_MODE"):
    os.environ.pop(unwanted, None)
# The runs of the requirement: without text, localized text with the OCR loss, and the sentence without and with it.
RUNS = {
    "no_text": {},
    "bind_ocr_loss": {"ocr": 0.1, "mode": "branch", "visibility": "bind", "prompt_dropout": 0.2},
    "sentence": {"mode": "global_seq", "slot": "user", "prompt_dropout": 0.2},
    "sentence_ocr_loss": {"ocr": 0.1, "mode": "global_seq", "slot": "user", "prompt_dropout": 0.2},
}


def photos(trained=5):
    """Photo a: crop 0 is a test image, crops 1 and 2 are held out. The other photos are trained on."""
    folder = Path(DIRECTORY.name) / f"photos_{trained}"
    if folder.is_dir():
        return folder
    folder.mkdir()
    write_dataset(folder, 3 + trained)
    names = ["a_crop_0", "a_crop_1", "a_crop_2", *(f"{'bcdefghi'[n]}_crop_{n % 2}" for n in range(trained))]
    records = json.loads((folder / "restoration_dataset.json").read_text())
    renamed = {name: records[f"im_{number}"] for number, name in enumerate(names)}
    for number, name in enumerate(names):
        (folder / f"images/im_{number}.jpg").rename(folder / f"images/{name}.jpg")
    (folder / "restoration_dataset.json").write_text(json.dumps(renamed))
    (folder / "exclude.txt").write_text("a_crop_0\n")
    return folder


def inputs_of(folder):
    """The file with the validation inputs of a data set, and its hash."""
    path, threads = folder / "inputs.safetensors", torch.get_num_threads()
    if not path.is_file():
        torch.set_num_threads(1)
        try:
            validation_module.build_inputs(dataset_of(folder), path)
        finally:
            torch.set_num_threads(threads)
    images = {n: validation_module.from_levels(i) for n, i in load_file(path).items()}
    return str(path), validation_module.inputs_sha256(images)


def configured(kind, folder, steps=4, reports=False, **changes):
    config = cell("unused", steps=steps, **RUNS[kind])
    data = photos()
    config.paths.train_data, config.data.exclude_ids = str(data), str(data / "exclude.txt")
    config.paths.output_dir = str(Path(DIRECTORY.name) / folder)
    config.train.save_every = 2
    config.validation.inputs, config.validation.inputs_sha256 = inputs_of(data)
    if kind == "no_text":  # dropout draws from the generators that validation must not move
        config.train.init_weights, config.model.lora.dropout = None, 0.2
    if kind == "bind_ocr_loss":
        config.data.num_workers = 2
    if reports:
        config.logging.wandb, config.logging.offline, config.validation.every = True, True, 1
    for name, value in changes.items():
        OmegaConf.update(config, name.replace("__", "."), value)
    return config


STAND_IN = """
import json, os, random, sys, time
from pathlib import Path
from types import SimpleNamespace

store, trouble = Path(os.environ["STAND_IN"]), os.environ.get("TROUBLE", "").split()
Settings = SimpleNamespace

def Image(path, caption):
    return ["picture", len(Path(path).read_bytes()) > 0, caption]

def happens(name):
    "NAME: always; NAME:2: the first two times"
    for each in trouble:
        what, _, times = each.partition(":")
        if what == name:
            log = store / f"{name}.count"
            seen = len(log.read_text()) if log.is_file() else 0
            log.write_text("x" * (seen + 1))
            return not times or seen < int(times)
    return False

class Run:
    def __init__(self, **options):
        for name in ("entity", "project", "id"):
            setattr(self, name, options[name])
        self.path = store / f"{self.entity}.{self.project}.{self.id}.json"
        self.data = json.loads(self.path.read_text()) if self.path.is_file() else {"rows": [], "starts": []}
        options["settings"] = vars(options["settings"])
        self.data["starts"].append({**options, "pid": os.getpid(), "key": os.environ.get("WANDB_API_KEY")})
        self.step = self.data["rows"][-1][0] + 1 if self.data["rows"] else 0
        self.save()
    def save(self):
        self.path.write_text(json.dumps(self.data))
    def define_metric(self, *args, **options):
        self.data.setdefault("metrics", []).append([args, options])
    def log(self, values, step):
        random.random()
        if happens("hang_log"):
            time.sleep(1000)
        if happens("die"):
            os._exit(3)
        assert step >= self.step
        self.step = step
        self.data["rows"].append([step, values])
        self.save()
    def finish(self, exit_code):
        if happens("hang_finish"):
            time.sleep(1000)
        if happens("no_finish"):
            raise ConnectionError("no finish")
        self.data["exit_code"] = exit_code
        self.save()

def setup():
    return SimpleNamespace(settings=SimpleNamespace(sweep_id=None, launch=False))

def init(**options):
    if happens("hang_init"):
        time.sleep(1000)
    if happens("wait_init"):
        (store / "waiting").touch()
        while not (store / "go").exists():
            time.sleep(0.05)
    for name in ("entity", "project", "id"):
        if happens(f"other_{name}"):
            options[name] = "elsewhere"
    if happens("no_init"):
        raise ConnectionError("no init")
    return Run(**options)
"""


@contextlib.contextmanager
def service(trouble=""):
    """Uploads go to a stand-in for wandb and its service, which keeps runs in files."""
    with tempfile.TemporaryDirectory(dir=DIRECTORY.name) as folder:
        (Path(folder) / "wandb.py").write_text(STAND_IN)
        with patched_environment(PYTHONPATH=folder, STAND_IN=folder, TROUBLE=trouble):
            yield Path(folder)


def uploaded(folder):
    """The only run that the service has."""
    (path,) = folder.glob("*.json")
    return json.loads(path.read_text())


@contextlib.contextmanager
def patched_environment(**values):
    before = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in before.items():
            os.environ.pop(name)
            if value is not None:
                os.environ[name] = value


def plain(instances):
    return instances and [
        [{"text": item["text"], "polygon": np.asarray(item["polygon"]).tolist()} for item in items]
        for items in instances
    ]


def trained(config, resume=False):
    """Run the trainer and return the inputs of every micro-batch."""
    small_networks()
    batches, step = [], scalesr.trainer.predict

    def watched(model, ids, lq, hq, instances=None):
        batches.append([*frozen_copy([lq, hq]), json.dumps(plain(instances))])
        return step(model, ids, lq, hq, instances)

    with patched(scalesr.trainer, "predict", watched):
        scalesr.trainer.train(config, resume)
    return batches


def rows(config):
    path = Path(config.paths.output_dir) / "metrics.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def validated(config):
    return [row["step"] for row in rows(config) if "validation/seconds" in row]


def result(config):
    """Everything that training leaves behind: weights, EMA, optimizers, random numbers, log."""
    folder, content = Path(config.paths.output_dir), {}
    for path in sorted([*folder.glob("state/*/*"), *folder.glob("weights/*")]):
        name = str(path.relative_to(folder))
        if path.suffix == ".pt":
            content[name] = frozen_copy(torch.load(path, weights_only=False))
        elif path.suffix == ".safetensors":  # the order of the metadata in the file is random
            with safe_open(path, "pt") as file:
                content[name] = [frozen_copy(load_file(path)), sorted((file.metadata() or {}).items())]
        else:
            content[name] = path.read_bytes()
    lines = (folder / "train.log").read_text().splitlines()
    content["train.log"] = [line for line in lines if line.startswith("step=")]
    return content


def same(first, second):
    assert first.keys() == second.keys(), first.keys() ^ second.keys()
    different = [name for name in first if repr(first[name]) != repr(second[name])]
    assert not different, f"reports changed the training: {different}"


def check_untouched(kind):
    """With validation, and with the real wandb uploading offline while images are degraded."""
    quiet, loud = configured(kind, f"{kind}_off"), configured(kind, f"{kind}_on", reports=True)
    before, busy = trained(quiet), []
    with watched_uploads(busy):
        assert before == trained(loud), "reports changed the training samples"
    same(result(quiet), result(loud))
    assert len(result(quiet)["train.log"]) == 4
    assert not (Path(quiet.paths.output_dir) / "metrics.jsonl").exists()
    assert busy and all(busy), "the upload did not run during the training"
    assert sys.modules["wandb"] is None, "the training process has imported wandb"
    # The same with a stop after step 2.
    parts = {}
    for name, reports in (("off", False), ("on", True)):
        halves = [configured(kind, f"{kind}_{name}_resumed", steps, reports) for steps in (2, 4)]
        parts[name] = [trained(halves[0]), trained(halves[1], resume=True), result(halves[1])]
    assert parts["off"][:2] == parts["on"][:2], "reports changed the samples of a resumed run"
    same(parts["off"][2], parts["on"][2])
    assert validated(loud) == [0, 1, 2, 3, 4]
    for config, starts in ((loud, 1), (halves[1], 2)):
        folder = Path(config.paths.output_dir)
        note = json.loads((folder / upload.DELIVERED).read_text())
        assert note["lines"] == len(rows(config)) and note["offline"]
        assert len(list(folder.glob("wandb/offline-run-*"))) == starts


@contextlib.contextmanager
def watched_uploads(busy):
    """Notes at every training step whether the upload is running."""
    books, step = [], scalesr.trainer.generator_losses

    class Watched(logbook_module.Logbook):
        def __init__(self, *args):
            super().__init__(*args)
            books.append(self)

    def losses(*args):
        busy.append(books[0].uploads.poll() is None)
        return step(*args)

    with patched(scalesr.trainer, "Logbook", Watched), patched(scalesr.trainer, "generator_losses", losses):
        yield


def test_reports_leave_a_run_without_text_unchanged():
    check_untouched("no_text")


def test_reports_leave_a_run_with_text_and_ocr_unchanged():
    check_untouched("bind_ocr_loss")


def test_reports_leave_a_run_with_sentences_unchanged():
    check_untouched("sentence")


def test_reports_leave_a_run_with_sentences_and_ocr_unchanged():
    check_untouched("sentence_ocr_loss")


def in_two_processes(config, name):
    """(result, per rank what recorded() kept) of a run started with torch.distributed.run."""
    config.data.num_workers, config.data.batch_size = 0, 1
    config.paths.train_data = str(photos(8))  # whole windows of two micro-batches on each rank
    config.validation.inputs, config.validation.inputs_sha256 = inputs_of(photos(8))
    if config.text.mode != "none" and config.text.prompt_device is None and config.validation.every:
        config.text.prompt_device = ["cpu", "cpu"]
    path = Path(DIRECTORY.name) / f"{name}.yaml"
    OmegaConf.save(config, path)
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2"]
    environment = {**os.environ, "ACCELERATE_USE_CPU": "true", "OMP_NUM_THREADS": "4"}
    script = Path(__file__).with_name("tiny_training.py")
    subprocess.run([*command, str(script), str(path)], check=True, env=environment)
    ranks = [torch.load(f"{path}.{rank}.pt", weights_only=False) for rank in range(2)]
    for rank in ranks:
        rank["batches"] = [[lq, hq, json.dumps(plain(items))] for lq, hq, items in rank["batches"]]
        rank["supervised"] = None
    return result(config), frozen_copy(ranks)


def test_two_processes_with_reports():
    """Only the main process reports, and neither process trains differently."""
    quiet, loud = (
        configured("bind_ocr_loss", f"ddp_{every}", steps=2, reports=bool(every)) for every in (0, 1)
    )
    first, second = in_two_processes(quiet, "ddp_0"), in_two_processes(loud, "ddp_1")
    same(first[0], second[0])
    assert first[1] == second[1]
    assert [row["step"] for row in rows(loud) if "train/perceptual" in row] == [1, 2]
    assert validated(loud) == [0, 1, 2]
    folder = Path(loud.paths.output_dir)
    assert json.loads((folder / upload.DELIVERED).read_text())["lines"] == len(rows(loud)) == 5
    assert len(list(folder.glob("wandb/offline-run-*"))) == 1


def test_values_of_a_step_are_means():
    """Every logged value is the mean over the micro-batches; train.log keeps the last of them."""
    config, seen = configured("bind_ocr_loss", "means", logging__wandb=True), []
    config.train.warmup_steps, rates = 3, []
    window, losses = [], scalesr.trainer.generator_losses

    def watched(*args):
        total, items = losses(*args)
        window.append({n: v.item() for n, v in {**items, "generator_total": total}.items()})
        window[-1]["images"] = len(args[0])
        if GradientState().sync_gradients:
            seen.append(list(window))
            window.clear()
        return total, items

    def optimizers(*args):
        result = original(*args)
        result[2].register_step_pre_hook(lambda optimizer, *rest: rates.append(optimizer.param_groups[0]["lr"]))
        return result

    original = scalesr.trainer.optimizers
    with (
        service() as folder,
        patched(scalesr.trainer, "generator_losses", watched),
        patched(scalesr.trainer, "optimizers", optimizers),
    ):
        trained(config)
        sent = uploaded(folder)["rows"]
    steps, last = rows(config), read_log(config)
    # Five images in batches of two: the second and the fourth step are a single micro-batch of one.
    assert len(steps) == len(last) == 4 and [len(batches) for batches in seen] == [2, 1, 2, 1]
    assert rates == [row["train/learning_rate"] for row in steps] and rates[0] == 0 < rates[1] < rates[2]
    for row, logged, batches in zip(steps, last, seen):
        images = sum(batch.pop("images") for batch in batches)
        for name, value in batches[-1].items():
            mean = sum(batch[name] for batch in batches) / len(batches)
            assert abs(row[f"train/{name}"] - mean) < 1e-6, name
            assert abs(logged[name] - value) <= 1e-5 * abs(value), name
        assert row["speed/seconds_per_step"] > 0
        assert abs(row["speed/images_per_second"] * row["speed/seconds_per_step"] - images) < 1e-6
        assert {"train/discriminator_total", "train/ocr_count", "train/ocr_ce"} <= row.keys()
    assert abs(seen[0][0]["generator_total"] - seen[0][1]["generator_total"]) > 1e-3
    assert sent == [[number, {**row, "part": 1}] for number, row in enumerate(steps)]


def logger_with(messages):
    logger = logging.Logger("reports")
    logger.handle = lambda record: messages.append(record.getMessage())
    return logger


def uploaded_by_hand(path, *arguments):
    command = [sys.executable, upload.__file__, str(path), *arguments]
    return subprocess.run(command, capture_output=True, text=True)


def options_for(folder, **options):
    path = Path(DIRECTORY.name) / folder
    path.mkdir(exist_ok=True)
    config = OmegaConf.create({"paths": {"output_dir": str(path)}, "logging": DEFAULTS["logging"]})
    config.logging = {**config.logging, "wandb": True, **options}
    return config


def opened(folder, steps=(1, 2), resumed_from=None, pause=0, **options):
    """A logbook of its own, closed after its entries: (its folder, messages, seconds to close)."""
    config, messages = options_for(folder, **options), []
    book = logbook_module.Logbook(config, {"seed": 1}, logger_with(messages), resumed_from)
    for step in steps:
        book.add(step, {"train/x": step / 2})
        time.sleep(pause)
    start = time.perf_counter()
    book.close()
    assert book.uploads.poll() is not None
    return Path(config.paths.output_dir), messages, time.perf_counter() - start


def test_uploads_are_named_and_continued():
    """Line n of the record is step n at the service, over any number of starts."""
    with service() as folder, patched_environment(WANDB_API_KEY="the owner's"):
        path, messages, _ = opened("named", entity="team", project="PixelTAIR")
        opened("named", (2, 3), resumed_from=1, entity="team", project="PixelTAIR")
        run, info = uploaded(folder), json.loads((path / upload.RUN).read_text())
        assert not messages and [start["id"] for start in run["starts"]] == [info["id"]] * 2
        first = run["starts"][0]
        assert (first["entity"], first["project"], first["name"]) == ("team", "PixelTAIR", "named")
        assert first["resume"] == "allow" and first["mode"] == "online" and first["config"] == {"seed": 1}
        assert first["dir"] == str(path.resolve()) and first["key"] == "the owner's"
        assert first["settings"]["console"] == "off" and first["settings"]["init_timeout"] <= 60
        assert first["settings"]["x_disable_stats"] and first["settings"]["x_disable_machine_info"]
        assert [["*"], {"step_metric": "step"}] in run["metrics"] and run["exit_code"] == 0
        # Line 2 is the note that the run was resumed after step 1.
        wanted = [[0, 1, 1], [1, 2, 1], [3, 2, 2], [4, 3, 2]]
        assert [[n, row["step"], row["part"]] for n, row in run["rows"]] == wanted
        note = json.loads((path / upload.DELIVERED).read_text())
        assert note["lines"] == 5 and note["id"] == info["id"] and not note["offline"]
        # By hand, for a run that has ended: nothing is sent twice.
        by_hand = uploaded_by_hand(path)
        assert by_hand.returncode == 0 and "5 lines" in by_hand.stdout
        assert uploaded(folder)["rows"] == run["rows"]
    with service() as folder:
        other = opened("other")[0]
        assert uploaded(folder)["starts"][0]["entity"] == "nobody"  # from the environment
        assert uploaded(folder)["starts"][0]["name"] == "other"
        assert json.loads((other / upload.RUN).read_text())["id"] != info["id"]


def test_upload_failures():
    """Outages, a dead and a hanging upload: training ends in time, and the rest can be sent later."""
    with patched(logbook_module, "CLOSE_SECONDS", 15):
        for trouble in ("no_init:1", "no_finish:1", "die:1"):
            with service(trouble) as folder:
                path, messages, _ = opened(f"trouble_{trouble[:-2]}", pause=2 if trouble == "die:1" else 0)
                assert not messages, (trouble, messages)
                assert [row["step"] for _, row in uploaded(folder)["rows"]] == [1, 2], trouble
    with patched(logbook_module, "CLOSE_SECONDS", 3):
        for trouble in ("no_init", "hang_init", "hang_log", "hang_finish"):
            with service(trouble) as folder:
                path, messages, seconds = opened(f"lasting_{trouble}")
                assert seconds < 15 and len(messages) == 2, (trouble, seconds, messages)
                assert "training goes on" in messages[0] and "upload.log" in messages[0]
                assert messages[1] == f"Upload the rest with: python scalesr/upload.py {path}"
                assert [row["step"] for row in upload.read_rows(path / upload.RECORD)[0]] == [1, 2]
                assert not (path / upload.DELIVERED).exists()
                with patched_environment(TROUBLE=""):
                    assert uploaded_by_hand(path).returncode == 0
                assert [row["step"] for _, row in uploaded(folder)["rows"]] == [1, 2], trouble


def test_upload_outlives_a_dead_training_for_a_while():
    """A training that is killed: its upload sends what is there and marks the run as crashed."""
    config = options_for("killed")
    path = Path(config.paths.output_dir)
    OmegaConf.save(config, path / "config.yaml")
    code = """
        import logging, os, signal, sys
        from omegaconf import OmegaConf
        from scalesr.logbook import Logbook
        book = Logbook(OmegaConf.load(sys.argv[1]), {}, logging.getLogger())
        book.add(1, {"train/x": 1.0})
        os.fork() or signal.pause()  # like a worker of the data loader, which holds the pipe as well
        os.kill(os.getpid(), signal.SIGKILL)
    """
    with service() as folder:
        environment = {**os.environ, "PYTHONPATH": f"{os.environ['PYTHONPATH']}:{ROOT}"}
        command = [sys.executable, "-c", textwrap.dedent(code), str(path / "config.yaml")]
        killed = subprocess.Popen(command, env=environment, start_new_session=True)
        try:
            assert killed.wait(60) < 0
            until = time.monotonic() + 30
            while not (path / upload.DELIVERED).is_file() and time.monotonic() < until:
                time.sleep(0.2)
            assert uploaded(folder)["exit_code"] == 1 and len(uploaded(folder)["rows"]) == 1
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(killed.pid, 9)


def test_reports_that_cannot_be_written():
    """A full disk, or a damaged last line: one message each, and the training is complete."""
    config, messages = configured("no_text", "full", steps=2, validation__every=1), []
    build = logbook_module.Logbook.write

    def full(self, row):
        if row["step"] == 1:
            raise OSError(28, "No space left on device")
        build(self, row)

    def no_picture(self, *args, **options):
        raise OSError(28, "No space left on device")

    warned = logging.getLogger("scalesr").warning
    with (
        patched(logbook_module.Logbook, "write", full),
        patched(validation_module.Image.Image, "save", no_picture),
        patched(logging.getLogger("scalesr"), "warning", lambda text, *args: messages.append(text % args) or warned(text, *args)),
    ):
        trained(config)
    assert len(read_log(config)) == 2 and (Path(config.paths.output_dir) / "weights/ema-step-0002.safetensors").is_file()
    assert [row["step"] for row in rows(config)] == [0]
    messages = [message for message in messages if "training goes on" in message]
    assert len(messages) == 2 and "pictures" in messages[0] and "metrics.jsonl" in messages[1], messages
    # An interrupted write.
    path = Path(DIRECTORY.name) / "damaged"
    path.mkdir()
    (path / upload.RECORD).write_text('{"step": 1, "a": 1}\n{"step": 2, "a"')
    assert upload.read_rows(path / upload.RECORD) == ([{"step": 1, "a": 1}], 20)
    book = logbook_module.Logbook(options_for("damaged", wandb=False), {}, logger_with(messages))
    assert not book.validated(2, None)
    book.add(3, {"a": 3})
    assert upload.read_rows(path / upload.RECORD)[0] == [{"step": 1, "a": 1}, None, {"step": 3, "a": 3}]
    # The run id cannot be written: no upload, but a record.
    with patched(upload, "write_atomically", no_picture):
        messages.clear()
        book = logbook_module.Logbook(options_for("no_id"), {}, logger_with(messages))
        book.add(1, {})
        book.close()
    assert book.uploads is None and len(messages) == 1 and book.path.is_file()


def refused_before_loading(config, message, resume=False, kind=ValueError):
    def loaded(config):
        raise AssertionError("The model was loaded")

    with patched(scalesr.trainer, "training_model", loaded):
        try:
            trained(config, resume)
        except kind as error:
            assert message in str(error), error
        else:
            raise AssertionError(f"Accepted: {message}")


def test_where_a_run_is_logged():
    """This machine has the key of somebody else: a run says where it belongs, and stays there."""
    config = configured("no_text", "account", logging__wandb=True)
    for name in ("entity", "project"):
        variable = f"WANDB_{name.upper()}"
        value = os.environ.pop(variable)
        try:
            refused_before_loading(config, f"logging.{name}=... or the environment variable {variable}")
            config.logging[name] = "given"
            logbook_module.check_logging(config)
            config.logging[name] = None
        finally:
            os.environ[variable] = value
    for variable in ("WANDB_SWEEP_ID", "WANDB_LAUNCH", "WANDB_LAUNCH_QUEUE_NAME"):
        with patched_environment(**{variable: "x"}):
            refused_before_loading(config, f"sweep or launch ({variable})")
            by_hand = uploaded_by_hand(".")
            assert by_hand.returncode and variable in by_hand.stderr
    assert not Path(config.paths.output_dir).exists()
    with service():
        path = opened("stays")[0]
        config = options_for("stays")
        logbook_module.check_logging(config, resume=True)
        config.logging.project = "elsewhere"
        raises(lambda: logbook_module.check_logging(config, resume=True), "project: test -> elsewhere")
        (path / upload.RUN).rename(path / "earlier_run.json")
        logbook_module.check_logging(config, resume=True)


def test_missing_package_is_reported_at_the_start():
    config = configured("no_text", "missing", logging__wandb=True)
    with patched(logbook_module, "PathFinder", SimpleNamespace(find_spec=lambda name: None)):
        refused_before_loading(config, "Training has not started", kind=RuntimeError)
    assert not Path(config.paths.output_dir).exists()


def test_training_process_never_has_wandb():
    """Not even through accelerate, which imports it where it is installed."""
    environment = {**os.environ, "PYTHONPATH": f"{ROOT}:{ROOT / 'tests/pixeltair'}"}
    for module in ("scalesr.trainer", "train", "gpu_training", "tiny_training"):
        code = f"import {module}, sys; print([m for m, x in sys.modules.items() if m.startswith('wandb') and x])"
        found = subprocess.run([sys.executable, "-c", code], env=environment, capture_output=True, text=True)
        assert found.stdout.strip().splitlines()[-1] == "[]", (module, found.stdout, found.stderr)


def dataset_of(folder):
    return SATextDataset(folder, ROOT / "configs/degradation.yaml", folder / "exclude.txt")


def validation_of(config, output="validation"):
    small_networks()
    config.paths.output_dir = str(Path(DIRECTORY.name) / output)
    perceptual = scalesr.trainer.HaarDISTS(None, 1.0, 16, 8)
    recognizer = small_recognizer(None, "cpu")
    cards, path = [torch.device("cpu")], Path(config.paths.output_dir)
    inputs = validation_module.load_inputs(config.validation.inputs, config.validation.inputs_sha256)
    return validation_module.Validation(
        config, dataset_of(photos()), inputs, recognizer, perceptual, cards, path
    )


def test_validation_images():
    """Crops of the test photos that are neither test images nor training images."""
    dataset = dataset_of(photos())
    assert sorted(dataset.held_out) == ["a_crop_1", "a_crop_2"] and "b_crop_0" in dataset.ids
    assert [item["text"] for item in dataset.held_out["a_crop_2"]] == ["HELLO", "a much longer string"]
    config = configured("no_text", "unused")
    first = validation_of(config)
    assert first.ids == ["a_crop_1", "a_crop_2"] and first.texts == ["HELLO"] * 2
    assert not torch.equal(first.inputs[0], first.targets[0])
    config.validation.images = 1
    assert validation_of(config).ids == ["a_crop_1"]
    # The file: the same whatever the random state, one thread only, and refused with another hash.
    given, sha256 = config.validation.inputs, config.validation.inputs_sha256
    path, threads = photos() / "again.safetensors", torch.get_num_threads()
    torch.seed()
    raises(lambda: validation_module.build_inputs(dataset, path), "single CPU thread")
    torch.set_num_threads(1)
    try:
        assert validation_module.build_inputs(dataset, path) == sha256
        raises(lambda: validation_module.build_inputs(dataset, path), "exists")
    finally:
        torch.set_num_threads(threads)
    assert path.read_bytes() == Path(given).read_bytes()
    changed = load_file(path)
    changed["a_crop_2"][0, 0, 0] ^= 1
    save_file(changed, path)
    config = configured("no_text", "wrong_inputs", validation__every=1, validation__inputs=str(path))
    refused_before_loading(config, "other validation inputs than validation.inputs_sha256")
    with patched(validation_module, "load_inputs", lambda *args: {"a_crop_1": first.inputs[0]}):
        raises(lambda: validation_of(configured("no_text", "unused")), "not made from the held-out images")
    if not (SATEXT / "restoration_dataset.json").is_file():
        print(f"skipped: no {SATEXT}")
        return
    real = SATextDataset(SATEXT, ROOT / "configs/degradation.yaml", TEST_IDS)
    test, held = set(read_ids(TEST_IDS)), set(real.held_out)
    assert len(held) == 152 and not held & test and not held & set(real.ids)
    assert {source_image(name) for name in held} <= {source_image(name) for name in test}
    usable = [first.ocr.usable(item) for items in real.held_out.values() for item in items]
    assert (len(usable), sum(usable)) == (325, 311)
    shared = ROOT / VALIDATION_DEFAULTS["inputs"]
    if shared.is_file():
        assert validation_module.load_inputs(shared, VALIDATION_DEFAULTS["inputs_sha256"]).keys() == held


def test_validation_measures_the_chosen_weights():
    """EMA and trained weights, with and without text, against forwards of the test's own."""
    config = configured("sentence", "measured")
    validation = validation_of(config, "measured")
    model, ids = training_model(config)
    initialise_weights(model, config)
    modes = [module.training for module in model.modules()]
    assert len(set(modes)) == 2
    parameters = [p for p in model.parameters() if p.requires_grad]
    ema = SimpleNamespace(shadow=[p.detach() * 0.5 for p in parameters])
    before = [(p.data.data_ptr(), p.detach().clone()) for p in parameters]
    buffers = {name: id(b) for name, b in model.named_buffers()}
    shadow = [value.clone() for value in ema.shadow]
    state = torch.get_rng_state()
    values, pictures = validation(model, ids, parameters, ema, 7)
    assert torch.equal(state, torch.get_rng_state())
    assert modes == [module.training for module in model.modules()]
    assert buffers == {name: id(b) for name, b in model.named_buffers()}
    for parameter, (where, old) in zip(parameters, before):
        assert parameter.data.data_ptr() == where and torch.equal(parameter, old)
        assert parameter.grad is None and parameter.requires_grad
    assert all(torch.equal(a, b) for a, b in zip(ema.shadow, shadow))

    model.eval()
    discriminator = scalesr.trainer.HaarDiscriminator(None)
    for name in ("trained", "ema"):
        if name == "ema":
            for parameter in parameters:
                parameter.data.mul_(0.5)
        for condition in ("no_text", "with_text"):
            totals, outputs = {}, []
            for low, target, items in zip(validation.inputs, validation.targets, validation.instances):
                given = [items] if condition == "with_text" else None
                with torch.no_grad():
                    output, auxiliary = predict(model, ids, low[None], target[None], given)
                    others = (validation.perceptual, discriminator, (0, 0), config.loss)
                    _, terms = generator_losses(output, target[None], None, auxiliary, *others)
                outputs.append(output[0])
                for key in ("perceptual", "low_l1", "ves"):
                    totals[key] = totals.get(key, 0) + terms[key].item() / 2
            prefix = f"validation/{name}_weights/{condition}"
            for key, total in totals.items():
                assert abs(values[f"{prefix}/loss_{key}"] - total) < 1e-6 * max(1, total), (prefix, key)
            error = [((o.clamp(-1, 1) - t) / 2).square().mean() for o, t in zip(outputs, validation.targets)]
            wanted = sum(-10 * e.log10().item() for e in error) / 2
            assert abs(values[f"{prefix}/psnr"] - wanted) < 1e-3
    found = {name.split("/")[1] for name in values if "/psnr" in name}
    assert found == {"input", "ema_weights", "trained_weights"}
    psnrs = [value for name, value in values.items() if name.endswith("/psnr")]
    assert len(set(psnrs)) == 5, "weights or conditions that give the same output"
    path, caption = pictures["validation_images/a_crop_1"]
    assert caption == (
        "input | ema weights, no text | ema weights, with text | trained weights, no text | "
        "trained weights, with text | ground truth"
    )
    with validation_module.Image.open(path) as image:
        assert image.size == (6 * 512, 512) and path.parent.name == "step-0007"
    config.validation.weights = "ema"
    now = [p.detach().clone() for p in parameters]
    ema.shadow = [value * 3 for value in now]
    values, _ = validation(model, ids, parameters, ema, 8)
    assert not any("trained_weights" in name for name in values)
    assert all(torch.equal(p, old) for p, old in zip(parameters, now))


def test_validation_of_a_run_is_that_of_its_files():
    """The last validation of a run describes the weights that the run has saved."""
    for kind in ("bind_ocr_loss", "sentence_ocr_loss"):
        check_validation_of(kind)


def check_validation_of(kind):
    config = configured(kind, f"files_{kind}", steps=2, validation__every=2)
    trained(config)
    last = [row for row in rows(config) if "validation/seconds" in row][-1]
    validation = validation_of(configured(kind, f"again_{kind}"), f"again_{kind}")
    for name, path in (("ema", "weights/ema-step-0002"), ("trained", "state/step-0002/model")):
        model, ids = training_model(config)
        file = Path(config.paths.output_dir) / f"{path}.safetensors"
        load_weights(file, model, model.get_base_model().ves)
        model.eval()
        with torch.no_grad():
            _, scores = validation.measure(model, ids, True)
        for key, value in scores.items():
            assert abs(last[f"validation/{name}_weights/with_text/{key}"] - value) < 1e-5, (name, key)
        assert {"loss_ocr_ce", "loss_ocr_feat"} <= scores.keys()


def scores_of(row):
    kept = {k: v for k, v in row.items() if k.startswith("validation/") or k == "validation_of"}
    return {k: v for k, v in kept.items() if "seconds" not in k and "memory" not in k}


def test_validations_of_a_resumed_run():
    """Reused only for the same weights and settings; otherwise measured again, with the same result."""
    config = configured("no_text", "history", steps=3, validation__every=1)
    trained(config)
    whole = {row["step"]: row for row in rows(config) if "validation/seconds" in row}
    folder = Path(config.paths.output_dir)
    pictures = {path: path.read_bytes() for path in folder.glob("validation/*/*.jpg")}
    assert len(pictures) == 4 * 2
    record = folder / upload.RECORD
    assert sorted(whole) == [0, 1, 2, 3]
    # Back to the checkpoint of step 2: its validation still holds, that of step 3 does not.
    for path in (folder / "state/step-0003").iterdir():
        path.unlink()
    (folder / "state/step-0003").rmdir()
    config.train.max_steps = 4
    trained(config, resume=True)
    assert validated(config) == [0, 1, 2, 3, 3, 4] and {"resumed_from": 2} in rows(config)
    # Interrupted between checkpoint and validation: made up for, with what it would have been.
    lines = record.read_text().splitlines()
    kept = [line for line in lines if json.loads(line).get("step") != 4 or "validation/seconds" not in line]
    last = next(json.loads(line) for line in lines if line not in kept)
    record.write_text("\n".join(kept) + "\n")
    config.train.max_steps = 4
    trained(config, resume=True)
    assert validated(config) == [0, 1, 2, 3, 3, 4]
    repeated = [row for row in rows(config) if "validation/seconds" in row][-1]
    assert scores_of(repeated) == scores_of(last)
    # Other settings: another measurement.
    config.validation.weights = "ema"
    trained(config, resume=True)
    assert validated(config) == [0, 1, 2, 3, 3, 4, 4]
    trained(config, resume=True)
    assert validated(config) == [0, 1, 2, 3, 3, 4, 4]
    # A continuation without reports leaves the record of other weights behind.
    subject = repeated["validation_of"]
    # G2T-REP-R2-04: every record keeps the pictures it was written with.
    assert all(path.read_bytes() == content for path, content in pictures.items())
    shown = [row["pictures"] for row in rows(config) if "validation/seconds" in row]
    files = [path for row in shown for path, _ in row.values()]
    assert len(files) == len(set(files)) == 7 * 2 and all((folder / path).is_file() for path in files)
    assert {Path(path).parent.name for path in files} >= {"step-0003", "step-0003.2", "step-0004.3"}
    for row in shown:
        for path, caption in row.values():
            with validation_module.Image.open(folder / path) as image:
                assert image.size[0] == 512 * len(caption.split(" | "))
    book = logbook_module.Logbook(options_for("history", wandb=False), {}, logging.getLogger())
    assert book.validated(4, subject) and not book.validated(4, {**subject, "model": "other"})
    assert not book.validated(4, {**subject, "inputs": "other"})


def test_scores():
    distance = validation_module.edit_distance
    cases = (("", "", 0), ("abc", "abc", 0), ("", "abc", 3), ("kitten", "sitting", 3), ("AB", "ab", 2))
    assert all(distance(a, b) == distance(b, a) == wanted for a, b, wanted in cases)
    scores = validation_module.text_scores(["HELLO", "wold", "x"], ["HELLO", "world", "X"])
    assert abs(scores["word_accuracy"] - 1 / 3) < 1e-9
    assert abs(scores["character_error_rate"] - 2 / 11) < 1e-9
    target = torch.zeros(3, 8, 8)
    output = target.clone()
    output[:, 2:4, 2:6] = 0.2  # 0.1 of the range, in a box
    mask = validation_module.box_mask([np.array([[2, 2], [5, 2], [5, 3], [2, 3]])], (8, 8))
    assert mask.sum() == 8 and abs(validation_module.psnr(output, target, mask) - 20) < 1e-4
    assert abs(validation_module.psnr(output, target) - (20 + 10 * np.log10(8))) < 1e-4
    assert abs(validation_module.psnr(target + 9, target + 1) - 100) < 1e-3  # outputs are clamped


def test_report_options():
    config = configured("no_text", "options")
    assert not config.logging.wandb and config.validation.every == 0
    leaves = flatten(OmegaConf.to_container(config, resolve=True))
    reports = {name for name in leaves if name.startswith(("logging.", "validation."))}
    assert len(reports) == 11 and reports <= set(OPERATIONAL)  # may change when a run is resumed
    check_report_options(config)
    config.validation.every = 250
    check_report_options(config)
    for name, value in (
        ("validation.every", -1),
        ("validation.every", 2.5),
        ("validation.images", 0),
        ("validation.pictures", True),
        ("validation.weights", "raw"),
        ("validation.inputs", "missing.safetensors"),
        ("logging.wandb", "false"),
        ("logging.offline", 1),
        ("data.exclude_ids", None),
        ("data.kind", "hfaid"),
        ("loss.ocr.checkpoint", "missing.pt"),
        ("logging.wnadb", True),
    ):
        wrong = OmegaConf.create(OmegaConf.to_container(config))
        OmegaConf.update(wrong, name, value)
        raises(lambda: check_report_options(wrong), "logging" if "logging" in name else "validation")


def test_prompt_devices_per_process():
    """Which card every process gets, and the placements that are refused before anything is loaded."""

    def placed(given, processes, count=8, mode="branch", generator="cuda"):
        config = OmegaConf.create({"text": {"mode": mode, "prompt_device": given}})
        with patched(torch.cuda, "device_count", lambda: count):
            return [
                training_module.own_prompt_device(
                    config, rank, processes, torch.device(generator, rank if generator == "cuda" else 0)
                )
                for rank in range(processes)
            ]

    def cards(*numbers):
        return [torch.device("cuda", number) for number in numbers]

    assert placed([], 2, mode="none") == [None] * 2
    assert placed(None, 4) == [None] * 4 and placed(["cuda:4"], 2, mode="none") == [None] * 2
    assert placed("cuda:1", 1) == placed(["cuda:1"], 1) == cards(1) and placed("cuda:0", 1) == cards(0)
    assert placed(["cuda:4", "cuda:5", "cuda:6", "cuda:7"], 4) == cards(4, 5, 6, 7)
    assert placed(["cuda:4", "cuda:4", "cuda:5", "cuda:5"], 4, 6) == cards(4, 4, 5, 5)
    assert placed(["cuda:0", "cuda:1"], 2, 2) == cards(0, 1)
    assert placed(["cpu", "cpu"], 2, 0, generator="cpu") == [torch.device("cpu")] * 2
    for given, processes, count, message in (
        ("cuda:4", 4, 8, "1 devices for 4 processes"),
        ([], 2, 8, "0 devices for 2 processes"),
        ([], 1, 8, "0 devices for 1 processes"),
        (["cuda:4", "cuda:5"], 4, 8, "2 devices for 4 processes"),
        (["cuda:1", "cuda:2"], 1, 8, "2 devices for 1 processes"),
        (["cuda:2", "cuda:0"], 2, 8, "process 1 gets cuda:0, which holds the generator of process 0"),
        (["cuda:1", "cuda:2"], 2, 8, "process 0 gets cuda:1, which holds the generator of process 1"),
        (["cuda:4", "cuda:5", "cuda:6", "cuda:7"], 4, 6, "only 6 cards are visible"),
    ):
        raises(lambda: placed(given, processes, count), message)
    # From the command line, and refused before the model is loaded.
    given = OmegaConf.from_dotlist(["text.prompt_device=[cuda:4,cuda:5]"]).text.prompt_device
    assert placed(given, 2) == cards(4, 5)
    config = configured("bind_ocr_loss", "refused", text__prompt_device=["cpu", "cpu"])

    def loaded(config):
        raise AssertionError("The model was loaded")

    with patched(scalesr.trainer, "training_model", loaded):
        raises(lambda: trained(config), "2 devices for 1 processes")
    assert not Path(config.paths.output_dir).exists()


def test_understanding_branch_is_placed_apart():
    """Its modules, and nothing else, go to the given device and are left out by DDP."""
    model, _ = training_model(configured("bind_ocr_loss", "unused"))
    training_module.place_model(model, "cpu", torch.device("meta"))
    prompt = prompt_modules(model.get_base_model())
    apart = {id(p) for module in prompt for p in module.parameters()}
    assert apart and all(p.is_meta == (id(p) in apart) for p in model.parameters())
    names = model._ddp_params_and_buffers_to_ignore
    assert names == {name for name, p in model.named_parameters() if id(p) in apart}
    assert not any(p.requires_grad for name, p in model.named_parameters() if name in names)
    plain_model, _ = training_model(configured("bind_ocr_loss", "unused"))
    training_module.place_model(plain_model, "cpu")
    assert not hasattr(plain_model, "_ddp_params_and_buffers_to_ignore")


def test_two_processes_with_prompt_devices():
    """The same samples, gradients and weights as without text.prompt_device, for both text forms."""
    for kind in ("bind_ocr_loss", "sentence", "sentence_ocr_loss"):
        results = []
        for name, devices in (("together", None), ("apart", ["cpu", "cpu"])):
            config = configured(kind, f"{kind}_{name}", steps=2, text__prompt_device=devices)
            results.append(in_two_processes(config, f"{kind}_{name}"))
        same(results[0][0], results[1][0])
        assert results[0][1] == results[1][1]


def test_history_of_a_resumed_run():
    """Rows after the checkpoint that was continued belong to another training."""
    config, subject = options_for("abandoned", wandb=False), {"model": "same"}
    first = logbook_module.Logbook(config, {}, logging.getLogger())
    for step in (0, 1, 2, 3):
        first.add(step, {"validation_of": subject})
    assert first.validated(3, subject) and not first.validated(4, subject)
    second = logbook_module.Logbook(config, {}, logging.getLogger(), resumed_from=1)
    assert second.validated(1, subject) and not second.validated(2, subject)
    second.add(2, {"validation_of": subject})
    assert second.validated(2, subject) and not second.validated(3, subject)


@contextlib.contextmanager
def short_last_seconds(seconds=1):
    """Uploads that give up after this time instead of five minutes."""
    script = Path(DIRECTORY.name) / "impatient_upload.py"
    script.write_text(
        textwrap.dedent(f"""
            import importlib.util
            spec = importlib.util.spec_from_file_location("upload", {upload.__file__!r})
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.LAST_SECONDS = {seconds}
            module.main()
        """)
    )
    with patched(upload, "__file__", str(script)):
        yield


def gone(process, seconds=15):
    try:
        return process.wait(seconds) is not None
    except subprocess.TimeoutExpired:
        return False


def until(condition, seconds=15):
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.05)
    assert condition()


def test_upload_to_another_run_is_refused():
    """G2T-REP-R2-01: wandb opens another run than asked for. Nothing is logged, nothing certified."""
    for name in ("entity", "project", "id"):
        with service(f"other_{name}") as folder:
            path, messages, _ = opened(f"redirected_{name}")
            assert uploaded(folder)["rows"] == [] and not (path / upload.DELIVERED).exists()
            assert len(messages) == 2 and "ended with code 1" in messages[0], messages
            log = (path / "upload.log").read_text()
            assert "upload refused" in log and "nothing was logged" in log and "elsewhere" in log


def test_settings_files_of_wandb():
    """G2T-REP-R2-01: the real package with a sweep or launch in a settings file, offline."""
    path = Path(DIRECTORY.name) / "with_settings"
    path.mkdir()
    upload.write_atomically(
        path / upload.RUN, {"entity": "owner", "project": "PixelTAIR", "id": "abc", "name": "x", "config": {}}
    )
    (path / upload.RECORD).write_text('{"step": 1, "a": 1}\n')
    machine, work = path / "machine", path / "work"
    (work / "wandb").mkdir(parents=True)
    machine.mkdir()
    other = "entity = other-team\nproject = other-project\nrun_id = other-id\n"
    for file in (machine / "settings", work / "wandb/settings"):
        for context in ("sweep_id = old-sweep", "launch = true"):
            file.write_text(f"[default]\n{context}\n{other}")
            with patched_environment(WANDB_CONFIG_DIR=str(machine)), working_directory(work):
                found = uploaded_by_hand(path, "--offline")
            assert found.returncode == 1 and "sweep or launch" in found.stderr, (context, found)
            assert not (path / upload.DELIVERED).exists() and not list(path.glob("wandb/offline-run-*"))
        file.write_text(f"[default]\n{other}")
    # The same files without such a context: the run goes where it was asked to go.
    with patched_environment(WANDB_CONFIG_DIR=str(machine), WANDB_MODE="offline"), working_directory(work):
        found = uploaded_by_hand(path)  # G2T-REP-R2-09: offline by the environment alone
    assert found.returncode == 0 and "owner/PixelTAIR/abc" in found.stdout, found
    note = json.loads((path / upload.DELIVERED).read_text())
    assert note["offline"] and [note[name] for name in upload.IDENTITY] == ["owner", "PixelTAIR", "abc"]


def test_blocked_upload_ends_without_its_training():
    """G2T-REP-R2-02: inside wandb it notices the end of the training, and lets go of the lock."""
    for trouble, clean in (("hang_init", False), ("hang_log", False), ("hang_finish", True)):
        with service(trouble), short_last_seconds():
            config, messages = options_for(f"blocked_{trouble}"), []
            book = logbook_module.Logbook(config, {}, logger_with(messages))
            book.add(1, {"a": 1})
            until(lambda: "0 lines are there" in (book.output / "upload.log").read_text() or trouble == "hang_init")
            time.sleep(1)
            assert book.uploads.poll() is None
            if clean:
                book.uploads.stdin.write(b"finish\n")
            book.uploads.stdin.close()
            assert gone(book.uploads), trouble
            assert "given up" in (book.output / "upload.log").read_text()
            with patched_environment(TROUBLE=""):
                assert uploaded_by_hand(book.output).returncode == 0


def test_upload_stops_when_the_run_goes_elsewhere():
    """G2T-REP-R2-02: rows written after a change of the destination never reach the earlier run."""
    # Blocked while it changes, before the first line; and changed while it follows.
    for trouble in ("wait_init", ""):
        with service(trouble) as folder:
            config, messages = options_for(f"moved_{trouble or 'later'}"), []
            book = logbook_module.Logbook(config, {}, logger_with(messages))
            run, first = book.output / upload.RUN, book.uploads
            if trouble:
                until((folder / "waiting").exists)
            else:
                book.add(1, {"a": 1})
                until(lambda: any(json.loads(p.read_text())["rows"] for p in folder.glob("*.json")))
            old = json.loads(run.read_text())
            run.rename(book.output / "earlier_run.json")
            config.logging.project = "new"
            with patched_environment(TROUBLE=""):
                second = logbook_module.Logbook(config, {}, logger_with(messages), resumed_from=1)
            second.add(2, {"a": 2})
            (folder / "go").touch()
            assert first.wait(15) == 1
            second.close()
            new = json.loads(run.read_text())
            assert new["id"] != old["id"] and new["project"] == "new" and not messages
            names = [f"{r['entity']}.{r['project']}.{r['id']}.json" for r in (old, new)]
            before, after = (json.loads((folder / name).read_text())["rows"] for name in names)
            assert [row["step"] for _, row in before] == ([] if trouble else [1])
            assert 2 in [row["step"] for _, row in after]
            assert "upload refused" in (book.output / "upload.log").read_text()


def test_fresh_start_needs_an_empty_folder():
    """G2T-REP-R2-03: remains of the reports of another run, without its train.log."""
    for left in ("train.log", upload.RECORD, upload.RUN, "validation", "ocr_audit"):
        for reports in (False, True):
            config = configured("no_text", f"left_{left}_{reports}", reports=reports)
            folder = Path(config.paths.output_dir)
            folder.mkdir()
            (folder / left).touch()
            refused_before_loading(config, f"already exists: {folder} ({left}); use --resume")
            assert [path.name for path in folder.iterdir()] == [left]


def test_resume_with_unreadable_reports():
    """G2T-REP-R2-05: the training goes on without them, and nothing is written over."""
    config = configured("no_text", "unreadable", steps=1, logging__wandb=True, logging__offline=True)
    with service():
        trained(config)
        folder, messages = Path(config.paths.output_dir), []
        warned, is_file = logging.getLogger("scalesr").warning, Path.is_file

        def warning(text, *args):
            messages.append(text % args)
            warned(text, *args)

        def broken(self):
            if self.name == upload.RECORD:
                raise OSError(5, "Input/output error")
            return is_file(self)

        with patched(logging.getLogger("scalesr"), "warning", warning):
            for number, content in enumerate(("{", "[]", '{"id": 1}')):
                (folder / upload.RUN).write_text(content)
                config.train.max_steps = 2 + number
                trained(config, resume=True)
                assert (folder / upload.RUN).read_text() == content
                found = [message for message in messages if "training goes on" in message]
                assert len(found) == 1 and found[0].startswith("W&B is switched off"), messages
                messages.clear()
            assert [row["step"] for row in rows(config) if "step" in row] == [1, 2, 3, 4]
            (folder / upload.RUN).chmod(0)
            config.train.max_steps = 5
            with patched(Path, "is_file", broken):
                trained(config, resume=True)
            found = [message for message in messages if "training goes on" in message]
            assert len(found) == 2 and "metrics.jsonl" in found[0] and "W&B" in found[1], messages
    assert len(read_log(config)) == 5 and [r["step"] for r in rows(config) if "step" in r] == [1, 2, 3, 4]


def test_number_of_validation_images_is_uploaded():
    with service() as folder:
        config = options_for("subset")
        book = logbook_module.Logbook(config, {}, logger_with([]))
        book.add(1, {"validation/x": 1.0, "validation_of": {"images": 16, "weights": "ema"}})
        book.close()
        values = uploaded(folder)["rows"][0][1]
        assert values["validation/images"] == 16 and "validation_of" not in values
