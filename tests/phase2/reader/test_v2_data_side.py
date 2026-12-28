"""The data side of reader version 2: subset, stored inputs, journals, readability rule, target rules, dataset, pre-test."""

import contextlib
import functools
import hashlib
import json
import tempfile
from pathlib import Path

import data
import labels
import numpy as np
import paths
import scoring
import test_data
import torch
import v2_common as common
import v2_data
import v2_pretest
import v2_previews
import v2_readings
import v2_subset
import v2_targets
from PIL import Image, ImageDraw, ImageFont
from scalesr.data.satext import ids_sha256, source_image

(common.SCRATCH / "tmp").mkdir(parents=True, exist_ok=True)


def scratch():
    return Path(tempfile.mkdtemp(prefix="v2_test_", dir=common.SCRATCH / "tmp"))


def refused(kind, function, *arguments, **options):
    try:
        function(*arguments, **options)
    except kind as error:
        return str(error)
    raise AssertionError("accepted")


@contextlib.contextmanager
def replaced(module, **values):
    old = {name: getattr(module, name) for name in values}
    for name, value in values.items():
        setattr(module, name, value)
    try:
        yield
    finally:
        for name, value in old.items():
            setattr(module, name, value)


SEEN = {"sa_0_crop_0", "sa_1_crop_0", "sa_5_crop_0"}


def build(folder=None, **options):
    source = test_data.reader_data()
    return v2_subset.build_training(folder or scratch() / "set", source, SEEN, {"rank-0.jsonl": "x"}, {"sa_3"}, 2, **options)


@functools.lru_cache(maxsize=None)
def training():
    return build()


class StandInGenerator:
    """The enlarged input, inverted."""

    calls = 0

    def __call__(self, small):
        StandInGenerator.calls += 1
        return 255 - common.enlarged(small)

    def reference(self, path, name):
        return 255 - common.enlarged(common.decoded(Path(path).read_bytes()))


def previews(images, generator=StandInGenerator, part=0, parts=1):
    journal = common.Journal(images.folder, "previews", {"manifest_sha256": images.manifest_sha256}, images.ids, part, parts)
    v2_previews.run(images, generator, journal)
    return v2_previews.finish(images, journal)


class StandInParseq:
    size = (32, 128)

    def __init__(self, texts):
        self.texts, self.seen = iter(texts), []

    def usable(self, word):
        return word["text"].isascii()

    def read(self, crops):
        self.seen.append(len(crops))
        return [(next(self.texts), 0.75) for _ in crops]


class StandInTrocr(StandInParseq):
    size = (64, 256)

    def read(self, crops):
        return [(next(self.texts), 0.5, True) for _ in crops]


def readings(images, image_input, first, second):
    journal = common.Journal(images.folder, f"readings_{image_input}", {"manifest_sha256": images.manifest_sha256}, images.ids)
    v2_readings.run(images, image_input, journal, lambda: (StandInParseq(first), StandInTrocr(second)), "cpu")
    return journal.finish(describe=lambda rows: v2_readings.statistics(images, rows))


@functools.lru_cache(maxsize=None)
def complete():
    """A training set with previews and labels: in the degraded input the first two words are readable, in the preview all."""
    images = build()
    previews(images)
    texts = [row["instances"][0]["text"] for row in images.rows]
    readings(images, "low_quality", [texts[0].lower(), *["-"] * (len(texts) - 1)], ["", texts[1] + "", *["x"] * (len(texts) - 2)])
    readings(images, "preview", texts, texts)
    return images


# ---------------------------------------------------------------- subset


def test_subset_leaves_out_what_the_generator_saw_and_the_quarantine():
    source = test_data.reader_data()
    ids, counts = v2_subset.choose(source, SEEN, {"sa_3"})
    assert set(ids) == set(source.kept_ids) - SEEN and "sa_5_crop_0" not in ids and not any("sa_3_" in name for name in ids)
    assert ids == sorted(ids, key=lambda n: hashlib.sha256(f"{v2_subset.SALT}:order:{n}".encode()).hexdigest())
    assert (counts["pool"], counts["quarantined"], counts["seen_and_quarantined"], counts["candidates"]) == (10, 1, 1, 7)
    assert v2_subset.choose(source, SEEN, {"sa_3"}, 3)[0] == ids[:3]
    assert "development" in refused(ValueError, v2_subset.choose, source, SEEN, {"sa_2"})
    refused(ValueError, v2_subset.choose, source, {"sa_3_crop_0"}, set())  # not in the pool
    unseen, _ = v2_subset.choose(source, SEEN, {"sa_3"}, only_unseen_sources=True)
    assert set(ids) - set(unseen) == {"sa_0_crop_1", "sa_1_crop_1"}


def test_real_id_sets():
    seen, _ = v2_subset.seen_by_generator()
    source, development = test_data.real_data(), v2_subset.development_sources()
    ids, counts = v2_subset.choose(source, seen, development)
    names = ("pool", "quarantined", "seen_by_the_generator", "seen_and_quarantined", "candidates", "subset")
    assert [counts[name] for name in names] == [117784, 2161, 80000, 1484, 37107, 36000]
    chosen = set(ids)
    assert len(chosen) == 36000 and not chosen & seen and not chosen & set(source.quarantined)
    test_ids = set(v2_subset.read_ids(paths.TREE / "configs/pixeltair/satext_test_ids.txt"))
    left_out = {source_image(name) for name in test_ids | set(v2_subset.read_ids(paths.EXCLUDE_IDS))} | development
    assert len(development) == 500 and not left_out & {source_image(name) for name in ids}


def test_stored_inputs_are_those_of_the_first_run_before_the_enlargement():
    images, source = training(), test_data.reader_data()
    split = v2_subset.builder()
    for row in images.rows:
        assert row["seed"] == data.lq_seed(123, 0, row["id"])
        small = common.verified(images.low_quality_path(row), row["lq_sha256"])
        assert small.shape == (128, 128, 3)
        path = source.dataset.directory / f"{row['id']}.jpg"
        with data.one_thread():
            full, again, mode = split.low_quality(source.dataset.degradation, v2_subset.read_image(path), row["seed"])
        assert np.array_equal(small, again) and mode == row["first_run_enlargement"]
        assert np.array_equal(full, np.asarray(data.low_quality(source.dataset.degradation, path, row["seed"])))
        first = source.dataset.instances(source.dataset.ids.index(row["id"]))
        for a, b in zip(first, v2_data.instances_of(row), strict=True):
            assert a["text"] == b["text"] and a["polygon"].dtype == b["polygon"].dtype and np.array_equal(a["polygon"], b["polygon"])
    again = build()
    assert again.manifest_sha256 == images.manifest_sha256 and again.record == images.record


def test_subset_build_goes_on_and_refuses_other_settings():
    folder = scratch() / "set"
    with replaced(common.Journal, finish=lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt)):
        refused(KeyboardInterrupt, build, folder)
    part = next((folder / "work").glob("*.part-*"))
    lines = part.read_bytes().splitlines(keepends=True)
    part.write_bytes(b"".join(lines[:3]) + lines[3][:10])  # killed in the middle of a line
    refused(SystemExit, build, folder, only_unseen_sources=True)
    assert build(folder).manifest_sha256 == training().manifest_sha256
    assert len(part.read_bytes().splitlines()) == len(lines)


def test_nothing_is_written_elsewhere():
    for path in ("/work/x", "/tmp/x", common.FOLDER / "../runs/x", paths.OUTPUT / "v2"):
        refused(ValueError, common.write_bytes, path, b"")
    assert str(common.FOLDER) == "/storage/pixeltair_phase2_reader/v2"


# ---------------------------------------------------------------- journals, previews


def test_parts_together_make_everything_once():
    images = build()
    StandInGenerator.calls = 0
    assert previews(images, part=0, parts=2) is None and not (images.folder / "previews.json").exists()
    refused(SystemExit, images.product, "previews")
    record = previews(images, part=1, parts=2)
    assert record["images"] == len(images.ids) and StandInGenerator.calls == len(images.ids) + 2  # the check of each part
    assert previews(images)["sha256"] == record["sha256"] and StandInGenerator.calls == len(images.ids) + 2  # nothing left to do
    _, rows = images.product("previews")
    for row in images.rows:
        wanted = 255 - common.input_image(images, row, "low_quality", None)
        assert np.array_equal(common.input_image(images, row, "preview", rows), wanted)
    path = images.preview_path(images.ids[0])
    path.write_bytes(path.read_bytes() + b"x")
    refused(ValueError, common.input_image, images, images.rows[0], "preview", rows)
    refused(ValueError, previews, images)


def test_previews_stop_if_the_evaluation_restores_otherwise():
    class Other(StandInGenerator):
        def reference(self, path, name):
            return super().reference(path, name) // 2

    images = build()
    refused(SystemExit, previews, images, Other)
    assert not (images.folder / "preview").exists()


def test_previews_with_the_real_pipeline_on_the_miniature_model():
    """The real Generator (loading, cell C4, no instances) on the CPU; it equals oracle_text and pipe.upscale_dir."""
    import miniature

    miniature.narrow_decoder()
    base = miniature.checkpoint()
    images = build(scratch() / "set", limit=3)
    from scalesr.pipeline import ScaleSR

    compiled = functools.partial(ScaleSR.from_pretrained, compile=False)
    with replaced(v2_previews, WEIGHTS=base.parent / "weights.safetensors"), replaced(paths, BASE_MODEL=base), \
            replaced(ScaleSR, from_pretrained=compiled):  # fmt: skip
        generator = v2_previews.Generator("cpu")
        previews(images, lambda: generator)
        output = scratch()
        generator.pipe.upscale_dir(images.folder / "low_quality", output)
    _, rows = images.product("previews")
    for row in images.rows:
        array = common.input_image(images, row, "preview", rows)
        assert np.array_equal(array, common.decoded((output / f"{row['id']}.png").read_bytes()))
        assert not np.array_equal(array, common.input_image(images, row, "low_quality", None))


def test_journal_refuses_another_identity_and_a_second_writer():
    folder = scratch()
    first = common.Journal(folder, "p", {"a": 1}, ["x", "y"])
    assert "written by another" in refused(SystemExit, common.Journal, folder, "p", {"a": 1}, ["x", "y"])
    assert "['a']" in refused(SystemExit, common.Journal, folder, "p", {"a": 2}, ["x", "y"], 1, 2)
    first.add({"id": "x", "text": "a\u2028b\x85c"})
    assert first.finish() is None
    first.add({"id": "y"})
    assert first.finish()["images"] == 2
    assert common.json_lines(folder / "p.jsonl") == [{"id": "x", "text": "a\u2028b\x85c"}, {"id": "y"}]


# ---------------------------------------------------------------- readability


def test_rule():
    for truth, found, right in (("HOTEL", "hotel", True), ("HOTEL", "HOTEL.", False), ("WELL.", "well", True), ("(A)", "A", True),
                                ("13:34", "1334", False), ("St.", "St", True), ("Café", "Cafe", False), ("Cafe", "Café", False),
                                ("Caf", "Café", True), (".", "", False), ("&", "&", True), ("A", "", False)):  # fmt: skip
        assert common.reads(truth, found) is right, (truth, found)
    assert common.readable("A", {"parseq": "b", "trocr": "a", "trocr_finished": True})
    assert not common.readable("A", {"parseq": "b", "trocr": "a", "trocr_finished": False})


def test_size_bins_are_those_of_the_scorer():
    side = 23.9997  # rounds to 24.0, the next bin (sa_1966788_crop_1, "39", is such a word)
    box = [[100, 100], [200, 100], [200, 100 + side], [100, 100 + side]]
    word = v2_subset.instance_rows([{"text": "39", "polygon": box}])[0]
    assert word["short_side"] == 24.0 and common.size_of(word) == "16 to below 24 px" == scoring.size_of(word["polygon"])[1]
    for row in development().rows:  # no development word is so close to an edge
        assert all(common.size_of(w) == scoring.conventions().stratum(w["short_side"]) for w in row["instances"])


def test_judgeable_words():
    for truth, possible in (("HOTEL", True), ("Straße", True), ("SNC·", True), ("·A·", True), ("Café", False), ("·", False),
                            ("é.", False), (".", True), ("&", True), ("A·B", False), ('"Q"', True)):  # fmt: skip
        assert common.judgeable(truth) is possible, truth
    assert common.reads("Straße", "strasse") and common.reads("SNC·", "snc")


def test_rule_is_that_of_the_scorer():
    """The same pairs through scoring.score(): exact boxes, one word per image."""
    pairs = [("HOTEL", "hotel"), ("HOTEL", "HOTEL."), ("WELL.", "well"), ("13:34", "1334"), ("Caf", "Café"), ("Café", "Café"), ("'n", "n")]
    box = [[100, 100], [200, 100], [200, 150], [100, 150]]
    rows = [{"id": str(n), "instances": [{"text": truth, "polygon": box}]} for n, (truth, _) in enumerate(pairs)]
    found = {str(n): {"id": str(n), "status": "parsed", "words": [{"text": text, "polygon": box}]} for n, (_, text) in enumerate(pairs)}
    assert [w["official"] for w in scoring.score(rows, found)["words"]] == [common.reads(*pair) for pair in pairs]


def test_readings_are_put_back_in_the_order_of_the_words():
    words = [{"text": "one"}, {"text": "zwö"}, {"text": "three"}, {"text": "&"}]
    words = [{**word, "polygon": test_data.polygon(10, 10 + 100 * n, 90, 60 + 100 * n).tolist()} for n, word in enumerate(words)]
    parseq = StandInParseq(["one", "x", "zwo", "&"])
    found = v2_readings.read_image(np.zeros((512, 512, 3), np.uint8), words, parseq, StandInTrocr(["-", "THREE", "zw", "-"]), "cpu")
    assert parseq.seen == [2, 2] and [w["parseq"] for w in found] == ["one", "zwo", "x", "&"]
    assert [w["in_the_record"] for w in found] == [True, False, True, False] and [w["readable"] for w in found] == [True, False, True, True]


def test_statistics_of_the_labels():
    images = complete()
    record, rows = images.product("readings_low_quality")
    assert [rows[name]["words"][0]["readable"] for name in images.ids] == [True, True] + [False] * (len(images.ids) - 2)
    table, n = record["by_size"], len(images.ids)
    assert table["all"] == {"words": n, "parseq": 1, "trocr": 1, "readable": 2} and record["images_without_a_readable_word"] == n - 2
    assert all(table["all"][key] == sum(table[size][key] for size in common.sizes()) for key in table["all"])


@functools.lru_cache(maxsize=None)
def drawn_crops():
    image = Image.new("RGB", (512, 512), "white")
    font = ImageFont.load_default(40)
    texts = ["HOTEL", "Museum", "24", "exit", "&", "Open."]
    for n, text in enumerate(texts):
        ImageDraw.Draw(image).text((20, 10 + 80 * n), text, fill="black", font=font)
    noise = np.random.default_rng(0).integers(0, 256, (512, 512, 3), dtype=np.uint8)
    polygons = [test_data.polygon(15, 8 + 80 * n, 25 + 26 * len(text), 62 + 80 * n) for n, text in enumerate(texts)]
    both = torch.stack([torch.from_numpy(np.array(x)).permute(2, 0, 1).float() / 127.5 - 1 for x in (image, noise)])
    return texts, lambda size: v2_readings.rectified_crops(both, [(b, p) for b in (0, 1) for p in polygons], size)


def test_confidence_does_not_change_what_the_real_recognizers_read():
    """The real weights on the CPU, on drawn words and on noise."""
    texts, crops = drawn_crops()
    module = scoring.conventions().phase1_package("common.recognizers")
    plain, second = v2_readings.load_recognizer(scoring.conventions().PARSEQ, "cpu"), module.load_independent("cpu")
    wanted = [plain.read(crops((32, 128))), second.read(crops((64, 256)))]
    parseq, trocr = v2_readings.recognizers("cpu")
    found = [parseq.read(crops(parseq.size)), trocr.read(crops(trocr.size))]
    print([(a[0], round(a[1], 3), b[0], round(b[1], 3)) for a, b in zip(*found)])
    assert [[entry[0] for entry in entries] for entries in found] == wanted and all(entry[2] for entry in found[1])
    assert all(0 <= entry[1] <= 1.000001 for entries in found for entry in entries)
    assert common.reads(texts[0], found[0][0][0]) and found[0][0][1] > 0.9
    clean, noise = ([entry[1] for entry in found[1][part]] for part in (slice(0, 4), slice(6, 12)))
    assert min(clean) > max(noise)
    # The probability of a reading is that of teacher forcing.
    tokens = trocr.recognizer.tokenizer([found[1][0][0]], return_tensors="pt", add_special_tokens=False).input_ids
    start = trocr.recognizer.model.generation_config.decoder_start_token_id or trocr.recognizer.model.config.decoder_start_token_id
    end = trocr.recognizer.tokenizer.eos_token_id
    with torch.no_grad():
        logits = trocr.recognizer.model(pixel_values=trocr.recognizer.prepare(crops((64, 256))[:1]),
                                        decoder_input_ids=torch.cat([torch.tensor([[start]]), tokens], 1)).logits[0]  # fmt: skip
    value = logits.log_softmax(-1).gather(1, torch.cat([tokens[0], torch.tensor([end])])[:, None]).sum().exp()
    assert abs(float(value) - found[1][0][1]) < 1e-3, (float(value), found[1][0])


def test_unfinished_readings_keep_their_confidence_in_place():
    class Model:
        """Never ends crop 1 at first; ends it when it is read again."""

        def parameters(self):
            return iter([torch.zeros(1)])

        def generate(self, pixel_values, max_new_tokens, **options):
            assert options["num_beams"] == 1 and not options["do_sample"]
            again, scores, rows = len(pixel_values) == 1, [], []
            for step in range(3):
                score = torch.zeros(len(pixel_values), 5)
                for n in range(len(pixel_values)):
                    token = 3 if step == 0 else (2 if again or n != 1 else 4) if step == 1 else (1 if again or n != 1 else 4)
                    score[n, token] = 2 + n
                scores.append(score)
            tokens = torch.stack([s.argmax(1) for s in scores], 1)
            return type("Output", (), {"sequences": torch.cat([torch.full((len(tokens), 1), 2), tokens], 1), "scores": scores})

    class Tokenizer:
        eos_token_id = 2

        def batch_decode(self, tokens, **options):
            return ["".join("_" if t in (1, 2) else str(int(t)) for t in row) for row in tokens]

    module = scoring.conventions().phase1_package("common.recognizers")
    reader = object.__new__(module.IndependentRecognizer)
    reader.model, reader.tokenizer, reader.size, reader.unfinished = Model(), Tokenizer(), (8, 8), []
    reader.counts = {"reads": 0, "retried": 0, "unfinished": 0}
    found = v2_readings.TrocrWithConfidence(reader, (64, 256)).read(torch.zeros(3, 3, 8, 8))

    def chosen(score, tokens):
        return float(torch.tensor([score, 0, 0, 0, 0.0]).log_softmax(0)[0].mul(tokens).exp())

    assert [f[0] for f in found] == ["_3__", "_3__", "_3__"] and all(f[2] for f in found)
    for entry, value in zip(found, (chosen(2.0, 2), chosen(2.0, 2), chosen(4.0, 2))):  # crop 1 alone in the second call
        assert abs(entry[1] - value) < 1e-6


# ---------------------------------------------------------------- targets


def crop():
    texts = ["Right", "left", 'say "Q"'.split()[1], "below"]
    boxes = [(300, 10, 400, 50), (10, 12, 100, 52), (120, 11, 200, 51), (10, 100, 100, 140)]
    return [{"text": t, "polygon": test_data.polygon(*box)} for t, box in zip(texts, boxes)]


def test_target_rules_keep_format_order_and_boxes():
    instances, readable = crop(), [True, False, True, False]
    base = labels.target(instances)
    assert v2_targets.target(instances, "all_words") == base and [r["index"] for r in base.records] == [1, 2, 0, 3]
    abstain, drop = (v2_targets.target(instances, rule, readable) for rule in v2_targets.RULES[1:])
    assert [r["box"] for r in abstain.records] == [r["box"] for r in base.records]
    assert [r["text"] for r in abstain.records] == ["", '"Q"', "Right", ""] and [r["text"] for r in drop.records] == ['"Q"', "Right"]
    assert abstain.answer.count('"text_content": ""') == 2
    assert v2_targets.target(instances, "abstain_unreadable", [True] * 4).answer == base.answer
    assert v2_targets.target(instances, "drop_unreadable", [False] * 4).answer == "[]"
    refused(ValueError, v2_targets.target, instances, "abstain_unreadable")
    refused(ValueError, v2_targets.target, instances, "abstain_unreadable", [True])
    refused(ValueError, v2_targets.target, instances, "other", readable)
    phrase = [{**instances[0], "text": "two words"}]
    assert v2_targets.target(phrase, "abstain_unreadable", [False]).quarantine == labels.WHITE_SPACE


def test_answers_with_empty_texts_parse_and_make_no_words():
    protocol = paths.phase1("protocol")

    def record(answer):
        return {"finished": True, "answer": protocol.PROMPT["answer_prefix"] + answer}

    for readable, texts in (([True, False, True, False], ['"Q"', "Right"]), ([False] * 4, [])):
        made = v2_targets.target(crop(), "abstain_unreadable", readable)
        found = protocol.prediction("x", record(made.answer))
        assert found["status"] == "parsed" and [w["text"] for w in found["words"]] == texts
        written, abstained = v2_targets.answer_words(record(made.answer))
        assert [e["text_content"] for e in written] == texts and len(abstained) == 4 - len(texts)
    assert v2_targets.answer_words(record("[]")) == ([], []) and v2_targets.answer_words(record("[")) is None


def test_scorer_ignores_abstentions():
    protocol, instances = paths.phase1("protocol"), crop()
    rows = [{"id": "x", "instances": [{"text": i["text"], "polygon": i["polygon"].tolist()} for i in instances]}]
    readable = [True, False, True, False]
    answer = v2_targets.target(instances, "abstain_unreadable", readable).answer
    scores = scoring.score(rows, {"x": protocol.prediction("x", {"finished": True, "answer": protocol.PROMPT["answer_prefix"] + answer})})
    table = scores["localized"]["all"]
    assert (table["predictions"], table["matched"], table["official"]["exact"], table["false_predictions"]) == (2, 2, 2, 0)
    assert v2_targets.by_readability(scores, {"x": readable}) == {
        "readable": {"words": 2, "matched": 2, "read": 2}, "not_readable": {"words": 2, "matched": 0, "read": 0}}  # fmt: skip


def test_which_token_decides_to_abstain():
    import forward
    from transformers import Qwen2TokenizerFast

    tokenizer = Qwen2TokenizerFast.from_pretrained(paths.BASE_MODEL, local_files_only=True)
    for last in (False, True):  # the word is the last entry, or another follows
        answers = [labels.serialize([{"box": [1, 2, 3, 4], "text": text}] + ([] if last else [{"box": [1, 5, 3, 9], "text": "Z"}]))
                   for text in ("", "HOTEL", "5")]  # fmt: skip
        encoded = [forward.answer_tokens(tokenizer, answer) for answer in answers]
        first = next(n for n, tokens in enumerate(zip(*(ids for ids, _ in encoded))) if len(set(tokens)) > 1)
        assert [tokenizer.decode([ids[first]]) for ids, _ in encoded] == [' ""}\n' if last else ' ""},\n', ' "', ' "']
        assert [kinds[first] for _, kinds in encoded] == ["syntax"] * 3 and "transcript" not in encoded[0][1][: first + 1]
    table = v2_targets.token_statistics([(crop(), [True, False, True, False])], tokenizer)
    assert table["all_words"]["tokens"] > table["abstain_unreadable"]["tokens"] > table["drop_unreadable"]["tokens"]
    for rule, row in table.items():
        assert sum(row["tokens_by_kind"].values()) == row["tokens"] and row["entries"] == (2 if rule == "drop_unreadable" else 4)


# ---------------------------------------------------------------- dataset


def stored(image_input="low_quality", targets="abstain_unreadable", seed=123):
    return v2_data.StoredData(image_input, targets, seed, complete().folder)


def test_stream_is_a_function_of_k_and_the_same_crops_for_both_inputs():
    n = len(complete().ids)
    first, second = stored(), stored("preview")
    shown = [first.presentation(k) for k in range(2 * n)]
    test_data.same(shown, [stored().presentation(k) for k in range(2 * n)])
    test_data.same(shown[3:9], [first.presentation(k) for k in range(3, 9)])  # a resume
    assert sorted(item["id"] for item in shown[:n]) == sorted(item["id"] for item in shown[n:]) == sorted(complete().ids)
    order = np.random.Generator(np.random.PCG64([123, 1])).permutation(n)
    assert complete().ids != sorted(complete().ids) and first.kept_ids == sorted(complete().ids)
    assert [item["id"] for item in shown[n:]] == [sorted(complete().ids)[i] for i in order]
    for a in shown:
        b = second.presentation(a["k"])
        assert [a[key] for key in ("k", "epoch", "id", "seed")] == [b[key] for key in ("k", "epoch", "id", "seed")]
        assert np.array_equal(255 - np.asarray(a["image"]), np.asarray(b["image"])) and a["image"].size == (512, 512)
        assert [r["box"] for r in a["records"]] == [r["box"] for r in b["records"]] and all(r["text"] for r in b["records"])
        assert (a["records"][0]["text"] != "") == (a["id"] in complete().ids[:2])
    assert first.split["kept_ids_sha256"] == second.split["kept_ids_sha256"] == ids_sha256(complete().ids)
    assert first.split["readings_sha256"] != second.split["readings_sha256"]


def test_workers_and_the_trainer_see_the_same_stream():
    import train

    source = stored("preview")
    wanted = [source.presentation(k) for k in range(8)]
    test_data.same(wanted, list(train.presentations(source, 0, 8, 2)))
    halves = [list(train.presentations(source, 0, 8, 0, rank=r, world=2)) for r in (0, 1)]
    test_data.same(wanted, [halves[k % 2][k // 2] for k in range(8)])


def test_dataset_needs_what_it_uses_and_nothing_else():
    images = build()
    assert v2_data.StoredData("low_quality", "all_words", 1, images.folder).presentation(0)["answer"].count("W") == 1
    for arguments in (("low_quality", "abstain_unreadable"), ("preview", "all_words")):
        refused(SystemExit, v2_data.StoredData, *arguments, 1, images.folder)
    refused(ValueError, v2_data.StoredData, "high_quality", "all_words", 1, images.folder)
    path = images.low_quality_path(images.rows[0])
    path.write_bytes(images.low_quality_path(images.rows[1]).read_bytes())
    damaged = v2_data.StoredData("low_quality", "all_words", 1, images.folder)
    assert any("not the recorded" in str(e) for e in [refused(ValueError, lambda: [damaged.presentation(k) for k in range(len(images.ids))])])


# ---------------------------------------------------------------- development and pre-test


@functools.lru_cache(maxsize=None)
def development():
    return v2_subset.build_development(scratch() / "development")


def fake_product(images, name, rows):
    path = images.folder / f"{name}.jsonl"
    common.write_lines(path, rows)
    common.write_json(images.folder / f"{name}.json", {"identity": {"manifest_sha256": images.manifest_sha256}, "sha256": common.file_sha256(path)})


def recorded():
    assert common.file_sha256(v2_pretest.RECORD) == v2_pretest.RECORD_SHA256
    return json.loads(v2_pretest.RECORD.read_text())


def from_the_record(images, condition):
    """Rows of readings made of a condition of the record; the 36 words that it left out read nothing."""
    usable, record = v2_readings.OCRLoss(None, object.__new__(v2_readings_recognizer())).usable, recorded()[condition]
    rows = []
    for row in images.rows:
        saved, words = {reader: iter(record[reader][row["id"]]) for reader in record}, []
        for word in row["instances"]:
            inside = v2_readings.in_the_record(word, usable)
            one, two = (next(saved[reader]) if inside else {"reading": "", "unfinished": 0} for reader in ("parseq", "independent"))
            entry = {"in_the_record": inside, "parseq": one["reading"], "parseq_confidence": 0.5, "trocr": two["reading"],
                     "trocr_confidence": 0.5, "trocr_finished": not two["unfinished"]}  # fmt: skip
            words.append({**entry, "readable": common.readable(word["text"], entry)})
        rows.append({"id": row["id"], "words": words})
    return rows


def v2_readings_recognizer():
    from scalesr.losses.ocr import Recognizer

    return Recognizer


def test_development_set():
    images = development()
    assert len(images.rows) == 500 and images.record["words"] == 1050
    placed = sorted((row["panel_position"], row["id"]) for row in images.rows if row["panel_position"] is not None)
    import panel

    assert [name for _, name in placed] == panel.panel_record()["ids"] and len(placed) == 64


def test_pretest_reproduces_the_record_from_its_own_readings():
    images = development()
    low, clean = from_the_record(images, "input"), from_the_record(images, "clean")
    by_id = [{row["id"]: row for row in rows} for rows in (low, clean)]
    result, words = v2_pretest.analyze(images, *by_id, recorded())  # the clean image stands in for a perfect preview
    assert result["acceptance"]["passed"] and not result["acceptance"]["readings_that_differ"] and len(words) == 1050
    table = result["groups"]["500 development images, crop score rule"]
    assert [table[size]["words"] for size in common.sizes()] == [211, 289, 167, 151, 196]
    assert [table[size]["parseq"]["degraded"] for size in common.sizes()] == [0, 1, 15, 40, 139]
    assert table["all"]["parseq"]["preview"] == 964 and table["all"]["trocr"]["preview"] == 858
    for size, row in table.items():
        for reader in ("parseq", "trocr", "either"):
            r = row[reader]
            assert r["preview"] - r["degraded"] == r["unreadable_to_readable"] - r["readable_to_unreadable"]
        assert row["either"]["preview"] == result["clean_images_read_by_either"][size]
        assert row["parseq_wrong_on_the_preview"]["changed_with_confidence_0.9"] == 0
        assert row["parseq_wrong_on_the_preview"]["changed_with_confidence_0.5"] == row["parseq_wrong_on_the_preview"]["changed"]
    text = v2_pretest.markdown(result)
    assert "**PASSED**" in text and "| all | 1014 | 195 -> 964 | 160 -> 858 |" in text and "64 panel images, official rule" in text
    changed = json.loads(json.dumps(by_id[0]))
    word = next(w for row in changed.values() for w in row["words"] if w["in_the_record"] and w["parseq"] == "PIZZERIA")
    word["parseq"] = "PIZZA"
    result, _ = v2_pretest.analyze(images, changed, by_id[1], recorded())
    assert not result["acceptance"]["passed"] and len(result["acceptance"]["readings_that_differ"]) == 1
    # The same counts, and still not the record: another string that the rule accepts, another flag on a wrong reading.
    place = next(n for n, row in enumerate(images.rows) if row["id"] == "sa_592532_crop_1")
    index = next(n for n, w in enumerate(images.rows[place]["instances"]) if w["text"] == "COLIN'S")
    changed = json.loads(json.dumps(by_id[0]))
    assert changed["sa_592532_crop_1"]["words"][index]["parseq"] == "COLINS"
    changed["sa_592532_crop_1"]["words"][index]["parseq"] = "COLIN'S"
    word = next(w for w in changed["sa_1417991_crop_0"]["words"] if not w["trocr_finished"])
    word["trocr_finished"] = True
    check = v2_pretest.analyze(images, changed, by_id[1], recorded())[0]["acceptance"]
    assert check["found"] == v2_pretest.EXPECTED and not check["passed"]
    assert [(d["reader"], d["id"]) for d in check["readings_that_differ"]] == [("parseq", "sa_592532_crop_1"), ("trocr", "sa_1417991_crop_0")]
    assert check["readings_that_differ"][0]["index"] == index and check["readings_that_differ"][1]["record_finished"] is False


def test_plausible_wrong_text_is_counted():
    def word(degraded, preview, confidence, trocr="?"):
        views = {name: {"parseq": text, "parseq_confidence": confidence, "trocr": trocr, "trocr_confidence": 0.1, "trocr_finished": True}
                 for name, text in (("degraded", degraded), ("preview", preview))}  # fmt: skip
        right = {name: {**(r := {k: v2_pretest.correct("official", "HOTEL", views[name], k) for k in v2_pretest.READERS}), "either": any(r.values())}
                 for name in views}  # fmt: skip
        return {"text": "HOTEL", "official": right, **views}

    words = [word("-", "MOTEL", 0.95, "motel"), word("-", "MOTEL", 0.6), word("MOTEL", "motel", 0.99), word("x", "--", 0.99),
             word("-", "hotel", 0.99), word("HOTEL", "HOTEI", 0.85)]  # fmt: skip
    row = v2_pretest.table(words, "official")
    wrong = row["parseq_wrong_on_the_preview"]
    assert (wrong["words"], wrong["changed"]) == (5, 3)
    assert [wrong[f"changed_with_confidence_{c}"] for c in (0.5, 0.8, 0.9)] == [3, 2, 1]
    assert row["parseq"] == {"degraded": 1, "preview": 1, "unreadable_to_readable": 1, "readable_to_unreadable": 1}
    assert (row["both_the_same_wrong_word_preview"], row["both_the_same_wrong_word_degraded"]) == (1, 0)


def test_development_panel_is_that_of_the_first_run():
    import panel
    import train

    images = development()
    fake_product(images, "readings_low_quality", from_the_record(images, "input"))
    first, mine = train.Panel(panel.panel_rows()), v2_data.DevelopmentPanel("low_quality", "all_words", folder=images.folder)
    assert mine.rows == first.rows and mine.targets == first.targets and sum(t.answer is None for t in mine.targets) == 5
    assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(first.images, mine.images, strict=True))
    abstaining = v2_data.DevelopmentPanel("low_quality", "abstain_unreadable", 10, folder=images.folder)
    assert len(abstaining.rows) == len(abstaining.images) == 10 and set(abstaining.readable) >= {row["id"] for row in abstaining.rows}
    for old, new in zip(first.targets, abstaining.targets):
        assert (old.answer is None) == (new.answer is None) and [r["box"] for r in old.records] == [r["box"] for r in new.records]
    refused(SystemExit, v2_data.DevelopmentPanel, "preview", "all_words", folder=images.folder)
