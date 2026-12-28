"""Every annotated word of a set, cut at its TRUE polygon out of one input image and read by PARSeq and TrOCR (one GPU).

    python v2_readings.py --set development|training --input low_quality|preview --device cuda:0 [--part 0 --parts 1]

Crops: scalesr.losses.ocr.rectified_crops on the 512x512 image that the reader is given, 32x128 for PARSeq and 64x256 for
TrOCR (microsoft/trocr-base-str, greedy), as in every crop score of the project. Batches: one image at a time, first its
words that OCRLoss.usable accepts and that the crop score can score, then its others: the batches of the record
phase1/osediff_2x2/prompt_sensitivity, so that a reading does not depend on parts or on a resume.
Written per word: parseq, parseq_confidence, trocr, trocr_confidence, trocr_finished, readable. A confidence is the
probability of the whole reading: the product over its tokens, the end token included. readable is
v2_common.readable(): either recognizer reads the word under the text rule "official" of the reader's scoring.
readings_<input>.json has the counts by word size. The same command continues an interrupted run.
"""

import argparse
import time

import paths  # first: it puts this tree on the path

import torch

import scoring
import v2_common as common
from scalesr.fingerprint import file_sha256
from scalesr.losses.ocr import CROP, OCRLoss, load_recognizer, rectified_crops, strict_float32


class ParseqWithConfidence:
    """scalesr.losses.ocr.Recognizer.read, which also returns the probabilities that it drops."""

    size = CROP

    def __init__(self, recognizer):
        self.recognizer = recognizer
        self.usable = OCRLoss({}, recognizer).usable

    @torch.no_grad()
    @strict_float32()
    def read(self, crops, chunk=256):
        rows = []
        for part in crops.split(chunk):
            with torch.autocast(part.device.type, enabled=False):
                logits = self.recognizer.model(self.recognizer.tokenizer, part.float())
            texts, probabilities = self.recognizer.tokenizer.decode(logits.softmax(-1))
            rows.extend((text, float(p.double().prod())) for text, p in zip(texts, probabilities, strict=True))
        return rows


class TrocrWithConfidence:
    """IndependentRecognizer of Phase 1, whose generate() also keeps the probability of each reading."""

    def __init__(self, recognizer, size):
        self.recognizer, self.size, self.calls = recognizer, size, []
        recognizer.generate = self.generate  # read() calls it: first all crops in chunks, then the unfinished again

    def generate(self, crops, bound):
        """IndependentRecognizer.generate with the same settings; the scores do not change a greedy reading."""
        own = self.recognizer
        device = next(own.model.parameters()).device
        with torch.autocast(device.type, enabled=False):
            found = own.model.generate(pixel_values=own.prepare(crops.to(device)), max_new_tokens=bound, num_beams=1,
                                       do_sample=False, use_cache=True, output_scores=True, return_dict_in_generate=True)  # fmt: skip
        tokens, end = found.sequences[:, 1:], own.tokenizer.eos_token_id
        ended = (tokens == end).any(1).tolist()
        steps = torch.stack([step.float().log_softmax(-1) for step in found.scores], 1)
        each = steps.gather(2, tokens[:, : steps.shape[1], None])[..., 0].double()
        after = (tokens == end).cumsum(1).sub((tokens == end).long()) > 0  # behind the first end token: padding
        self.calls.append(each.masked_fill(after[:, : steps.shape[1]], 0).sum(1).exp().tolist())
        texts = own.tokenizer.batch_decode(found.sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        self.ended.extend(ended)
        return texts, ended

    def read(self, crops, chunk=64):
        """[(text, confidence, finished)]"""
        self.calls, self.ended = [], []
        texts = self.recognizer.read(crops, chunk)
        values = [value for call in self.calls for value in call]
        confidences, again = values[: len(texts)], values[len(texts) :]
        retried = [n for n, done in enumerate(self.ended[: len(texts)]) if not done]
        for n, value in zip(retried, again, strict=True):
            confidences[n] = value
        unfinished = set(self.recognizer.unfinished)
        return [(text, value, n not in unfinished) for n, (text, value) in enumerate(zip(texts, confidences, strict=True))]


def recognizers(device):
    conventions = scoring.conventions()
    if file_sha256(conventions.PARSEQ) != conventions.PARSEQ_SHA256:
        raise SystemExit(f"{conventions.PARSEQ} is not the reviewed checkpoint")
    module = conventions.phase1_package("common.recognizers")
    paths.check_tree()
    trocr = module.load_independent(device)  # checks its file against the download record
    return ParseqWithConfidence(load_recognizer(conventions.PARSEQ, device)), TrocrWithConfidence(trocr, module.INDEPENDENT_CROP)


def in_the_record(word, usable):
    """The words of the Phase-1 record (1,014 on the development split)."""
    return bool(usable(word) and scoring.scorable(word["text"]))


def read_image(array, words, parseq, trocr, device):
    """One entry per word, in the order of the words."""
    image = torch.from_numpy(array).permute(2, 0, 1)[None].float() / 127.5 - 1
    image, entries = image.to(device), [None] * len(words)
    flags = [in_the_record(word, parseq.usable) for word in words]
    for wanted in (True, False):
        chosen = [n for n, flag in enumerate(flags) if flag == wanted]
        if not chosen:
            continue
        polygons = [(0, words[n]["polygon"]) for n in chosen]
        first = parseq.read(rectified_crops(image, polygons, parseq.size))
        second = trocr.read(rectified_crops(image, polygons, trocr.size))
        for n, (text, value), (other, other_value, finished) in zip(chosen, first, second, strict=True):
            entry = {"in_the_record": wanted, "parseq": text, "parseq_confidence": round(value, 6), "trocr": other,
                     "trocr_confidence": round(other_value, 6), "trocr_finished": finished}  # fmt: skip
            entries[n] = {**entry, "readable": common.readable(words[n]["text"], entry)}
    return entries


def statistics(images, rows):
    """Counts by word size of the words, and of those read by each recognizer and by either."""
    table = {size: dict.fromkeys(("words", "parseq", "trocr", "readable"), 0) for size in ("all", *common.sizes())}
    for row, found in zip(images.rows, rows, strict=True):
        for word, reading in zip(row["instances"], found["words"], strict=True):
            one = {"words": 1, "parseq": common.reads(word["text"], reading["parseq"]),
                   "trocr": reading["trocr_finished"] and common.reads(word["text"], reading["trocr"]),
                   "readable": reading["readable"]}  # fmt: skip
            for size in ("all", common.size_of(word)):
                for name, value in one.items():
                    table[size][name] += int(value)
    without = sum(not any(word["readable"] for word in found["words"]) for found in rows)
    return {"by_size": table, "images_without_a_readable_word": without}


def identity(images, image_input):
    conventions = scoring.conventions()
    previews = images.product("previews")[0]["sha256"] if image_input == "preview" else None
    return {"manifest_sha256": images.manifest_sha256, "input": image_input, "previews_sha256": previews,
            "parseq_sha256": conventions.PARSEQ_SHA256, "phase1_files": conventions.PHASE1_FILES, "torch": torch.__version__,
            "code": common.code_sha256("v2_readings.py", "v2_common.py", "scoring.py")}  # fmt: skip


def run(images, image_input, journal, make_recognizers, device):
    if not journal.todo:
        return
    previews = images.product("previews")[1] if image_input == "preview" else None
    parseq, trocr = make_recognizers()
    start = time.perf_counter()
    for number, n in enumerate(journal.todo, 1):
        row = images.rows[n]
        array = common.input_image(images, row, image_input, previews)
        journal.add({"id": row["id"], "words": read_image(array, row["instances"], parseq, trocr, device)})
        if number % 500 == 0 or number == len(journal.todo):
            each = (time.perf_counter() - start) / number
            left = each * (len(journal.todo) - number) / 60
            print(f"{image_input}: {number} of {len(journal.todo)} images read, {each:.3f} s each, {left:.0f} min left", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", required=True)
    parser.add_argument("--input", choices=common.INPUTS, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    images = common.ImageSet(common.FOLDER / args.set)
    journal = common.Journal(images.folder, f"readings_{args.input}", identity(images, args.input), images.ids, args.part, args.parts)
    run(images, args.input, journal, lambda: recognizers(args.device), args.device)
    journal.finish(describe=lambda rows: statistics(images, rows))


if __name__ == "__main__":
    main()
