"""The prompt of every image of the four test sets, for the released OSEDiff weights (CPU, ScaleSR environment).

    python build_prompts.py            writes prompts/<test set>.jsonl and prompts/summary.json
    python build_prompts.py --check    makes them again and compares; writes nothing

An image with ground-truth words:   The image features the texts "A", "B". <tags>, ,
An image without an eligible word:  <tags>, ,          (the prompt of the saved run, unchanged)

Tags: those that OSEDiff's tagger gave in the saved run `osediff_released`; "<tags>, ," is the saved prompt itself.
Sentence: written by ScaleSR's own code, scalesr.instances.select_instances (which words) and
scalesr.models.text.TextConditioner.global_tokens (their order and the sentence). It is then compared, for every image,
with what the saved ScaleSR runs with the sentence condition (cell C1) record: the selected words, and the sentence
inside the token ids that the model was given.

OSEDiff's text encoder is CLIP: 77 tokens, 75 without the two markers; the end of a longer prompt is not seen. Its
tokenizer also makes every letter small. Both are counted or recorded here with the tokenizer of the weights.
"""
import argparse
import json
import sys
from types import SimpleNamespace

import places
from places import MANIFESTS, RUNS, TREE, read_json, read_lines, saved_run, sha256

sys.path.insert(0, str(TREE))
from transformers import AutoTokenizer  # noqa: E402

from scalesr.instances import select_instances, text_config  # noqa: E402
from scalesr.models import text as conditioning  # noqa: E402
from scalesr.third_party.sensenova_u1 import modeling_neo_chat as native  # noqa: E402

# Cell C1 of scripts/oracle_text.py and its GRID; compared below with the configuration in every saved record.
CONFIG = text_config({"mode": "global_seq", "slot": "user", "visibility": "all", "position": False})
GRID = (16, 16)
SENTENCE_RUNS = {
    "released ScaleSR weights": "oracle/{test_set}/C1",
    "trained with the sentence": "trained_scores/sentence/step-5000/oracle/{test_set}/C1",
    "trained with the sentence and the OCR loss": "trained_scores/sentence_ocr_loss/step-5000/oracle/{test_set}/C1",
}
SCALESR_TOKENIZER = "/work/ScaleSR/weights/SenseNova-U1.5-8B-MoT"
CLIP_TOKENIZER = "/work/OSEDiff/preset/models/stable-diffusion-2-1-base"
CLIP_TOKENS = 77


class Sentences:
    """TextConditioner.global_tokens with the text itself in the place of its tokens."""

    def __init__(self, tokenizer_folder):
        config = read_json(tokenizer_folder + "/config.json")
        self.stand_in = SimpleNamespace(
            config=CONFIG, prompt="\0", tokens=lambda query: query,
            chat=SimpleNamespace(template=config["template"], system_message=None))
        # What follows the user's message in the query of the model.
        self.rest = self.query([]).split("\0")[1].split(" The image features the texts .")[1]

    def query(self, used):
        return conditioning.TextConditioner.global_tokens(self.stand_in, used)

    def __call__(self, used):
        """The sentence as ScaleSR adds it to its prompt, with the blank in front."""
        after = self.query(used).split("\0")
        if len(after) != 2 or not after[1].endswith(self.rest):
            raise SystemExit("ScaleSR's sentence is not where it was expected")
        return after[1][: -len(self.rest)]


def reading_order(used, sentence):
    """The words in the order of the sentence; checked by writing the sentence from them."""
    def corner(instance):  # as in TextConditioner.global_tokens
        return min(y for _, y in instance["polygon"]), min(x for x, _ in instance["polygon"])

    words = [item["text"] for item in sorted(used, key=corner)]
    if sentence != ' The image features the texts {}.'.format(", ".join(f'"{word}"' for word in words)):
        raise SystemExit(f"not the expected sentence: {sentence}")
    return words


def compare_with_scalesr(test_set, rows, chosen, sentences, tokenizer):
    """Every image against every saved ScaleSR run with the sentence condition; the number of images per run."""
    checked = {}
    for title, place in SENTENCE_RUNS.items():
        folder = RUNS / place.format(test_set=test_set)
        for row in rows:
            record = read_json(folder / f"{row['id']}.json")
            used, sentence = chosen[row["id"]]
            wrong = [name for name, same in {
                "text configuration": {k: v for k, v in record["text"].items() if k != "prompt_device"}
                == {k: v for k, v in CONFIG.items() if k != "prompt_device"},
                "words": record["instances"] == used,
                "sentence": len(record["token_ids"]) == (1 if used else 0) and (not used or tokenizer.decode(
                    record["token_ids"][0], clean_up_tokenization_spaces=False).endswith(sentence + sentences.rest)),
            }.items() if not same]
            if wrong:
                raise SystemExit(f"{folder}/{row['id']}.json differs from the selection made here in: {', '.join(wrong)}")
        checked[title] = {"folder": str(folder), "images_compared": len(rows)}
    return checked


def tag_list(tags):
    return tags.split(", ") if tags else []  # the tagger gives some images no tag


def cut(clip, prompt, words, tags):
    """(number of tokens with the two markers, words of the sentence not seen whole, tags not seen whole)."""
    encoded = clip(prompt, return_offsets_mapping=True)
    count, spans = len(encoded["input_ids"]), encoded["offset_mapping"][1:-1]
    if count <= CLIP_TOKENS:
        return count, [], []
    seen = spans[CLIP_TOKENS - 3][1]  # end of the last token that is kept, as a position in the prompt
    lost_words, lost_tags, position = [], [], 0
    for word in words:
        position = prompt.index(f'"{word}"', position) + 1 + len(word)
        if position > seen:
            lost_words.append(word)
    position = len(prompt) - len(f"{tags}, ,")
    for tag in tag_list(tags):
        position = prompt.index(tag, position) + len(tag)
        if position > seen:
            lost_tags.append(tag)
    return count, lost_words, lost_tags


def middle(values):
    values = sorted(values)
    return values[len(values) // 2]


def statistics(rows):
    with_words = [row for row in rows if row["words"]]
    return {
        "images": len(rows), "images_with_a_sentence": len(with_words), "images_with_tags_only": len(rows) - len(with_words),
        "ground_truth_words": sum(len(row["words"]) + len(row["words_not_eligible"]) for row in rows),
        "words_in_sentences": sum(len(row["words"]) for row in rows),
        "words_not_eligible": sum(len(row["words_not_eligible"]) for row in rows),
        "clip_tokens_with_sentence": {"median": middle([row["clip_tokens"] for row in rows]), "largest": max(row["clip_tokens"] for row in rows)},
        "clip_tokens_tags_only": {"median": middle([row["clip_tokens_tags_only"] for row in rows]),
                                  "largest": max(row["clip_tokens_tags_only"] for row in rows)},
        "images_longer_than_77_tokens": sum(row["clip_tokens"] > CLIP_TOKENS for row in rows),
        "images_that_lose_a_tag": sum(bool(row["tags_cut"]) for row in rows),
        "images_that_lose_every_tag": sum(bool(row["tags_cut"]) and row["tags_cut"] == tag_list(row["tags"]) for row in rows),
        "images_without_any_tag": sum(not row["tags"] for row in rows),
        "tags": sum(len(tag_list(row["tags"])) for row in rows), "tags_cut": sum(len(row["tags_cut"]) for row in rows),
        "images_that_lose_part_of_the_sentence": sum(bool(row["words_cut"]) for row in rows),
        "words_cut": sum(len(row["words_cut"]) for row in rows),
        "images_of_the_saved_run_that_lose_a_tag": sum(bool(row["tags_cut_in_the_saved_run"]) for row in rows),
        "words_with_a_capital_letter": sum(word != word.lower() for row in rows for word in row["words"]),
    }


def build(test_set, sentences, scalesr_tokenizer, clip):
    rows = read_lines(MANIFESTS[test_set])
    run, log = saved_run(test_set)
    chosen = {}
    for row in rows:
        used = [item for item, _ in select_instances(row["instances"], CONFIG, GRID)]
        chosen[row["id"]] = used, sentences(used) if used else ""
    checked = compare_with_scalesr(test_set, rows, chosen, sentences, scalesr_tokenizer)
    lines = []
    for row, entry in zip(rows, log):
        used, sentence = chosen[row["id"]]
        words, tags, saved = reading_order(used, sentence) if used else [], entry["tags"], entry["prompt"]
        if saved != f"{tags}, ,":
            raise SystemExit(f"{row['id']}: the saved prompt is not its tags")
        prompt = f"{sentence.strip()} {saved}" if used else saved
        count, words_cut, tags_cut = cut(clip, prompt, words, tags)
        alone, _, cut_before = cut(clip, saved, [], tags)
        kept = {id(item) for item in used}
        lines.append({
            "id": row["id"], "words": words, "sentence": sentence.strip(), "tags": tags, "prompt": prompt,
            "clip_tokens": count, "words_cut": words_cut, "tags_cut": tags_cut,
            "clip_tokens_tags_only": alone, "tags_cut_in_the_saved_run": cut_before,
            "words_not_eligible": [item["text"] for item in row["instances"] if id(item) not in kept],
        })
    text = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
    return text, {
        "manifest": str(MANIFESTS[test_set]), "manifest_sha256": run["manifest_sha256"],
        "tags_from": str(places.saved_folder(test_set) / "images.jsonl"), "tags_from_sha256": run["images_log_sha256"],
        "compared_with_scalesr": checked, "statistics": statistics(lines),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    scalesr_tokenizer = AutoTokenizer.from_pretrained(SCALESR_TOKENIZER, local_files_only=True)
    clip = AutoTokenizer.from_pretrained(CLIP_TOKENIZER, subfolder="tokenizer", local_files_only=True)
    if clip.model_max_length != CLIP_TOKENS:
        raise SystemExit(f"the tokenizer of OSEDiff keeps {clip.model_max_length} tokens")
    clip.model_max_length = 10**6  # no warning: the whole prompt is counted here
    sentences, files, summary = Sentences(SCALESR_TOKENIZER), {}, {
        "prompt": 'The image features the texts "A", "B". <automatic tags>, ,',
        "prompt_without_an_eligible_word": "<automatic tags>, ,", "test_sets": {}}
    folder = places.HERE / "prompts"
    for test_set in MANIFESTS:
        files[f"{test_set}.jsonl"], about = build(test_set, sentences, scalesr_tokenizer, clip)
        digest = places.hashlib.sha256(files[f"{test_set}.jsonl"].encode()).hexdigest()
        summary["test_sets"][test_set] = {"prompts_sha256": digest, **about}
        print(test_set, json.dumps(about["statistics"], indent=1))
    if args.check:
        if read_json(folder / "summary.json") != summary or any(sha256(folder / name) != summary["test_sets"][name[:-6]]["prompts_sha256"] for name in files):
            raise SystemExit("the prompts made now are not those in " + str(folder))
        print("the same prompts as in " + str(folder))
        return
    folder.mkdir(exist_ok=True)
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    places.write_json(folder / "summary.json", summary)
    print("written: " + str(folder))


if __name__ == "__main__":
    main()
