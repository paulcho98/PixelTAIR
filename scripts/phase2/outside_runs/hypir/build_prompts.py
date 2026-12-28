"""The exact prompt of every image for every HYPIR setting (CPU, ScaleSR environment).

    CUDA_VISIBLE_DEVICES= PYTHONPATH=<ScaleSR-p2> python build_prompts.py --output NEW_FOLDER

NEW_FOLDER/<setting>/<test set>/<id>.txt   the prompt (the form HYPIR's --txt_dir reads; no newline added)
NEW_FOLDER/<setting>/<test set>.jsonl      per image: input, words, sentence, caption, prompt, what CLIP's 77 tokens cut
NEW_FOLDER/summary.json                    token statistics and digests. Written last.

Words, their order and the check of every image against the record of ScaleSR's own sentence condition: class Words of
../dit4sr_unit/build_prompts.py, the reviewed code of the DiT4SR and UniT runs, unchanged. The sentence is ScaleSR's own:
its template is read from the configuration that Words checked.
Caption: the stored LLaVA-1.5-13B captions of the same low-quality images, the files of the DiT4SR run, unchanged.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import hypir_common as common  # noqa: E402
import importlib.util  # noqa: E402

_place = importlib.util.spec_from_file_location("dit4sr_unit_build_prompts", common.REUSED / "build_prompts.py")
reviewed = importlib.util.module_from_spec(_place)
_place.loader.exec_module(reviewed)

LIMIT = 77


def sentence_of(chooser, used):
    return chooser.config["global_template"].strip().replace("{list}", chooser.quoted_list(used))


def compose(sentence, caption):
    return " ".join(part for part in (sentence, caption) if part)


def look_at(pairs):
    """[what count_tokens.py says] of [(prompt, words)], by HYPIR's tokenizer in HYPIR's environment."""
    folder = common.read_json(common.HERE / "weights.json")["stable_diffusion_2_1_base"]["path"] + "/tokenizer"
    environment = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                       CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1", PYTHONUTF8="1")
    environment.pop("PYTHONPATH", None)
    done = subprocess.run([common.PYTHON, str(common.HERE / "count_tokens.py"), folder], input=json.dumps(pairs),
                          stdout=subprocess.PIPE, text=True, check=True, env=environment)
    found = json.loads(done.stdout)
    if len(found) != len(pairs):
        raise SystemExit("count_tokens.py answered %d of %d prompts" % (len(found), len(pairs)))
    return found


def statistics_of(rows):
    tokens, given = sorted(row["clip_tokens"] for row in rows), [row for row in rows if row["sentence"]]
    return {"images": len(rows), "tokens": {"median": statistics.median(tokens), "max": tokens[-1]},
            "images_longer_than_77_tokens": sum(count > LIMIT for count in tokens),
            "images_that_lose_part_of_the_caption": sum(row["caption_cut"] for row in rows),
            "images_that_lose_the_whole_caption": sum(row["caption_gone"] for row in rows),
            "images_whose_caption_is_only_a_full_stop": sum(row["caption"] == "." for row in rows),
            "images_with_sentence": len(given), "words": sum(len(row["words"]) for row in given),
            "words_with_a_capital_letter": sum(word != word.lower() for row in given for word in row["words"]),
            "images_that_lose_part_of_the_sentence": sum(row["sentence_cut"] for row in given),
            "images_that_lose_a_word_or_part_of_one": sum(bool(row["words_not_seen_whole"]) for row in given),
            "words_not_seen_whole": sum(len(row["words_not_seen_whole"]) for row in given),
            "images_whose_tokens_change_in_small_letters": sum(not row["same_in_small_letters"] for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    if output.exists():
        raise SystemExit("exists already: %s" % output)
    chooser = reviewed.Words()
    chosen, checked = {}, {}
    for test_set, path in reviewed.MANIFESTS.items():
        data, records = path.read_bytes(), reviewed.RECORDS[test_set]
        if common.sha256_bytes(data) != common.read_json(records / "run.json")["manifest_sha256"]:
            raise SystemExit("%s is not the list the sentence condition was run on" % path)
        chosen[test_set] = []
        for row in map(json.loads, data.decode("utf-8").splitlines()):
            used = chooser.selected(row)
            chooser.check(row, used, common.read_json(records / "C1" / (row["id"] + ".json")))
            caption = reviewed.stored(reviewed.CAPTIONS / "orig_dit4sr" / test_set / "llava13b_prompt" / (row["id"] + ".txt"))
            if not caption or caption != caption.strip() or "\r" in caption:
                raise SystemExit("%s: the stored caption is empty or would be changed by HYPIR's test.py" % row["id"])
            chosen[test_set].append({"id": row["id"], "lq": row["lq"], "words": chooser.in_sentence_order(used) if used else [],
                                     "sentence": sentence_of(chooser, used) if used else "", "caption": caption})
        checked[test_set] = {"images": len(chosen[test_set]), "words": sum(len(row["words"]) for row in chosen[test_set]),
                             "images_without_words": sum(not row["words"] for row in chosen[test_set]), "manifest_sha256": common.sha256_bytes(data)}
        print("%s: words and tokens of ScaleSR's sentence equal its records: %s" % (test_set, checked[test_set]), flush=True)
    summary = {"words_equal_to_scalesr_records": checked, "settings": {}}
    for name in common.setting_names():
        given = common.read_setting(name)["prompt"]
        summary["settings"][name] = {}
        for test_set in common.TEST_SETS:
            rows = [dict(row, sentence=row["sentence"] if given["ground_truth_sentence"] else "",
                         words=row["words"] if given["ground_truth_sentence"] else [],
                         caption=row["caption"] if given["caption"] == common.STORED_CAPTION else "") for row in chosen[test_set]]
            for row in rows:
                row["prompt"] = compose(row["sentence"], row["caption"])
            whole, alone = look_at([(row["prompt"], row["words"]) for row in rows]), look_at([(row["sentence"], []) for row in rows])
            folder = output / name / test_set
            folder.mkdir(parents=True)
            for row, seen, sentence in zip(rows, whole, alone):
                row.update(clip_tokens=seen["tokens"], words_not_seen_whole=seen["words_not_seen_whole"], same_in_small_letters=seen["same_in_small_letters"])
                row["sentence_clip_tokens"] = sentence["tokens"] if row["sentence"] else 0
                row["sentence_cut"] = row["sentence_clip_tokens"] > LIMIT
                row["caption_cut"] = bool(row["caption"]) and row["clip_tokens"] > LIMIT
                row["caption_gone"] = bool(row["caption"]) and row["sentence_clip_tokens"] >= LIMIT
                (folder / (row["id"] + ".txt")).write_bytes(row["prompt"].encode("utf-8"))
            listing = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
            (output / name / (test_set + ".jsonl")).write_bytes(listing)
            summary["settings"][name][test_set] = dict(statistics_of(rows), list_sha256=common.sha256_bytes(listing))
        print(name, flush=True)
    common.write_json(output / "summary.json", summary)


if __name__ == "__main__":
    main()
