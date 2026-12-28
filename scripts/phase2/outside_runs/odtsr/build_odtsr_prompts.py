"""The exact prompt of every image for every ODTSR setting, one .txt per image and one list per test set (CPU).

    CUDA_VISIBLE_DEVICES= PYTHONPATH=<ScaleSR-p2> python build_odtsr_prompts.py --repository ODTSR --output NEW_FOLDER

NEW_FOLDER/<setting>/<test set>/<id>.txt   the prompt, byte for byte (an empty prompt: an empty file)
NEW_FOLDER/<setting>/<test set>.jsonl      per image: words (as selected, as in the sentence), sentence, base part, prompt, tokens, input
NEW_FOLDER/summary.json                    token statistics and digests. Written last.

The words, their order and the comparison with ScaleSR's records are the code of the DiT4SR / UniT harness (Words of
dit4sr_unit/build_prompts.py): for every image, the words and the tokens of ScaleSR's whole query have to equal the
record written when its sentence condition was run. The sentence is ScaleSR's own (scalesr/instances.py, global_template).
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import odtsr_common as common  # noqa: E402
from build_prompts import MANIFESTS, RECORDS, Words  # noqa: E402  of dit4sr_unit


def selected_words():
    """({test set: images}, {test set: {id: (words as selected, words in the order of the sentence, '"A", "B"')}}, counts, sentence)"""
    chooser = Words()
    manifests, words, checked = {}, {}, {}
    for test_set, path in MANIFESTS.items():
        data = path.read_bytes()
        if common.sha256_bytes(data) != common.read_json(RECORDS[test_set] / "run.json")["manifest_sha256"]:
            raise SystemExit("%s is not the list the sentence condition was run on" % path)
        manifests[test_set], words[test_set] = [json.loads(line) for line in data.decode("utf-8").splitlines()], {}
        for row in manifests[test_set]:
            used = chooser.selected(row)
            chooser.check(row, used, common.read_json(RECORDS[test_set] / "C1" / (row["id"] + ".json")))
            words[test_set][row["id"]] = (
                ([item["text"] for item in used], chooser.in_sentence_order(used), chooser.quoted_list(used)) if used else ([], [], ""))
        checked[test_set] = {"images": len(manifests[test_set]), "words": sum(len(w) for w, _, _ in words[test_set].values()),
                             "images_without_words": sum(not w for w, _, _ in words[test_set].values())}
        print("%s: words and tokens of ScaleSR's sentence equal its records: %s" % (test_set, checked[test_set]), flush=True)
    return manifests, words, checked, chooser.config["global_template"].strip()


def compose(sentence, base):
    """The sentence first, then the base prompt. An image without words gets the base prompt alone, as in ScaleSR."""
    return " ".join(part for part in (sentence, base) if part)


def count_tokens(repository, texts):
    texts = sorted(set(texts))
    folder = Path(common.read_json(common.HERE / "weights.json")["qwen_image"]["path"]) / "tokenizer"
    environment = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                       CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1", PYTHONUTF8="1")
    environment.pop("PYTHONPATH", None)
    done = subprocess.run([common.PYTHON, str(common.HERE / "count_odtsr_tokens.py"), str(repository), str(folder)],
                          input=json.dumps(texts), stdout=subprocess.PIPE, text=True, check=True, env=environment)
    answer = json.loads(done.stdout)
    if len(answer["counts"]) != len(texts):
        raise SystemExit("%d of %d prompts were counted" % (len(answer["counts"]), len(texts)))
    return dict(zip(texts, answer["counts"])), answer["limit"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("exists already: %s" % args.output)
    manifests, words, checked, sentence = selected_words()
    summary = {"sentence": sentence, "words_equal_to_scalesr_records": checked, "settings": {}}
    for name in common.setting_names():
        setting, summary["settings"][name] = common.read_setting(name), {}
        for test_set in setting["test_sets"]:
            rows = []
            for image in manifests[test_set]:
                row = {"id": image["id"], "lq": image["lq"], "sentence": None, "base": setting["prompt"]["base"]}
                if setting["prompt"]["ground_truth_sentence"] and words[test_set][row["id"]][0]:
                    row["words_in_selection_order"], row["words_in_sentence_order"], quoted = words[test_set][row["id"]]
                    row["sentence"] = sentence.replace("{list}", quoted)
                row["prompt"] = compose(row["sentence"], row["base"])
                rows.append(row)
            tokens, limit = count_tokens(args.repository, [row["prompt"] for row in rows])
            folder = args.output / name / test_set
            folder.mkdir(parents=True)
            for row in rows:
                row["tokens"] = tokens[row["prompt"]]
                row["cut"] = row["tokens"] > limit
                (folder / (row["id"] + ".txt")).write_bytes(row["prompt"].encode("utf-8"))
            listing = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
            (args.output / name / (test_set + ".jsonl")).write_bytes(listing)
            counts = sorted(row["tokens"] for row in rows)
            summary["settings"][name][test_set] = {
                "images": len(rows), "images_with_sentence": sum(row["sentence"] is not None for row in rows),
                "tokens_with_the_5_closing_ones": {"median": statistics.median(counts), "p90": counts[int(0.9 * (len(counts) - 1))], "max": counts[-1]},
                "token_limit": limit, "images_cut": sum(row["cut"] for row in rows), "list_sha256": common.sha256_bytes(listing)}
        print(name, flush=True)
    common.write_json(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
