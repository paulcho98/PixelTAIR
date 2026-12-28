"""What HYPIR's tokenizer makes of prompts, in HYPIR's own environment (CPU).

    python count_tokens.py TOKENIZER_FOLDER < JSON list of [prompt, words of the sentence] > JSON list of
        {"tokens": number with the two marks, "words_not_seen_whole": [...], "same_in_small_letters": true or false}

Called by build_prompts.py. The class is that of HYPIR/enhancer/sd2.py (CLIPTokenizer); it keeps 77 tokens. Where a
token ends in the text is known only to the fast class, whose tokens are checked to be the same for every prompt."""
import json
import sys

sys.dont_write_bytecode = True
from transformers import CLIPTokenizer, CLIPTokenizerFast, logging  # noqa: E402

LIMIT = 77


def look(slow, fast, prompt, words):
    ids = slow(prompt)["input_ids"]
    encoded = fast(prompt, return_offsets_mapping=True)
    if encoded["input_ids"] != ids:
        raise SystemExit("the two tokenizer classes disagree on %r" % prompt)
    lost = []
    if len(ids) > LIMIT:
        seen = encoded["offset_mapping"][LIMIT - 2][1]  # position 0 is the start mark, position 76 becomes the end mark
        position = 0
        for word in words:
            position = prompt.index('"%s"' % word, position) + 1 + len(word)
            if position > seen:
                lost.append(word)
    return {"tokens": len(ids), "words_not_seen_whole": lost, "same_in_small_letters": slow(prompt.lower())["input_ids"] == ids}


if __name__ == "__main__":
    logging.set_verbosity_error()
    slow, fast = (kind.from_pretrained(sys.argv[1], local_files_only=True) for kind in (CLIPTokenizer, CLIPTokenizerFast))
    if slow.model_max_length != LIMIT:
        raise SystemExit("the tokenizer keeps %s tokens" % slow.model_max_length)
    json.dump([look(slow, fast, prompt, words) for prompt, words in json.load(sys.stdin)], sys.stdout)
