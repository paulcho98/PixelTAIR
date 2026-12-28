"""Token counts of prompts as ODTSR's prompt encoder sees them, in the environment odtsr (CPU).

    python count_odtsr_tokens.py ODTSR_REPOSITORY TOKENIZER_FOLDER < JSON list of prompts > JSON list of token counts

The chat template and the number of leading tokens that are dropped are read from the repository's own source
(QwenImageUnit_PromptEmbedder). A count is what remains after the drop: the prompt and the 5 closing tokens of the
template. Nothing is cut here; ODTSR cuts behind LIMIT of them."""
import ast
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True


def prompt_encoder(repository):
    """(template, dropped tokens, limit after the drop)"""
    source = (Path(repository) / "diffsynth/pipelines/qwen_image.py").read_text(encoding="utf-8")
    unit = next(node for node in ast.parse(source).body if getattr(node, "name", "") == "QwenImageUnit_PromptEmbedder")
    values = {node.targets[0].id: node.value.value for node in ast.walk(unit) if isinstance(node, ast.Assign)
              and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Constant)}
    limit = next(word.value for node in ast.walk(unit) if isinstance(node, ast.Call) for word in node.keywords if word.arg == "max_length")
    if not isinstance(limit.right, ast.Name) or limit.right.id != "drop_idx":
        raise SystemExit("the limit is not N + drop_idx")
    return values["template"], values["drop_idx"], limit.left.value


def main():
    from transformers import Qwen2Tokenizer, logging  # the class QwenImagePipeline.from_pretrained uses

    logging.set_verbosity_error()
    template, dropped, limit = prompt_encoder(sys.argv[1])
    tokenizer = Qwen2Tokenizer.from_pretrained(sys.argv[2], local_files_only=True)
    before = tokenizer(template.split("{}")[0])["input_ids"]
    counts = []
    for text in json.load(sys.stdin):
        tokens = tokenizer(template.format(text))["input_ids"]
        if len(before) != dropped or tokens[:dropped] != before:
            raise SystemExit("the dropped tokens are not the template before the prompt: %r" % text)
        counts.append(len(tokens) - dropped)
    json.dump({"limit": limit, "dropped": dropped, "counts": counts}, sys.stdout)


if __name__ == "__main__":
    main()
