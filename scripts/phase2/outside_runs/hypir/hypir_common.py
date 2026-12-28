"""Names, folders and settings of the HYPIR runs (standard library; ScaleSR environment, HYPIR environment, tests).

Small file rules (digests, whole-or-nothing writes) are those of the reviewed folder ../dit4sr_unit, imported unchanged.
A frozen tree (made by phase2/launch/make_frozen_hypir_tree.sh) holds
    outside_runs/hypir/        this folder
    outside_runs/dit4sr_unit/  the four files of that folder that are used here
    HYPIR/                     the authors' repository at REVISION, unmodified
    prompts/                   what build_prompts.py wrote
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REUSED = HERE.parent / "dit4sr_unit"
if str(REUSED) not in sys.path:
    sys.path.append(str(REUSED))
from common import TEST_SETS, digest, read_json, sha256_bytes, sha256_file, write_atomic, write_json  # noqa: E402,F401

REPOSITORY = Path("/storage/TAIR_code/HYPIR")
REVISION = "b61d107c6cef38f01a93c7833558869731cfa8c1"
PYTHON = "/storage/TAIR_envs/hypir/bin/python"
LORA_MODULES = ["to_k", "to_q", "to_v", "to_out.0", "conv", "conv1", "conv2", "conv_shortcut", "conv_out", "proj_in",
                "proj_out", "ff.net.2", "ff.net.0.proj"]
STORED_CAPTION, NO_CAPTION = "LLaVA-1.5-13B, stored", "none"
FIELDS = {"name", "title", "system", "prompt", "hypir", "seed", "test_sets", "sources", "notes"}
HYPIR_VALUES = {"model_t": 200, "coeff_t": 200, "lora_rank": 256, "lora_modules": LORA_MODULES, "scale_by": "factor",
                "upscale": 4, "patch_size": 512, "stride": 256}


def read_setting(name):
    setting = read_json(HERE / "settings" / (name + ".json"))
    if set(setting) != FIELDS:
        raise SystemExit("%s: other fields than expected: %s" % (name, sorted(set(setting) ^ FIELDS)))
    wrong = [text for condition, text in (
        (setting["name"] == name, "its name is not its file name"),
        (setting["system"] == "HYPIR", "system"),
        (set(setting["prompt"]) == {"ground_truth_sentence", "caption"}, "prompt"),
        (setting["prompt"].get("caption") in (STORED_CAPTION, NO_CAPTION), "prompt.caption"),
        (isinstance(setting["prompt"].get("ground_truth_sentence"), bool), "prompt.ground_truth_sentence"),
        (setting["hypir"] == HYPIR_VALUES, "hypir: not the values of the README's command"),
        (setting["seed"] == 231, "seed"),
        (setting["test_sets"] == list(TEST_SETS), "test_sets"),
    ) if not condition]
    if wrong:
        raise SystemExit("%s: %s" % (name, "; ".join(wrong)))
    return setting


def setting_names():
    return sorted(path.stem for path in (HERE / "settings").glob("*.json"))


def output_folder(setting, test_set, results, scratch, limit=None, backwards=False):
    """Results lie below `results`; everything that is not a whole test set in its order below `scratch`."""
    if test_set not in setting["test_sets"]:
        raise SystemExit("%s has no test set %s" % (setting["name"], test_set))
    if limit is None and not backwards:
        return Path(results) / setting["system"] / setting["name"] / test_set
    scope = ("first_%d_images" % limit if limit else "all_images") + ("_last_image_first" if backwards else "")
    return Path(scratch) / "checks_hypir" / scope / setting["name"] / test_set


def read_rows(prompts, setting, test_set):
    """(the images of one setting and test set in their order, digest of the list). The prompt file <id>.txt, read as
    HYPIR's test.py reads it (white space at both ends removed), has to be the prompt of the list."""
    listing = Path(prompts) / setting / (test_set + ".jsonl")
    rows = [json.loads(line) for line in listing.read_text(encoding="utf-8").splitlines()]
    if len(rows) != TEST_SETS[test_set] or len({row["id"] for row in rows}) != len(rows):
        raise SystemExit("%s: %d rows, expected %d different images" % (listing, len(rows), TEST_SETS[test_set]))
    for row in rows:
        with open(listing.parent / test_set / (row["id"] + ".txt"), encoding="utf-8") as handle:
            if handle.read().strip() != row["prompt"]:
                raise SystemExit("%s: the prompt file differs from the list" % row["id"])
    return rows, sha256_file(listing)


if __name__ == "__main__":  # for the launcher: SETTING TEST_SET RESULTS SCRATCH LIMIT(0: all) BACKWARDS(0 or 1)
    _name, _set, _results, _scratch, _limit, _backwards = sys.argv[1:]
    if _name not in setting_names():
        raise SystemExit("unknown setting: %s; there are %s" % (_name, ", ".join(setting_names())))
    print(output_folder(read_setting(_name), _set, _results, _scratch, int(_limit) or None, _backwards == "1"))
