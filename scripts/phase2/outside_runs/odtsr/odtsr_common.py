"""Names, folders and settings of the ODTSR runs. Standard library, Python 3.9 and later: imported by
build_odtsr_prompts.py (ScaleSR environment), run_odtsr.py (environment odtsr), compare_odtsr_runs.py and the tests.

The small file rules (digests, atomic writes, reading a prompt list) are those of the reviewed DiT4SR / UniT harness in
the neighbouring folder dit4sr_unit, imported read-only.

A frozen tree (made by phase2/launch/make_frozen_odtsr_tree.sh) holds
    outside_runs/odtsr/        this folder
    outside_runs/dit4sr_unit/  the three files of that harness that are imported
    odtsr/                     the ODTSR repository at REVISION
    prompts/                   what build_odtsr_prompts.py wrote
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "dit4sr_unit"))
from common import TEST_SETS, digest, read_json, read_rows, sha256_bytes, sha256_file, write_atomic, write_json  # noqa: E402,F401

REPOSITORY = Path("/storage/TAIR_code/ODTSR")
REVISION = "0baa083e2fdca4eda65e30ff29f8dd44658125f6"
PYTHON = "/storage/TAIR_envs/odtsr/bin/python"
SCRIPT_PROMPT = "High Contrast, hyper detailed photo, 2k UHD"  # examples/qwen_image/test_sr.py
# Of generator.py and test_sr.py: written into every setting so that a reader sees them; the runner refuses other values.
FIXED = {"system": "ODTSR", "kind": "result", "negative_prompt": "", "guidance_scale": 1.0, "steps": 1,
         "noise_level_index": 750, "seed": 42, "upscale": 4, "color_correction": "wavelet",
         "tiling": {"latent_tile": 64, "latent_stride": 48}, "test_sets": list(TEST_SETS)}
FIELDS = {"name", "title", "prompt", "fidelity", "precision", "noise", "sources", "notes", *FIXED}


def setting_names():
    return sorted(path.stem for path in (HERE / "settings").glob("*.json"))


def read_setting(name):
    setting = read_json(HERE / "settings" / (name + ".json"))
    if set(setting) != FIELDS:
        raise SystemExit("%s: other fields than expected: %s" % (name, sorted(set(setting) ^ FIELDS)))
    wrong = [key for key, value in FIXED.items() if setting[key] != value]
    wrong += ["name"] if setting["name"] != name else []
    wrong += ["fidelity"] if not (isinstance(setting["fidelity"], float) and 0 <= setting["fidelity"] <= 1) else []
    wrong += ["prompt"] if set(setting["prompt"]) != {"ground_truth_sentence", "base"} or \
        setting["prompt"]["base"] not in ("", SCRIPT_PROMPT) or not isinstance(setting["prompt"]["ground_truth_sentence"], bool) else []
    if wrong:
        raise SystemExit("%s: a value the runner does not know: %s" % (name, ", ".join(wrong)))
    return setting


def output_folder(setting, test_set, results, scratch, tree, limit=None, backwards=False):
    """Results lie below `results`; everything that is not a whole test set in the usual order below `scratch`, by the
    name of the frozen tree, so that the checks of an earlier tree cannot be taken for those of this one."""
    if test_set not in setting["test_sets"]:
        raise SystemExit("%s has no test set %s" % (setting["name"], test_set))
    if limit is None and not backwards:
        return Path(results) / setting["system"] / setting["name"] / test_set
    scope = ("first_%d_images" % limit if limit else "all_images") + ("_last_image_first" if backwards else "")
    return Path(scratch) / "checks_odtsr" / Path(tree).name / scope / setting["name"] / test_set


if __name__ == "__main__":  # for the launcher: SETTING TEST_SET RESULTS SCRATCH TREE LIMIT(0: all) BACKWARDS(0 or 1)
    _name, _set, _results, _scratch, _tree, _limit, _backwards = sys.argv[1:]
    if _name not in setting_names():
        raise SystemExit("unknown setting: %s; there are %s" % (_name, ", ".join(setting_names())))
    print(output_folder(read_setting(_name), _set, _results, _scratch, _tree, int(_limit) or None, _backwards == "1"))
