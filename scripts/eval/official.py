"""Bridge to the official evaluators of the TAIR_eval repos (TESTR, ABCNet v2).

Import only inside the spotter's own environment. The repos are used as they are: their
`TextEvaluator` is constructed in memory and its own methods do the decoding, formatting and
scoring. Differences from running `tools/train_net.py --eval-only` in the repo:

* the ground-truth archive is an argument (TESTR hard-codes the 932-image July archive);
* the evaluator's scratch files go to a private temporary directory, not the repo root;
* TESTR's lexicon on Real-Text is the October one, as in ABCNet v2 (its code reads July's).
"""
from __future__ import annotations

import ast
import contextlib
import itertools
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import evalcommon as common
from evalcommon import DATASETS, TAIR_EVAL

SETUP = {
    "testr": {
        "repo": TAIR_EVAL / "TESTR",
        "config": "configs/TESTR/SAM_text_test/TESTR_R_50_Polygon_TotalText_lexicon.yaml",
        "weights": "totaltext_testr_R_50_polygon.pth",
    },
    "abcnetv2": {
        "repo": TAIR_EVAL / "ABCNetv2",
        "config": "configs/BAText/SAM_text_test/ABCNETv2_R_50_TotalText_lexicon.yaml",
        "weights": "model_v2_totaltext.pth",
    },
}
_serial = itertools.count()
SCORE_LINE = re.compile(r"(\S+): precision: (\S+), recall: (\S+), hmean: (\S+)$")


def use_repo(spotter):
    """Import `adet` from the TAIR_eval repo of this spotter, and check that it is that one."""
    sys.dont_write_bytecode = True
    repo = SETUP[spotter]["repo"].resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    import adet

    if repo not in Path(adet.__file__).resolve().parents:
        raise RuntimeError("adet was imported from %s, expected %s" % (adet.__file__, repo))
    return repo


def load_config(spotter, use_lexicon=False, device="cuda"):
    repo = use_repo(spotter)
    from adet.config import get_cfg

    cfg = get_cfg()
    cfg.merge_from_file(str(repo / SETUP[spotter]["config"]))
    cfg.MODEL.WEIGHTS = str(repo / SETUP[spotter]["weights"])
    cfg.MODEL.DEVICE = device
    cfg.TEST.USE_LEXICON = use_lexicon  # read by TESTR only; ABCNet v2 always scores both
    cfg.freeze()
    return cfg


def spotter_information(spotter):
    """For the report: versions, checkpoint, resolved config, code of adet and detectron2."""
    cfg = load_config(spotter)
    import detectron2

    names = ("torch", "torchvision", "numpy", "Pillow", "opencv-python", "Shapely", "rapidfuzz", "editdistance", "Polygon3")
    found = common.information(names, [cfg.MODEL.WEIGHTS], [SETUP[spotter]["repo"] / "adet", Path(detectron2.__file__).parent])
    return dict(found, config=common.digest(cfg.dump()))


def check_abcnet_lexicon(dataset, source=None):
    """ABCNet v2 hard-codes its lexicon paths and carries on without a lexicon if they are
    missing. The paths in its code must be the files this harness expects."""
    if source is None:
        source = SETUP["abcnetv2"]["repo"] / "adet/evaluation/text_evaluation_all.py"
    tree = ast.parse(Path(source).read_text(encoding="utf-8"))
    constants = {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    for expected in (DATASETS[dataset]["lexicon"], DATASETS[dataset]["pairs"]):
        used = [value for value in constants if os.path.basename(value) == expected.name]
        if len(used) != 1:
            raise RuntimeError("expected one path to %s in %s, found %s" % (expected.name, source, used))
        if not os.path.isfile(used[0]) or not os.path.getsize(used[0]):
            raise RuntimeError("the lexicon file ABCNet v2 reads is missing or empty: %s" % used[0])
        if not os.path.samefile(used[0], expected):
            raise RuntimeError("ABCNet v2 reads %s, expected %s" % (used[0], expected))


def make_evaluator(spotter, dataset, use_lexicon=False, repo_lexicon=False):
    """The repo's TextEvaluator, registered under an in-memory dataset name."""
    cfg = load_config(spotter, use_lexicon)
    from adet.evaluation import TextEvaluator
    from detectron2.data import MetadataCatalog

    info = DATASETS[dataset]
    if spotter == "testr" and use_lexicon and not repo_lexicon:
        from adet.evaluation.lexicon_procesor import LexiconMatcher

        paths = (str(info["lexicon"]), str(info["pairs"]), None, None, None, None)
        original = LexiconMatcher.__dict__["_get_lexicon_path"]
        LexiconMatcher._get_lexicon_path = staticmethod(lambda name: paths)
    else:
        LexiconMatcher = original = None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            # The constructor wants a COCO file; nothing in it is used for scoring.
            empty = os.path.join(tmp, "empty.json")
            with open(empty, "w") as f:
                json.dump({"images": [], "annotations": [], "categories": []}, f)
            # Metadata is write-once, so every evaluator gets its own name.
            name = "%s_%d" % (info["evaluator_name"], next(_serial))
            MetadataCatalog.get(name).set(json_file=empty)
            evaluator = TextEvaluator(name, cfg, False, tmp)
    finally:
        if original is not None:
            LexiconMatcher._get_lexicon_path = original
    if evaluator._word_spotting is not False:
        raise RuntimeError("expected end-to-end scoring (word spotting off)")
    return evaluator


@contextlib.contextmanager
def scratch_directory():
    """The official code writes to, and changes, the working directory."""
    before = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="pixeltair_eval_") as tmp:
        os.chdir(tmp)
        try:
            yield Path(tmp)
        finally:
            os.chdir(before)


@contextlib.contextmanager
def matches_in_output():
    """Make the official scorer return per-image matches and write no detail files."""
    names = ("EVAL_SAVE_DETAILS", "EVAL_DETAILS_DIR", "EVAL_INCLUDE_MATCHES")
    before = {name: os.environ.pop(name, None) for name in names}
    os.environ["EVAL_INCLUDE_MATCHES"] = "1"
    try:
        yield
    finally:
        os.environ.pop("EVAL_INCLUDE_MATCHES", None)
        os.environ.update({k: v for k, v in before.items() if v is not None})


def parse_scores(line):
    match = SCORE_LINE.match(line)
    if not match:
        raise ValueError("cannot parse the official result %r" % line)
    return dict(zip(("precision", "recall", "f1"), map(float, match.groups()[1:])))


def ratios(tp, detected, truth):
    """Same conventions as the official scorer (0 when undefined)."""
    precision = tp / detected if detected else 0.0
    recall = tp / truth if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _collect(result):
    """Official totals plus per-image counts; the counts must reproduce the totals."""
    per_image = {}
    for image_id, sample in result["per_sample"].items():
        # Word spotting is off, so detection and end-to-end share the same don't-care sets
        # and the same greedy matching: every match is a detection hit, and it is an
        # end-to-end hit if the text agrees.
        per_image[image_id] = {
            "gt": len(sample["gtTrans"]) - len(sample["gtDontCare"]),
            "det": len(sample["detTrans"]) - len(sample["detDontCare"]),
            "tp_det": len(sample["matches"]),
            "tp_e2e": sum(match["text_exact"] for match in sample["matches"]),
        }
    totals = {key: sum(c[key] for c in per_image.values()) for key in ("gt", "det", "tp_det", "tp_e2e")}
    scores = {
        "detection": parse_scores(result["det_only_method"]),
        "e2e": parse_scores(result["e2e_method"]),
    }
    for task, key in (("detection", "tp_det"), ("e2e", "tp_e2e")):
        expected = ratios(totals[key], totals["det"], totals["gt"])
        for name, value in scores[task].items():
            if abs(value - expected[name]) > 1e-9:
                raise RuntimeError("per-image counts give %s %s %r, the official scorer %r" % (
                    task, name, expected[name], value))
    return {"scores": scores, "totals": totals, "per_image": per_image}


def _score_records(evaluator, records, gt_zip):
    """Official formatting (`to_eval_format`, `sort_detection`) and official scoring."""
    gt_zip = str(Path(gt_zip).resolve())
    with scratch_directory(), matches_in_output():
        with open("text_results.json", "w") as f:
            json.dump(records, f)
        folder = "temp_det_results/"
        evaluator.to_eval_format("text_results.json", folder, evaluator._text_eval_confidence)
        archives = evaluator.sort_detection(folder)
        if isinstance(archives, str):  # TESTR writes one archive, ABCNet v2 also a lexicon one
            archives = (archives,)
        return [_collect(evaluator.evaluate_with_official_code(os.path.abspath(a), gt_zip)) for a in archives]


def score(spotter, dataset, records, gt_zip, repo_lexicon=False):
    """Score `records` ([{"image_id", "polys", "rec", "score"}]) -> {"none": ..., "full": ...}.

    No id check here: callers must make sure records, manifest and archive agree.
    """
    if spotter == "abcnetv2":
        check_abcnet_lexicon(dataset)
        evaluator = make_evaluator(spotter, dataset)
        if evaluator.lexicon_type != 1:
            raise RuntimeError("expected the generic (full) lexicon")
        none, lexicon = _score_records(evaluator, records, gt_zip)
        return {"none": none, "full": lexicon}
    none = _score_records(make_evaluator(spotter, dataset), records, gt_zip)[0]
    evaluator = make_evaluator(spotter, dataset, use_lexicon=True, repo_lexicon=repo_lexicon)
    matcher = evaluator._lexicon_matcher
    if not matcher.use_lexicon or matcher.weighted_ed or not matcher.lexicons:
        raise RuntimeError("expected the unweighted full lexicon")
    # The official evaluator does this replacement per detection while decoding.
    cache = {}
    replaced = []
    for record in records:
        text = record["rec"]
        if text not in cache:
            cache[text] = matcher.find_match_word(text)
        replaced.append(dict(record, rec=cache[text]))
    return {"none": none, "full": _score_records(evaluator, replaced, gt_zip)[0]}
