"""Restore one test set with the released OSEDiff weights and the prompts of build_prompts.py (OSEDiff environment, one card).

    python restore_with_prompts.py --setting ground_truth_sentence_then_tags --test-set realtext [--limit 8]
    python restore_with_prompts.py --setting own_tags_only ...      the saved Phase-1 run once more, for the comparison

One image goes through the functions of the saved run `osediff_released` themselves, imported from
ScaleSR-p1/scripts/phase1/osediff_2x2/infer_osediff_matched.py: `restore` (input, tagger, seed, model, colour correction),
the model with the same arguments, the same tagger. The program refuses to start unless that code, OSEDiff's code, the
weights, the versions and the kind of card are those that the saved run recorded.

The tagger runs for every image in both settings, and has to give the saved tags again. Only then does the setting
ground_truth_sentence_then_tags hand the model the prompt of the prompt file in the place of "<tags>, ,". The seed is set
after that, so the two settings differ in the text and in nothing else.

Start it through phase2/launch/rerun_osediff_with_sentence.sh. Started again after an interruption it keeps the finished
images (each is checked against its hash) and goes on with the next one.
"""
import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import places
from places import read_json, read_lines, sha256, write_json


class CheckedPrompter:
    """The prompter of the saved run, whose answer has to be the saved one, and then the prompt of the setting."""

    def __init__(self, prompter):
        self.prompter, self.wanted, self.prompt = prompter, None, None

    def expect(self, saved_prompt, prompt):
        self.wanted, self.prompt = saved_prompt, prompt

    def __call__(self, images):
        found = self.prompter(images)
        if found != [self.wanted]:
            raise SystemExit(f"the tagger gives {found}, the saved run has {self.wanted!r}: nothing would differ only by the sentence")
        return [self.prompt]


def work(test_set, setting, limit):
    """(sha256 of the prompt file, one entry per image) with everything that the saved run says about the image."""
    saved, log = places.saved_run(test_set)
    digest, prompts = places.prompts(test_set)
    images = []
    for row, entry, line in zip(read_lines(places.MANIFESTS[test_set]), log, prompts, strict=True):
        if not row["id"] == entry["id"] == line["id"] or entry["tags"] != line["tags"] or entry["seed"] != saved["arguments"]["seed"]:
            raise SystemExit(f"{row['id']}: the prompt file does not belong to the saved run")
        prompt = line["prompt"] if setting == places.SENTENCE else entry["prompt"]
        images.append(SimpleNamespace(id=row["id"], lq=row["lq"], lq_sha256=entry["lq_sha256"], saved_prompt=entry["prompt"],
                                      prompt=prompt, clip_tokens=line["clip_tokens" if setting == places.SENTENCE else "clip_tokens_tags_only"]))
    if limit is not None and not 0 < limit <= len(images):
        raise SystemExit(f"--limit has to be 1 to {len(images)}")
    return saved, digest, images[:limit]


def finished_images(folder, images, seed):
    """The number of images that an earlier start finished. A last line without its end is taken away."""
    log = folder / "images.jsonl"
    if not log.exists():
        return 0
    data = log.read_bytes()
    whole = data[: data.rfind(b"\n") + 1]
    if whole != data:
        unfinished = folder / "images.jsonl.unfinished"
        unfinished.write_bytes(whole)
        os.replace(unfinished, log)
    lines = read_lines(log)
    if len(lines) > len(images):
        raise SystemExit(f"{log} has more images than this run")
    for line, image in zip(lines, images):
        if (line["id"], line["prompt"], line["lq_sha256"], line["seed"]) != (image.id, image.prompt, image.lq_sha256, seed):
            raise SystemExit(f"{log}: {line['id']} was made for another run")
        if line["output_sha256"] != sha256(folder / "images" / f"{line['id']}.png"):
            raise SystemExit(f"{folder}/images/{line['id']}.png changed after it was written")
    return len(lines)


def same(found, saved, what):
    if found != saved:
        raise SystemExit(f"not the {what} of the saved run: {found}, saved {saved}")


def start_record(folder, settings, session):
    """run.json: what never changes in a run, which an interrupted run must share, and one entry per start."""
    path, sessions = folder / "run.json", []
    if path.exists():
        before = read_json(path)
        different = sorted(k for k in settings if before.get(k) != settings[k])
        if different:
            raise SystemExit(f"{folder} was begun with other settings ({', '.join(different)}): move it away first")
        sessions = before["starts"]
    elif any(folder.glob("images*")):
        raise SystemExit(f"{folder} has images and no run.json: move it away first")
    record = {"status": "started", **settings, "starts": [*sessions, session]}
    write_json(path, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("--setting", choices=places.SETTINGS, required=True)
    parser.add_argument("--test-set", choices=places.MANIFESTS, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-root", type=Path, default=places.OUTPUT)
    args = parser.parse_args()
    folder = places.output_folder(args.output_root, args.setting, args.test_set, args.limit)
    if (folder / "complete.json").exists():
        print(f"finished before: {folder}")
        return
    saved, prompts_sha256, images = work(args.test_set, args.setting, args.limit)

    sys.path.insert(0, str(places.PHASE1_RESTORER))
    import infer_osediff_matched as phase1
    import matched as m
    import prompts as p

    device = m.one_card("cuda:0")
    same(m.code_hashes(), saved["code_sha256"], "code")
    same(phase1.UPSTREAM_TEST, saved["upstream_test_settings"], "test settings")
    same(phase1.ATTENTION_KERNELS, saved["attention_kernels"], "attention kernels")
    given = saved["arguments"]
    same({"weights": str(m.RELEASED), "seed": 123, "color_fix": "adain", "mixed_precision": "fp16"},
         {k: given[k] for k in ("weights", "seed", "color_fix", "mixed_precision")}, "arguments")
    # From here to the prompter as in main() of infer_osediff_matched.py, in its order.
    checkpoint = phase1.check_weights(SimpleNamespace(weights=m.RELEASED))
    same(checkpoint, saved["checkpoint"], "weights")
    sd21 = m.checked_sd21()
    same(sd21, saved["sd21_base"], "base model")
    from osediff import OSEDiff_test

    upstream = m.upstream_args(m.SD21)
    vars(upstream).update(phase1.UPSTREAM_TEST, osediff_path=str(m.RELEASED), mixed_precision=given["mixed_precision"])
    model = OSEDiff_test(upstream)
    prompter, _ = p.make_prompter(SimpleNamespace(prompt_policy="lq_tags", fixed_prompt=None), device)
    same(prompter.tagger.record(), saved["tagger"], "tagger")
    runtime = m.runtime()
    card = runtime.pop("cuda_visible_devices")
    same(runtime, {k: v for k, v in saved["runtime"].items() if k != "cuda_visible_devices"}, "versions or kind of card")
    for image in images:
        if len(model.tokenizer(image.prompt, truncation=False).input_ids) != image.clip_tokens:
            raise SystemExit(f"{image.id}: the tokenizer of the model counts other tokens than the prompt file")

    folder.mkdir(parents=True, exist_ok=True)
    frozen = places.TREE / "FROZEN_FILES.sha256"
    settings = {
        "system": "OSEDiff, released weights", "setting": args.setting, "text_given": places.SETTINGS[args.setting],
        "test_set": args.test_set, "limit": args.limit, "images": len(images), "result": args.limit is None and args.setting == places.SENTENCE,
        "manifest": str(places.MANIFESTS[args.test_set]), "manifest_sha256": saved["manifest_sha256"],
        "prompt_file": f"prompts/{args.test_set}.jsonl", "prompt_file_sha256": prompts_sha256,
        "saved_run": str(places.saved_folder(args.test_set)), "saved_run_log_sha256": saved["images_log_sha256"],
        "seed": given["seed"], "color_fix": given["color_fix"], "mixed_precision": given["mixed_precision"],
        "checkpoint": checkpoint, "sd21_base": sd21, "tagger": saved["tagger"], "upstream_test_settings": phase1.UPSTREAM_TEST,
        "attention_kernels": phase1.ATTENTION_KERNELS, "phase1_code_sha256": saved["code_sha256"], "runtime": runtime,
        "code_sha256": {path.name: sha256(path) for path in sorted(places.HERE.glob("*.py"))},
    }
    done = finished_images(folder, images, given["seed"])
    record = start_record(folder, settings, {
        "time": datetime.now().isoformat(timespec="seconds"), "card": card, "images_finished_before": done,
        "tree": str(places.TREE), "tree_files_sha256": sha256(frozen) if frozen.is_file() else None})
    (folder / "images").mkdir(exist_ok=True)
    checked = CheckedPrompter(prompter)

    def run(image, stages):
        same(sha256(image.lq), image.lq_sha256, f"low-quality input {image.id}")
        checked.expect(image.saved_prompt, image.prompt)
        with phase1.Image.open(image.lq) as source:
            picture = source.convert("RGB")
        return phase1.restore(model, checked, picture, device, given["seed"], given["color_fix"], stages)

    todo = images[done:]
    if todo:  # as in the saved run: a warm-up, and the check that the path repeats itself
        differing = phase1.differences(*(phase1.by_stage(model, lambda: run(todo[0], phase1.Stages())) for _ in range(2)))
        if differing:
            raise SystemExit(f"two runs of {todo[0].id} differ: {differing}")
    clock, stages = time.perf_counter(), phase1.Stages()
    with (folder / "images.jsonl").open("a", encoding="utf-8") as log:
        for image in todo:
            result, prompt = run(image, stages)
            if result.size != (512, 512) or result.mode != "RGB" or prompt != image.prompt:
                raise SystemExit(f"{image.id}: {result.size}, {result.mode}, prompt {prompt!r}")
            unfinished = folder / "unfinished_image.png"  # a picture in images/ is always a whole one
            result.save(unfinished)
            digest = sha256(unfinished)
            os.replace(unfinished, folder / "images" / f"{image.id}.png")
            log.write(json.dumps({
                "id": image.id, "lq_sha256": image.lq_sha256, "output_sha256": digest, "prompt": prompt,
                "saved_prompt": image.saved_prompt, "seconds": sum(stages.seconds.values()), "seed": given["seed"],
            }, ensure_ascii=False) + "\n")
            log.flush()
    print(f"{len(todo)} images in {time.perf_counter() - clock:.0f} s")

    if finished_images(folder, images, given["seed"]) != len(images):
        raise SystemExit(f"{folder} is not complete")
    names = sorted(path.name for path in (folder / "images").iterdir())
    if names != sorted(f"{image.id}.png" for image in images):
        raise SystemExit(f"{folder}/images holds other files than the images of the test set")
    lines = read_lines(folder / "images.jsonl")
    write_json(folder / "run.json", {**record, "status": "complete", "images_log_sha256": sha256(folder / "images.jsonl"),
                                     "median_seconds": statistics.median(line["seconds"] for line in lines)})
    write_json(folder / "complete.json", {
        "setting": args.setting, "test_set": args.test_set, "limit": args.limit, "images": len(images),
        "manifest_sha256": saved["manifest_sha256"], "prompt_file_sha256": prompts_sha256,
        "files": {"run.json": sha256(folder / "run.json"), "images.jsonl": sha256(folder / "images.jsonl"),
                  **{f"images/{line['id']}.png": line["output_sha256"] for line in lines}}})
    print(f"complete: {len(images)} images in {folder}/images")


if __name__ == "__main__":
    main()
