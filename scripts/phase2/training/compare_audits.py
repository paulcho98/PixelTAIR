"""Compares the OCR audits of the three partial-guidance runs, on the CPU, without a model.

    python scripts/phase2/training/compare_audits.py RUN RUN RUN

RUN is the output folder of a run (or its ocr_audit folder), one for each loss.ocr.gate, in any order.
A run writes one line per micro-batch and process to ocr_audit/rank-N.jsonl (scalesr/logbook.py): the
image ids and, per image, positions in its list of annotations: kept (after dropout), hinted (what the
model is conditioned on), common (what the OCR loss could supervise, after the cap), supervised; and
the number of eligible instances before the cap. Checked, with exit code 1 if anything fails:

    finished: the last checkpoint is whole: state/step-<max_steps>/complete, which the trainer writes after
        all other files of a checkpoint, and weights/ema-step-<max_steps>.safetensors. The audit alone does not
        show it: a line is written before the optimizer step. The smokes leave the same two files.
    history: every resume that config.resume-*.yaml or train.log shows is noted in the audit of every process
    complete: every step of the run, with whole accumulation windows, on every process
    gate: supervised is what loss.ocr.gate of that run says, for every image; the draw of random_matched is
        repeated from the seed of the run
    matched: ids, kept, hinted, common and eligible are the same in the three runs, line by line
    effect: somewhere the three gates supervise different words, so that the comparison means something

A resume draws the images and the dropout anew, so the runs only match until the first step at which one
of them was resumed. The first micro-batch at which two runs stop agreeing is printed.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from omegaconf import OmegaConf

GATES = ("all", "random_matched", "hinted")
SHARED = ("ids", "kept", "hinted", "common", "eligible")
LISTS = ("kept", "hinted", "common", "supervised")
GATE_SEED = 999989999  # scalesr/trainer.py, the generator of random_matched
SHOWN = 5  # problems of one kind that are printed


def settings(output):
    """The configuration of the last start: config.yaml, or that of the latest resume."""
    resumes = {int(p.stem.rpartition("-")[2]): p for p in output.glob("config.resume-*.yaml")}
    return OmegaConf.load(resumes[max(resumes)] if resumes else output / "config.yaml")


def read_lines(path):
    """The lines that belong to the final training, and the steps at which it was resumed.

    What a stopped run wrote after the checkpoint it was resumed from belongs to another training.
    """
    lines, resumed = [], []
    for number, text in enumerate(path.read_text().splitlines(), 1):
        try:
            line = json.loads(text)
        except ValueError:
            line = None  # cut off when the run was stopped; only a resume may follow
        if line and "resumed_from" in line:
            resumed.append(line["resumed_from"])
            lines = [old for old in lines if old and old["step"] <= resumed[-1]]
        else:
            lines.append(line)
    if None in lines:
        raise ValueError(f"{path} has a damaged line")
    return lines, resumed


def finished(output, steps):
    """Problems with the last checkpoint of a run of this many steps."""
    for name in (f"state/step-{steps:04d}/complete", f"weights/ema-step-{steps:04d}.safetensors"):
        if not (output / name).is_file():
            yield f"no {name}"


def rewinds(output):
    """The steps from which the training went on after it had already gone further, from train.log."""
    result, last = [], 0
    for step in map(int, re.findall(r"^step=(\d+) ", (output / "train.log").read_text(), re.M)):
        if step <= last:
            result.append(step - 1)
        last = step
    return result


def history_problems(output, resumed):
    """Resumes that left a trace in the folder but no note in an audit: resumed is given per process.

    Then the lines may be those of a continuation that was given up, and not of the final weights.
    """
    files = {int(p.stem.rpartition("-")[2]) for p in output.glob("config.resume-*.yaml")}
    again = Counter(rewinds(output))
    for rank, noted in resumed.items():
        missing = sorted((files - set(noted)) | set(again - Counter(noted)))
        if missing or noted != resumed[0]:
            yield (
                f"process {rank}: the audit notes resumes from {noted}, process 0 from {resumed[0]}, the run folder "
                f"shows {sorted(files | set(again))}: the audit cannot say which continuation produced the weights"
            )


def completeness(lines, steps, accumulation):
    """Problems with the sequence of steps and micro-batches of one process."""
    windows = []
    for line in lines:
        if not windows or windows[-1][0] != line["step"]:
            windows.append((line["step"], []))
        windows[-1][1].append(line["micro_batch"])
    found = [step for step, _ in windows]
    if found != list(range(1, steps + 1)):
        ends = f"{found[0]} to {found[-1]}" if found else "none"
        yield f"{len(found)} steps ({ends}) instead of 1 to {steps}"
    for number, (step, batches) in enumerate(windows):
        first = batches[0]
        if batches != list(range(first, first + len(batches))):
            yield f"step {step}: micro-batches {batches}"
        after = windows[number + 1][1][0] if number + 1 < len(windows) else None
        # The data set may end inside a window; the next one then starts with micro-batch 0.
        if len(batches) != accumulation and not (len(batches) < accumulation and after == 0):
            yield f"step {step}: {len(batches)} micro-batches instead of {accumulation}"
        if after not in (None, 0, batches[-1] + 1):
            yield f"step {step}: micro-batch {batches[-1]} is followed by {after}"


def images(line):
    """Per image its id and its lists."""
    names = (*LISTS, "eligible")
    if {len(line[name]) for name in names} != {len(line["ids"])}:
        raise ValueError(f"lists of different lengths: {line}")
    for number, name in enumerate(line["ids"]):
        yield name, *(line[n][number] for n in names)


def gate_problems(gate, seed, limits, line):
    """What is wrong with the instances of one micro-batch under this gate, in a run with this seed."""
    hints, cap = limits
    origin = seed + (line["step"] - 1) * 1000003 + line["micro_batch"] * 1009 + line["rank"]
    rng = random.Random(origin + GATE_SEED)
    for name, kept, hinted, common, supervised, eligible in images(line):
        both = [n for n in common if n in hinted]
        wrong = {
            "all": supervised != common,
            "hinted": supervised != both,
            "random_matched": len(supervised) != len(both) or not set(supervised) <= set(common),
        }[gate]
        if gate == "random_matched" and supervised != sorted(rng.sample(common, len(both))):
            yield f"{name}: supervised {supervised} is not the draw of seed {seed}"
        if wrong:
            yield f"{name}: supervised {supervised}, common {common}, hinted {hinted}"
        if any(len(set(items)) != len(items) for items in (kept, hinted, common, supervised)):
            yield f"{name}: an instance is listed twice"
        if not set(hinted) <= set(kept) or len(hinted) > hints:
            yield f"{name}: hinted {hinted}, kept {kept}"
        if len(common) != min(eligible, cap):
            yield f"{name}: {len(common)} common of {eligible} eligible instances"


def report(kind, problems):
    problems = list(problems)
    for problem in problems[:SHOWN]:
        print(f"FAILED {kind}: {problem}")
    if len(problems) > SHOWN:
        print(f"FAILED {kind}: and {len(problems) - SHOWN} more")
    return not problems


def read_run(path):
    """(gate, {rank: lines}, whether it is right by itself, whether it is finished), numbers printed."""
    output = path.parent if path.name == "ocr_audit" else path
    config = settings(output)
    gate, good = config.loss.ocr.gate, True
    if gate not in GATES:
        raise ValueError(f"{output}: unknown loss.ocr.gate {gate}")
    files = {int(re.fullmatch(r"rank-(\d+)", p.stem)[1]): p for p in output.glob("ocr_audit/rank-*.jsonl")}
    if sorted(files) != list(range(len(files))) or not files:
        raise ValueError(f"{output}: audits of the processes {sorted(files)}")
    devices = config.text.prompt_device
    if OmegaConf.is_list(devices) and len(devices) != len(files):
        raise ValueError(f"{output}: audits of {len(files)} processes, but {len(devices)} have trained")
    steps, seed = config.train.max_steps, OmegaConf.load(output / "config.yaml").train.seed
    done = report(f"{gate} finished", finished(output, steps))
    ranks, resumed = {}, {}
    for rank, file in sorted(files.items()):
        ranks[rank], resumed[rank] = read_lines(file)
        sequence = completeness(ranks[rank], steps, config.train.gradient_accumulation_steps)
        good &= report(f"{gate} complete, process {rank}", sequence)
        good &= report(
            f"{gate} process {rank}",
            (f"line of process {line['rank']}" for line in ranks[rank] if line["rank"] != rank),
        )
        limits = config.text.max_instances, config.loss.ocr.max_instances
        good &= report(
            f"{gate} gate, process {rank}",
            (
                f"step {line['step']}, micro-batch {line['micro_batch']}, {problem}"
                for line in ranks[rank]
                for problem in gate_problems(gate, seed, limits, line)
            ),
        )
    good &= report(f"{gate} history", history_problems(output, resumed))
    totals = dict.fromkeys(("images", "ocr_eligible", "ocr_set", "ocr_hinted", "ocr_count"), 0)
    hinted_supervised, expected = 0, 0.0
    for line in (line for lines in ranks.values() for line in lines):
        for _, _, hinted, common, supervised, eligible in images(line):
            both = len(set(common) & set(hinted))
            for name, value in zip(totals, (1, eligible, len(common), both, len(supervised))):
                totals[name] += value
            hinted_supervised += len(set(supervised) & set(hinted))
            expected += both * both / len(common) if common else 0
    print(f"{gate}: {output}")
    print(f"    {len(ranks)} processes, {sum(map(len, ranks.values()))} micro-batches, totals {totals}")
    line = f"    {hinted_supervised} of the {totals['ocr_count']} supervised words were hinted"
    print(line + (f" ({expected:.1f} expected by chance)" if gate == "random_matched" else ""))
    if any(resumed.values()):
        steps = {rank: found for rank, found in resumed.items() if found}
        print(f"    resumed from the steps {steps} (per process): from there on it draws other images")
    return gate, ranks, good, done


def differences(first, second):
    """(step, what) where two runs did not see or hint the same, in the order of the training."""
    if first.keys() != second.keys():
        yield 1, f"step 1: {len(first)} and {len(second)} processes"
        return
    for number in range(max(map(len, [*first.values(), *second.values()]))):
        for rank in sorted(first):
            one, two = (run[rank][number] if number < len(run[rank]) else None for run in (first, second))
            if one is None and two is None:
                continue
            line = one or two
            place = f"step {line['step']}, process {rank}, micro-batch {line['micro_batch']}"
            if one is None or two is None:
                yield line["step"], f"{place}: missing in one of them"
            else:
                names = [n for n in ("step", "micro_batch", *SHARED) if one[n] != two[n]]
                if names:
                    yield line["step"], f"{place}: other {', '.join(names)}"


def matched(name, other, runs):
    """The last step up to which two runs agree, None if they do everywhere.

    Prints the first micro-batch at which they do not.
    """
    problems = list(differences(runs[name], runs[other]))
    if not problems:
        print(f"{name} and {other} agree in every micro-batch")
        return None
    step, first = problems[0]
    print(f"FAILED matched: {name} and {other} stop agreeing at {first}")
    print(f"    {len(problems)} micro-batches differ in all")
    return step - 1


def compare(paths):
    """Whether the three runs are finished, right and matched."""
    runs, good, unfinished = {}, True, []
    for path in paths:
        gate, ranks, right, done = read_run(Path(path).resolve())
        if gate in runs:
            raise ValueError(f"two runs with loss.ocr.gate: {gate}")
        runs[gate], good = ranks, good and right and done
        unfinished += [] if done else [gate]
    common = [matched("all", gate, runs) for gate in GATES[1:]]
    good &= common == [None, None]
    if unfinished:
        ends = [lines[-1]["step"] if lines else 0 for ranks in runs.values() for lines in ranks.values()]
        step = min([*ends, *(last for last in common if last is not None)])
        print(f"agreement up to step {step}, run not finished: {', '.join(unfinished)}")
    if good:  # the same lines in all runs
        chosen = {
            gate: [line["supervised"] for lines in ranks.values() for line in lines]
            for gate, ranks in runs.items()
        }
        for first, second in (("all", "hinted"), ("all", "random_matched"), ("hinted", "random_matched")):
            count = sum(a != b for a, b in zip(chosen[first], chosen[second]))
            print(f"{first} and {second} supervise other words in {count} of {len(chosen[first])} micro-batches")
            if not count:
                good = report("effect", [f"{first} and {second} supervise the same words everywhere"])
    return good


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs=3, metavar="RUN", help="Output folder of a run")
    args = parser.parse_args()
    try:
        good = compare(args.runs)
    except (OSError, ValueError, KeyError) as problem:
        sys.exit(f"FAILED: {type(problem).__name__}: {problem}")
    if not good:
        sys.exit("FAILED: the three runs are not matched partial-guidance runs, see above")
    print("ok     the three runs are complete, follow their gates and saw the same images, hints and words")


if __name__ == "__main__":
    main()
