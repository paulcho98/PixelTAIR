"""The fixed donor image of every image with candidates, for wrong_image_grounded_kv (CPU).

    python donors.py [--output FILE]

A permutation without fixed points of the images that have candidates, so that every donor also shows text that the
reader read. For every pair: no normalized string of the donor (candidates and ground truth) is one of the target's
(candidates and ground truth); the two are not parts of the same photograph (`photograph`); and their low-quality
files differ. Donors are tried in the order of a digest of the salt and both ids, and the permutation is
completed by augmenting paths, so that it depends on nothing but the frozen files and the salt.
"""

import argparse
import hashlib
import re
from pathlib import Path

import frozen

SALT = "pixeltair phase2 grounded kv donors"


def photograph(name):
    """The camera's image: DSC_0972_x4_12_crop_0 and DSC_0972_x4_3_crop_0 are parts of one, Canon_001_HR_crop_1 of another."""
    stem = re.sub(r"_(HR|x\d+|x\d+_\d+)_crop_\d+$", "", name)
    if stem == name:
        raise ValueError(f"The id {name} does not name a crop of a photograph")
    return stem


def strings(instances, normalize):
    """Normalized strings; the empty one, of a text without letters and digits, counts like any other."""
    return {normalize(item["text"]) for item in instances}


def order(target, names):
    return sorted(names, key=lambda name: hashlib.sha256(f"{SALT}:{target}:{name}".encode()).hexdigest())


def donor_map(rows, truth, normalize, content):
    """{target id: donor id}. truth: {id: ground-truth row}; content: {id: anything that identifies the image}."""
    names = [row["id"] for row in rows if row["instances"]]
    texts = {
        row["id"]: strings(row["instances"], normalize) | strings(truth[row["id"]]["instances"], normalize)
        for row in rows
        if row["instances"]
    }

    def allowed(target, donor):
        return (
            photograph(target) != photograph(donor)
            and content[target] != content[donor]
            and not texts[target] & texts[donor]
        )

    options = {name: [donor for donor in order(name, names) if allowed(name, donor)] for name in names}
    taker = {}  # donor -> target

    def assign(target):
        """Breadth first along alternating paths; no recursion."""
        queue, reached = [target], {}
        for current in queue:
            for donor in options[current]:
                if donor in reached:
                    continue
                reached[donor] = current
                if donor in taker:
                    queue.append(taker[donor])
                    continue
                while True:  # give every target on the path its next donor
                    current = reached[donor]
                    previous = next((d for d, t in taker.items() if t == current), None)
                    taker[donor] = current
                    if current == target:
                        return True
                    donor = previous
        return False

    for name in names:
        if not assign(name):
            raise ValueError(f"No donor permutation exists: {name} is left over")
    result = {target: donor for donor, target in taker.items()}
    if sorted(result) != sorted(names) or sorted(result.values()) != sorted(names):
        raise RuntimeError("The donor map is not a permutation")
    if not all(allowed(target, donor) for target, donor in result.items()):
        raise RuntimeError("The donor map breaks its own rule")
    return {name: result[name] for name in names}


def frozen_donors(rows):
    from evalcommon import normalize_text

    truth = {row["id"]: row for row in frozen.read_lines(frozen.TRUTH)}
    content = {row["id"]: frozen.file_sha256(row["lq"]) for row in rows}
    return donor_map(rows, truth, normalize_text, content)


def record_of(donors):
    return {"salt": SALT, "images": len(donors), "donors_sha256": frozen.digest(donors), "donors": donors}


def recorded_donors(rows, path=None):
    """The map computed now, which must be the recorded one."""
    found, path = record_of(frozen_donors(rows)), Path(path or frozen.OUTPUT / "donor_map.json")
    if not path.is_file() or frozen.read_json(path) != found:
        raise ValueError(f"{path} is missing or is not the donor map of these files: run donors.py")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=frozen.OUTPUT / "donor_map.json")
    args = parser.parse_args()
    frozen.frozen_inputs()
    found = record_of(frozen_donors(frozen.read_lines(frozen.CANDIDATES)))
    if args.output.is_file() and frozen.read_json(args.output) != found:
        raise ValueError(f"{args.output} holds another map; it is fixed and is not replaced")
    frozen.write_json(args.output, found)
    print(found["images"], "donors", found["donors_sha256"])


if __name__ == "__main__":
    main()
