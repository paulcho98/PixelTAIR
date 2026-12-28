"""What the model is really conditioned on (ScaleSR environment, CPU).

`select_instances` of scalesr, with the text configuration of cell C4 and the grid of scripts/oracle_text.py,
decides it: printable ASCII, 1 to 25 characters, region on the image, and of these the first 32 of the list.
A ground-truth word is CONDITIONABLE if it is selected from the full ground-truth list of its image, in the
order of the manifest. A word that is not is never given to the model by a ground-truth-derived condition.
"""
import conventions  # noqa: F401  puts this tree on the path

from scalesr.instances import select_instances, text_config

# CELLS["C4"] and GRID of scripts/oracle_text.py, whose import would load the whole pipeline;
# restore_conditions.py compares every record of the runner with the selection made here.
CONFIG = text_config({"mode": "branch", "slot": "think", "visibility": "bind", "position": False})
GRID = (16, 16)


def selected(instances):
    """Indexes of the instances the model is conditioned on, in their order."""
    numbered = [{"text": item["text"], "polygon": item["polygon"], "number": n} for n, item in enumerate(instances)]
    return [item["number"] for item, _ in select_instances(numbered, CONFIG, GRID)]


def conditionable(rows):
    """{id: [bool per ground-truth word]}"""
    found = {}
    for row in rows:
        chosen = set(selected(row["instances"]))
        found[row["id"]] = [index in chosen for index in range(len(row["instances"]))]
    return found
