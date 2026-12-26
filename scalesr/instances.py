import math

import cv2
import numpy as np


CELL = 32
MAX_TEXT_LENGTH = 25
TEXT_DEFAULTS = {
    "mode": "none",
    "visibility": "all",
    "position": False,
    "slot": "think",
    "template": ' "{text}"',
    "global_template": " The image features the texts {list}.",
    "dilate": 0,
    "max_instances": 32,
    "instance_dropout": 0.0,
    "prompt_dropout": 0.0,
    "prompt_device": None,
}
CHOICES = {
    "mode": ("none", "global_seq", "branch"),
    "visibility": ("all", "focus", "bind"),
    "slot": ("think", "user"),
}


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def text_config(values=None):
    values = dict(values or {})
    unknown = sorted(values.keys() - TEXT_DEFAULTS.keys())
    if unknown:
        raise ValueError(f"Unknown text options: {unknown}")
    config = {**TEXT_DEFAULTS, **values}
    for name, choices in CHOICES.items():
        if config[name] not in choices:
            raise ValueError(f"text.{name} must be one of {choices}: {config[name]}")
    if not isinstance(config["position"], bool):
        raise ValueError("text.position must be true or false")
    if config["mode"] == "global_seq" and (config["visibility"] != "all" or config["position"]):
        raise ValueError("text.visibility and text.position need text.mode: branch")
    if "{text}" not in config["template"] or "{list}" not in config["global_template"]:
        raise ValueError("text.template needs {text} and text.global_template needs {list}")
    for name, minimum in (("dilate", 0), ("max_instances", 1)):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"text.{name} must be an integer of at least {minimum}")
    for name in ("instance_dropout", "prompt_dropout"):
        if not is_number(config[name]) or not 0 <= config[name] <= 1:
            raise ValueError(f"text.{name} must be a number in [0, 1]")
    return config


def eligible_text(text):
    return 0 < len(text) <= MAX_TEXT_LENGTH and all(32 <= ord(char) <= 126 for char in text)


def polygon_points(polygon):
    points = np.asarray(polygon, dtype=np.float64)
    valid = points.ndim == 2 and points.shape[1] == 2 and len(points) >= 3
    if not valid or not np.isfinite(points).all():
        raise ValueError("A polygon must be a finite list of at least three [x, y] points")
    return points


def polygon_cells(polygon, grid, dilate=0):
    """Boolean (rows, columns) map of the 32-px cells the polygon, boundary included, touches."""
    height, width = grid
    canvas = np.zeros((height * CELL, width * CELL), dtype=np.uint8)
    points = np.floor(polygon_points(polygon)).astype(np.int32)
    cv2.fillPoly(canvas, [points], 1)
    cells = canvas.reshape(height, CELL, width, CELL).max((1, 3))
    if dilate:
        cells = cv2.dilate(cells, np.ones((2 * dilate + 1, 2 * dilate + 1), dtype=np.uint8))
    return cells.astype(bool)


def select_instances(instances, config, grid):
    """The (instance, cells) pairs used for conditioning: text filter, on the image, then the cap."""
    selected = []
    for instance in instances:
        if len(selected) == config["max_instances"]:
            break
        if eligible_text(instance["text"]):
            cells = polygon_cells(instance["polygon"], grid, config["dilate"])
            if cells.any():
                selected.append((instance, cells))
    return selected


def drop_instances(batch, config, rng):
    kept = []
    for instances in batch:
        if rng.random() < config["prompt_dropout"]:
            kept.append([])
        else:
            kept.append([item for item in instances if rng.random() >= config["instance_dropout"]])
    return kept


def self_intersects(polygon):
    """True unless the closed polygon is simple; touching edges and zero area count as crossing."""
    points = polygon_points(polygon)
    points = points[(points != np.roll(points, 1, 0)).any(1)]
    count = len(points)
    if count < 3:
        return True

    def orient(a, b, c):
        return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])

    start, stop = points, np.roll(points, -1, 0)
    after = np.roll(points, -2, 0)
    if ((orient(start, stop, after) == 0) & (((stop - start) * (after - stop)).sum(1) < 0)).any():
        return True
    first, second = np.triu_indices(count, 2)
    keep = ~((first == 0) & (second == count - 1))
    a, b = start[first[keep]], stop[first[keep]]
    c, d = start[second[keep]], stop[second[keep]]
    sides = (orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b))
    signs = [np.sign(side) for side in sides]
    if ((signs[0] * signs[1] < 0) & (signs[2] * signs[3] < 0)).any():
        return True
    ends = ((a, b, c), (a, b, d), (c, d, a), (c, d, b))
    for side, (p, q, point) in zip(sides, ends):
        inside = (point >= np.minimum(p, q)).all(1) & (point <= np.maximum(p, q)).all(1)
        if ((side == 0) & inside).any():
            return True
    return False
