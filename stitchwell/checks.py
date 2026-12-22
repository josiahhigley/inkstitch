# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""The quick review: what could go wrong on the machine, in words which help, with a fix wherever there is one."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from . import machine
from .engine import Stitched
from .fabrics import get_fabric
from .model import Item, text_settings


@dataclass
class Fix:
    """Changes to the project which solve a problem.

    changes: [{"item": id or None for the project, "key": "width", "value": 80}], dots in keys reach into settings.
    """
    label: str
    changes: List[Dict[str, Any]]


@dataclass
class Check:
    id: str
    # "error": this can't be stitched, "warning": have a look, "tip": good to know
    level: str
    title: str
    detail: str = ""
    item: Optional[str] = None
    fix: Optional[Fix] = None


@dataclass
class Stats:
    stitches: int = 0
    width: float = 0.0
    height: float = 0.0
    thread_changes: int = 0
    trims: int = 0
    minutes: int = 0
    bounds: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])


# Density is measured in squares with this side length
DENSITY_CELL_MM = 2.0
# Millimeters of thread per mm².  One layer of fill with underlay is about 6.5.  Brother warns about three layers.
DENSE_THREAD = 14.0
TOO_DENSE_THREAD = 20.0
# Purchased designs keep their stitches when they are resized
RESIZE_OK = 0.10
RESIZE_LIMIT = 0.20


def run_checks(stitched: Stitched, stats: Stats, runs: List[np.ndarray]) -> List[Check]:
    checks: List[Check] = []
    for item in stitched.project.items:
        if item.id in stitched.items:
            checks += _item_checks(stitched, item)
    if runs:
        checks += _hoop_checks(stitched, stats)
        checks += _limit_checks(stats)
        checks += _density_checks(runs)
    order = {"error": 0, "warning": 1, "tip": 2}
    return sorted(checks, key=lambda check: order[check.level])


def _item_checks(stitched: Stitched, item: Item) -> List[Check]:
    result = stitched.items[item.id]
    name = item.name or text_settings(item).text or item.type
    checks = [Check("item-error", "error", f"“{name}” has a problem", message, item.id) for message in result.errors]
    checks += [Check("item-note", "tip", message, item=item.id) for message in result.notes]
    if result.grade == "poor":
        checks.append(Check("picture-poor", "warning", f"“{name}” will be hard to stitch well", result.advice, item.id))
    if item.type == "design" and item.width and result.natural_size[0]:
        checks += _resize_checks(item, name, item.width / result.natural_size[0])
    if item.type == "text":
        fabric = get_fabric(stitched.project.fabric)
        if result.units and text_settings(item).height < fabric.min_letter_height:
            checks.append(Check("small-text", "warning", f"“{name}” is very small for this fabric",
                                f"On {fabric.name} letters should be at least {fabric.min_letter_height:g} mm high.", item.id,
                                Fix(f"Make it {fabric.min_letter_height:g} mm", [_change(item, "settings.height", fabric.min_letter_height)])))
    return checks


def _resize_checks(item: Item, name: str, scale: float) -> List[Check]:
    if abs(scale - 1) <= RESIZE_OK + 1e-3:
        return []
    percent = f"{abs(scale - 1) * 100:.0f}% {'larger' if scale > 1 else 'smaller'}"
    detail = "The number of stitches stays the same, so " + (
        "gaps can show between them." if scale > 1 else "they get crowded: the fabric turns stiff and needles can break.")
    level = "error" if abs(scale - 1) > 2 * RESIZE_LIMIT else "warning"
    limit = 1 + RESIZE_OK if scale > 1 else 1 - RESIZE_OK
    return [Check("resized", level, f"“{name}” is {percent} than the original", detail, item.id,
                  Fix(f"Use {limit * 100:.0f}%", [_change(item, "width", round(item.width / scale * limit, 1))]))]


def _limit_checks(stats: Stats) -> List[Check]:
    checks = []
    if stats.stitches > machine.MAX_STITCHES:
        level = "error" if stats.stitches > machine.HARD_MAX_STITCHES else "warning"
        checks.append(Check("too-many-stitches", level, f"{stats.stitches:,} stitches are a lot for the machine",
                            f"Brother gives {machine.MAX_STITCHES:,} as the limit for this hoop. Use fewer details or make it smaller."))
    if stats.thread_changes + 1 > machine.MAX_COLOR_BLOCKS:
        checks.append(Check("too-many-colors", "error", f"{stats.thread_changes + 1} color steps are too many for the machine",
                            f"It takes up to {machine.MAX_COLOR_BLOCKS}. Use fewer colors."))
    return checks


def _hoop_checks(stitched: Stitched, stats: Stats) -> List[Check]:
    hoop = stitched.project.hoop
    left, top, right, bottom = stats.bounds
    tolerance = 0.05
    if stats.width > hoop.width + tolerance or stats.height > hoop.height + tolerance:
        detail = f"It is {stats.width:.0f} × {stats.height:.0f} mm, the hoop has {hoop.width:.0f} × {hoop.height:.0f} mm."
        fix = None
        items = [item for item in stitched.project.items if not item.hidden]
        if len(items) == 1:
            item = items[0]
            if stats.height <= hoop.width and stats.width <= hoop.height:
                fix = Fix("Turn it", [_change(item, "rotation", (item.rotation + 90) % 360), _change(item, "x", 0), _change(item, "y", 0)])
            else:
                factor = min(hoop.width / stats.width, hoop.height / stats.height) * 0.97
                key, value = ("settings.height", text_settings(item).height) if item.type == "text" else \
                    ("width", item.width or stitched.items[item.id].size[0])
                fix = Fix("Make it fit", [_change(item, key, round(value * factor, 1)), _change(item, "x", 0), _change(item, "y", 0)])
        return [Check("too-large", "error", "Too big for the hoop", detail, fix=fix)]
    if left < -hoop.width / 2 - tolerance or right > hoop.width / 2 + tolerance or \
            top < -hoop.height / 2 - tolerance or bottom > hoop.height / 2 + tolerance:
        dx, dy = -(left + right) / 2, -(top + bottom) / 2
        fix = Fix("Center everything", [change for item in stitched.project.items for change in
                                        (_change(item, "x", round(item.x + dx, 2)), _change(item, "y", round(item.y + dy, 2)))])
        return [Check("outside", "error", "Part of the design is outside of the hoop", fix=fix)]
    return []


def thread_density(runs: List[np.ndarray]) -> np.ndarray:
    """Millimeters of thread per mm² for all squares which have stitches."""
    middles, lengths = [], []
    for run in runs:
        steps = np.diff(run, axis=0)
        length = np.hypot(steps[:, 0], steps[:, 1])
        # Long stitches cross several squares
        for part in range(4):
            middles.append(run[:-1] + steps * (part + 0.5) / 4)
            lengths.append(length / 4)
    cells = np.floor(np.concatenate(middles) / DENSITY_CELL_MM).astype(int)
    _cells, index = np.unique(cells, axis=0, return_inverse=True)
    return np.bincount(index.ravel(), weights=np.concatenate(lengths)) / DENSITY_CELL_MM ** 2


def _density_checks(runs: List[np.ndarray]) -> List[Check]:
    density = thread_density(runs)
    # a few dense spots are normal, for example where lines meet
    very_dense, dense = (density > TOO_DENSE_THREAD).sum(), (density > DENSE_THREAD).sum()
    if very_dense >= 5 or dense >= max(8, 0.1 * len(density)):
        return [Check("density", "warning", "Very dense in places",
                      "Many stitches lie on top of each other there. The fabric turns stiff and needles can break. "
                      "Make the design bigger or use fewer layers.")]
    return []


def _change(item: Item, key: str, value: Any) -> Dict[str, Any]:
    return {"item": item.id, "key": key, "value": value}
