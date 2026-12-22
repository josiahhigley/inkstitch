# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""The quick review: what could go wrong on the machine, in words which help, with a fix wherever there is one.

A normal design has no message at all.  A message which is always there is a message nobody reads.
"""

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from lib.threads.similar import CLOSE_COLORS, color_distance

from . import machine
from .engine import Stitched
from .fabrics import Fabric, get_fabric
from .lettering import smallest_height
from .machine import UNITS_PER_MM, MachineBlock
from .model import Hoop, Item, text_settings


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
    # From the start to the last stitch: the needle and the trims, and a person who changes the thread
    minutes: int = 0
    stitching_minutes: float = 0.0
    changing_minutes: float = 0.0
    # the longest time the machine works without somebody who changes the thread
    longest_minutes: float = 0.0
    # meters, and how much of a full bobbin that is
    thread_length: float = 0.0
    bobbin_length: float = 0.0
    bobbins: float = 0.0
    bounds: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    # how the embroidery will feel: "soft", "medium" or "stiff"
    stiffness: str = "soft"


# Density is measured in squares with this side length
DENSITY_CELL_MM = 2.0
# Millimeters of thread per mm².  One layer of fill with underlay is about 6.5.  Brother warns about three layers.
DENSE_THREAD = 14.0
TOO_DENSE_THREAD = 20.0
# Purchased designs keep their stitches when they are resized
RESIZE_OK = 0.10
RESIZE_LIMIT = 0.20
# Longer stitches than this lie loosely on the fabric.  A few are normal, for example to get to the next letter.
LONG_STITCH_MM = 10.0
MANY_LONG_STITCHES = 40
# Soft caps have about this much room above the seam
CAP_HEIGHT_MM = 45.0
SIZE_TOLERANCE_MM = 0.05

NO_COLORS = "This file has no colors, only the places where the thread changes. The colors you see are made up: choose your own."


def run_checks(stitched: Stitched, stats: Stats, blocks: Sequence[MachineBlock]) -> List[Check]:
    checks: List[Check] = []
    fabric = get_fabric(stitched.project.fabric)
    for item in stitched.project.items:
        if item.id in stitched.items:
            checks += _item_checks(stitched, item, fabric)
    if blocks:
        checks += _hoop_checks(stitched, stats, fabric)
        checks += _limit_checks(stats)
        checks += _density_checks([run.points / UNITS_PER_MM for block in blocks for run in block.runs])
        checks += _stitch_checks(blocks)
        checks += _stabilizer_checks(stats, fabric)
        checks += _color_checks(stitched, blocks)
    order = {"error": 0, "warning": 1, "tip": 2}
    return sorted(checks, key=lambda check: order[check.level])


# ------------------------------------------------------------------------------------------------------------ items

def _item_checks(stitched: Stitched, item: Item, fabric: Fabric) -> List[Check]:
    result = stitched.items[item.id]
    name = item.name or text_settings(item).text or {"text": "The text", "design": "The design"}.get(item.type, "The picture")
    checks = [Check("item-error", "error", f"“{name}” has a problem", message, item.id) for message in result.errors]
    notes = [note for note in result.notes if note != NO_COLORS or not item.colors]
    if notes:
        checks.append(Check("item-note", "tip", f"About “{name}”", " ".join(note if note.endswith(".") else note + "." for note in notes), item.id))
    if result.grade == "poor":
        checks.append(Check("picture-poor", "warning", f"“{name}” will be hard to stitch well", result.advice, item.id))
    if item.type == "design" and item.width and result.natural_size[0]:
        checks += _resize_checks(item, name, item.width / result.natural_size[0])
    if item.type == "text" and result.units:
        checks += _small_text_checks(item, name, fabric)
    return checks


def _small_text_checks(item: Item, name: str, fabric: Fabric) -> List[Check]:
    settings = text_settings(item)
    smallest = smallest_height(settings, fabric)
    if settings.height >= smallest - SIZE_TOLERANCE_MM:
        return []
    return [Check("small-text", "warning", f"“{name}” is very small for this fabric",
                  f"This font is easy to read from {smallest:g} mm on this fabric ({fabric.name}). Fonts with thick letters can be smaller.",
                  item.id, Fix(f"Make it {smallest:g} mm", [_change(item, "settings.height", smallest)]))]


def _resize_checks(item: Item, name: str, scale: float) -> List[Check]:
    if abs(scale - 1) <= RESIZE_OK + 1e-3:
        return []
    percent = f"{abs(scale - 1) * 100:.0f}% {'larger' if scale > 1 else 'smaller'}"
    detail = "The number of stitches stays the same, so " + (
        "gaps can show between them." if scale > 1 else "they get crowded: the fabric turns stiff and needles can break.")
    limit = 1 + RESIZE_OK if scale > 1 else 1 - RESIZE_OK
    level = "warning" if abs(scale - 1) > RESIZE_LIMIT + 1e-3 else "tip"
    if level == "warning":
        detail += " Many shops sell the same design in several sizes."
    return [Check("resized", level, f"“{name}” is {percent} than the original", detail, item.id,
                  Fix(f"Use {limit * 100:.0f}%", [_change(item, "width", round(item.width / scale * limit, 1))]))]


# ------------------------------------------------------------------------------------------------------- whole design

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


def _fits(width: float, height: float, hoop: Hoop) -> bool:
    return width <= hoop.width + SIZE_TOLERANCE_MM and height <= hoop.height + SIZE_TOLERANCE_MM


def must_be_turned(hoop: Hoop, stats: Stats) -> bool:
    """The design is wider than the hoop, but fits sideways."""
    return not _fits(stats.width, stats.height, hoop) and _fits(stats.height, stats.width, hoop)


def _hoop_checks(stitched: Stitched, stats: Stats, fabric: Fabric) -> List[Check]:
    hoop = stitched.project.hoop
    items = [item for item in stitched.project.items if not item.hidden]
    if must_be_turned(hoop, stats):
        # The machine puts every design in the middle, so the position doesn't matter
        dx, dy = -(stats.bounds[0] + stats.bounds[2]) / 2, -(stats.bounds[1] + stats.bounds[3]) / 2
        changes = [change for item in items for change in (_change(item, "rotation", (item.rotation + 90) % 360),
                                                           _change(item, "x", round(-(item.y + dy), 2)), _change(item, "y", round(item.x + dx, 2)))]
        return [Check("turned", "tip", "It fits into the hoop sideways",
                      "The file for the machine will be turned: the top of the design points to the right side of the hoop. "
                      "Hoop your fabric that way.",
                      fix=Fix("Show it turned", changes))]
    if not _fits(stats.width, stats.height, hoop):
        detail = f"It is {stats.width:.0f} × {stats.height:.0f} mm, the hoop has {hoop.width:.0f} × {hoop.height:.0f} mm."
        factor = max(min(hoop.width / stats.width, hoop.height / stats.height), min(hoop.width / stats.height, hoop.height / stats.width)) * 0.97
        return [Check("too-large", "error", "Too big for the hoop", detail, fix=_scale_fix(stitched, items, factor, "Make it fit"))]

    left, top, right, bottom = stats.bounds
    if left < -hoop.width / 2 - SIZE_TOLERANCE_MM or right > hoop.width / 2 + SIZE_TOLERANCE_MM or \
            top < -hoop.height / 2 - SIZE_TOLERANCE_MM or bottom > hoop.height / 2 + SIZE_TOLERANCE_MM:
        dx, dy = -(left + right) / 2, -(top + bottom) / 2
        fix = Fix("Center everything", [change for item in stitched.project.items for change in
                                        (_change(item, "x", round(item.x + dx, 2)), _change(item, "y", round(item.y + dy, 2)))])
        return [Check("outside", "error", "Part of the design is outside of the hoop", fix=fix)]
    if fabric.id == "cap" and stats.height > CAP_HEIGHT_MM + SIZE_TOLERANCE_MM:
        return [Check("cap-height", "warning", "Too high for a cap",
                      f"It is {stats.height:.0f} mm high. Above {CAP_HEIGHT_MM:.0f} mm most caps get too round to lie flat.",
                      fix=_scale_fix(stitched, items, CAP_HEIGHT_MM / stats.height * 0.99, "Make it smaller"))]
    return []


def _scale_fix(stitched: Stitched, items: List[Item], factor: float, label: str) -> Optional[Fix]:
    """Only for a single item: the parts of a bigger design shouldn't change behind the back of the user."""
    if len(items) != 1:
        return None
    item = items[0]
    key, value = ("settings.height", text_settings(item).height) if item.type == "text" else \
        ("width", item.width or stitched.items[item.id].size[0])
    return Fix(label, [_change(item, key, round(value * factor, 1)), _change(item, "x", 0), _change(item, "y", 0)])


def _stabilizer_checks(stats: Stats, fabric: Fabric) -> List[Check]:
    if stats.stitches <= fabric.many_stitches:
        return []
    several = "layers" in fabric.stabilizer
    kind = fabric.stabilizer.split(",")[0].lower()
    more = "three layers" if several or stats.stitches > 2.5 * fabric.many_stitches else "two layers"
    return [Check("stabilizer", "tip", f"Use {more} of stabilizer",
                  f"{stats.stitches:,} stitches pull a lot on this fabric ({fabric.name}). With {more} of {kind} it stays flat.")]


# ---------------------------------------------------------------------------------------------------------- stitches

def thread_density(runs: Sequence[np.ndarray]) -> np.ndarray:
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


def stiffness(blocks: Sequence[MachineBlock], fabric: Fabric) -> str:
    """How the embroidery feels: much thread on a large area is stiff, and thin fabric feels it more."""
    density = thread_density([run.points / UNITS_PER_MM for block in blocks for run in block.runs])
    filled = density[density > 2]
    if not len(filled):
        return "soft"
    area = len(filled) * DENSITY_CELL_MM ** 2 / 100
    size = 0.6 + 0.4 * min(area / 40, 1)
    thin = (12000 / fabric.many_stitches) ** 0.25
    value = float(filled.mean()) * size * thin
    return "soft" if value < 4 else "medium" if value < 8 else "stiff"


def _density_checks(runs: Sequence[np.ndarray]) -> List[Check]:
    density = thread_density(runs)
    # a few dense spots are normal, for example where lines meet
    very_dense, dense = (density > TOO_DENSE_THREAD).sum(), (density > DENSE_THREAD).sum()
    if very_dense >= max(5, 0.02 * len(density)) or dense >= max(8, 0.1 * len(density)):
        return [Check("density", "warning", "Very dense in places",
                      "Many stitches lie on top of each other there. The fabric turns stiff and needles can break. "
                      "Make the design bigger or use fewer layers.")]
    return []


def _stitch_checks(blocks: Sequence[MachineBlock]) -> List[Check]:
    lengths = np.concatenate([np.hypot(*np.diff(run.points, axis=0).T) for block in blocks for run in block.runs]) / UNITS_PER_MM
    if (lengths > LONG_STITCH_MM).sum() >= max(MANY_LONG_STITCHES, 0.01 * len(lengths)):
        return [Check("long-stitches", "warning", "Long, loose stitches",
                      f"Many stitches are longer than {LONG_STITCH_MM:.0f} mm. They catch on things and don't survive many washes: "
                      "fine for a picture on the wall, not for clothes.")]
    return []


# ------------------------------------------------------------------------------------------------------------ colors

def _color_checks(stitched: Stitched, blocks: Sequence[MachineBlock]) -> List[Check]:
    """Two threads which look the same are one thread change too many."""
    order = [block.color for block in blocks]
    amounts: Dict[str, int] = {}
    for block in blocks:
        amounts[block.color] = amounts.get(block.color, 0) + block.stitches
    pairs: List[Tuple[float, str, str]] = []
    for first, second in combinations(amounts, 2):
        distance = color_distance(machine.rgb(first), machine.rgb(second))
        # a color which somebody has chosen stays
        if distance < CLOSE_COLORS and not {first, second} <= _chosen(stitched.project.items):
            pairs.append((distance, first, second))
    for _distance, first, second in sorted(pairs):
        keep, replaced = (first, second) if amounts[first] >= amounts[second] else (second, first)
        saved = _changes(order) - _changes([keep if color == replaced else color for color in order])
        changes = _replace_color(stitched, replaced, keep)
        if saved > 0 and changes:
            name = machine.assign_machine_threads([machine.rgb(keep)])[machine.rgb(keep)].name.lower()
            less_work = "a thread change" if saved == 1 else f"{saved} thread changes"
            return [Check("similar-colors", "tip", "Two threads look almost the same", f"Use one {name} for both and save {less_work}.",
                          fix=Fix("Use one thread", changes))]
    return []


def _chosen(items: Sequence[Item]) -> Set[str]:
    return {color.lower() for item in items for color in item.colors.values() if color}


def _changes(order: Sequence[str]) -> int:
    return sum(first != second for first, second in zip(order, order[1:]))


def _replace_color(stitched: Stitched, replaced: str, keep: str) -> List[Dict[str, Any]]:
    changes = []
    for item in stitched.project.items:
        if item.id in stitched.items:
            colors = dict(item.colors)
            for source in stitched.items[item.id].colors:
                if (colors.get(source, source) or "").lower() == replaced:
                    colors[source] = keep
            if colors != item.colors:
                changes.append(_change(item, "colors", colors))
    return changes


def _change(item: Item, key: str, value: Any) -> Dict[str, Any]:
    return {"item": item.id, "key": key, "value": value}
