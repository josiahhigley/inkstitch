# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""The quick review: what could go wrong on the machine, in words which help, with a fix wherever there is one.

A normal design has no message at all.  A message which is always there is a message nobody reads.
"""

from dataclasses import dataclass, field, replace
from functools import partial
from itertools import combinations
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from lib.threads.similar import CLOSE_COLORS, color_distance

from . import machine
from .digitize.grade import PALE_LINES
from .engine import Stitched, arrange, count_thread_changes
from .fabrics import Fabric, get_fabric
from .lettering import smallest_height
from .machine import UNITS_PER_MM, MachineBlock
from .model import Hoop, Item, Project, text_settings
from .units import duration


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
class Verdict:
    """What somebody reads while she chooses the settings of a picture: how well it will sew, and only what matters most."""
    # "good", "fair" or "poor"
    grade: str
    advice: str
    # it is only about the time, so another style may be quicker
    slow: bool = False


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
    # what has to be below the fabric
    stabilizer: str = ""
    # how far it has to be moved on the machine, see offset_on_machine
    offset: Optional[List[float]] = field(default_factory=lambda: [0.0, 0.0])


# Density is measured in squares with this side length
DENSITY_CELL_MM = 2.0
# Millimeters of thread per mm².  One layer of fill with underlay is about 6.5.  Brother warns about three layers.
DENSE_THREAD = 14.0
TOO_DENSE_THREAD = 20.0
# One square with so much thread is enough for a nest below the fabric.  Small letters, bought designs and pictures have up to 21.
NEST_THREAD = 26.0
# Purchased designs keep their stitches when they are resized
RESIZE_OK = 0.10
RESIZE_LIMIT = 0.20
# Longer stitches than this lie loosely on the fabric.  A few are normal, for example to get to the next letter.
LONG_STITCH_MM = 10.0
MANY_LONG_STITCHES = 40
# Soft caps have about this much room above the seam
CAP_HEIGHT_MM = 45.0
SIZE_TOLERANCE_MM = 0.05
# The machine stitches everything in the middle of the hoop.  Nobody hoops more exactly than the first distance, the second one is too much
# even if nothing has been moved: some pictures have more background on one side.
OFF_CENTER_MM = 5.0
FAR_OFF_CENTER_MM = 10.0
# Less than 0.05 in, which would be shown as 0.0 in
TINY_MOVE_MM = 1.3
# Nobody wants to have the design on its side for a few millimeters more
WORTH_TURNING = 1.05
# What fabrics.py says about fabrics which always need more than one layer
TWO_LAYERS = ", 2 layers"
LAYERS = {2: "two layers", 3: "three layers"}
# The machine knows 61 colors.  With more than this between a thread and the closest one of them its name is misleading (CIEDE2000).
OTHER_THREAD = 14.0
# so many pairs of threads which look the same are tried out
MAX_TRIED_PAIRS = 4
# A beginner doesn't expect that a picture needs more than the first one.  The second one is worse than colors which aren't quite right.
LONG_MINUTES, VERY_LONG_MINUTES = 60, 90
# Clip art has about 10 trims, and a filled photo can have more than 100
MANY_TRIMS = 40
# the checks which are about the settings of a picture and not about its place in the hoop, the most important one first
ABOUT_THE_PICTURE = ("too-many-stitches", "too-many-colors", "density", "long-stitches")

NO_COLORS = "This file has no colors, only the places where the thread changes. The colors you see are made up: choose your own."


# whether everything has room in the hoop if this item gets larger by this factor
HasRoom = Callable[[Item, float], bool]


def run_checks(stitched: Stitched, stats: Stats, blocks: Sequence[MachineBlock]) -> List[Check]:
    checks: List[Check] = []
    fabric = get_fabric(stitched.project.fabric)
    has_room = partial(_has_room, stitched.project, _item_bounds(blocks))
    for item in stitched.project.items:
        if item.id in stitched.items:
            checks += _item_checks(stitched, item, fabric, has_room)
    if blocks:
        checks += _hoop_checks(stitched, stats)
        checks += _limit_checks(stats)
        checks += _density_checks(stitched, [run.points / UNITS_PER_MM for block in blocks for run in block.runs])
        checks += _stitch_checks(blocks)
        checks += _stabilizer_checks(stats, fabric)
        checks += _color_checks(stitched, blocks)
        checks += _name_checks(stitched, blocks)
    order = {"error": 0, "warning": 1, "tip": 2}
    return sorted(checks, key=lambda check: order[check.level])


def verdict(stitched: Stitched, stats: Stats, checks: Sequence[Check]) -> Optional[Verdict]:
    """For a project with only one picture.  The converter knows how much the thread looks like the picture, the stitches tell the rest."""
    items = [item for item in stitched.project.items if not item.hidden]
    result = stitched.items.get(items[0].id) if len(items) == 1 and items[0].type == "picture" else None
    if result is None or not result.grade or not stats.stitches:
        return None
    grade, advice = result.grade, result.advice
    if advice == PALE_LINES and items[0].colors:
        # that was about the threads before she chose other ones
        grade, advice = "good", ""
    trims = (f"The machine has to cut the thread {stats.trims} times, and every cut can leave a small knot. "
             "Less detail or fewer colors make it cleaner.") if stats.trims > MANY_TRIMS else ""
    if grade == "poor":
        return Verdict("poor", advice)
    found = {check.id: check for check in checks}
    for name in ABOUT_THE_PICTURE:
        if name in found:
            return Verdict("poor", f"{found[name].title}. {found[name].detail}")
    if stats.minutes > (LONG_MINUTES if grade == "good" else VERY_LONG_MINUTES):
        return Verdict("fair", f"About {duration(stats.minutes)} at the machine.", slow=True)
    return Verdict("fair" if trims else grade, " ".join(filter(None, (advice, trims))))


# ------------------------------------------------------------------------------------------------------------ items

def _item_checks(stitched: Stitched, item: Item, fabric: Fabric, has_room: HasRoom) -> List[Check]:
    result = stitched.items[item.id]
    name = item.name or text_settings(item).text or {"text": "The text", "design": "The design"}.get(item.type, "The picture")
    checks = [Check("item-error", "error", f"“{name}” has a problem", message, item.id) for message in result.errors]
    # what makes it hard to stitch is said by the check below
    notes = [note for note in result.notes if (note != NO_COLORS or not item.colors) and not (result.grade == "poor" and note == result.advice)]
    if notes:
        checks.append(Check("item-note", "tip", f"About “{name}”", " ".join(note if note.endswith(".") else note + "." for note in notes), item.id))
    if result.grade == "poor":
        checks.append(Check("picture-poor", "warning", f"“{name}” will be hard to stitch well", result.advice, item.id))
    if item.type == "design" and item.width and result.natural_size[0]:
        checks += _resize_checks(item, name, item.width / result.natural_size[0], has_room)
    if item.type == "text" and result.units:
        checks += _small_text_checks(item, name, fabric, has_room)
    return checks


def _small_text_checks(item: Item, name: str, fabric: Fabric, has_room: HasRoom) -> List[Check]:
    settings = text_settings(item)
    smallest = smallest_height(settings, fabric)
    if settings.height >= smallest - SIZE_TOLERANCE_MM:
        return []
    detail = f"This font is easy to read from {smallest:g} mm on this fabric ({fabric.name}). "
    fix = None
    if has_room(item, smallest / settings.height):
        detail += "Fonts with thick letters can be smaller."
        fix = Fix(f"Make it {smallest:g} mm", [_change(item, "settings.height", smallest)])
    else:
        one_line = " " in settings.text.strip() and "\n" not in settings.text.strip() and settings.monogram in ("none", "")
        advice = "Write it in two lines or use" if one_line else "Use"
        detail += f"There is no room for that. {advice} a font with thick letters: they can be smaller."
    return [Check("small-text", "warning", f"“{name}” is very small for this fabric", detail, item.id, fix)]


def _resize_checks(item: Item, name: str, scale: float, has_room: HasRoom) -> List[Check]:
    if abs(scale - 1) <= RESIZE_OK + 1e-3:
        return []
    percent = f"{abs(scale - 1) * 100:.0f}% {'larger' if scale > 1 else 'smaller'}"
    detail = "The number of stitches stays the same, so " + (
        "gaps can show between them." if scale > 1 else "they get crowded: the fabric turns stiff and needles can break.")
    limit = 1 + RESIZE_OK if scale > 1 else 1 - RESIZE_OK
    level = "warning" if abs(scale - 1) > RESIZE_LIMIT + 1e-3 else "tip"
    fix = None
    if scale > 1 or has_room(item, limit / scale):
        fix = Fix(f"Use {limit * 100:.0f}%", [_change(item, "width", round(item.width / scale * limit, 1))])
    else:
        detail += " There is no room for a better size: look for a smaller version of it."
    if level == "warning":
        detail += " Many shops sell the same design in several sizes."
    return [Check("resized", level, f"“{name}” is {percent} than the original", detail, item.id, fix)]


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


def _item_bounds(blocks: Sequence[MachineBlock]) -> Dict[str, np.ndarray]:
    """[[left, top], [right, bottom]] of the stitches of each item in mm"""
    points: Dict[str, List[np.ndarray]] = {}
    for block in blocks:
        for run in block.runs:
            for owner, piece in run.pieces():
                points.setdefault(owner, []).append(piece)
    return {owner: np.array([np.min([piece.min(axis=0) for piece in pieces], axis=0), np.max([piece.max(axis=0) for piece in pieces], axis=0)])
            / UNITS_PER_MM for owner, pieces in points.items()}


def _has_room(project: Project, bounds: Dict[str, np.ndarray], item: Item, factor: float) -> bool:
    if item.id not in bounds:
        return True
    center = np.array([item.x, item.y])
    resized = {**bounds, item.id: center + (bounds[item.id] - center) * factor}
    width, height = np.max([box[1] for box in resized.values()], axis=0) - np.min([box[0] for box in resized.values()], axis=0)
    fits = _fits(width, height, project.hoop) or _fits(height, width, project.hoop)
    return fits and _height_on_cap(project, width, height) <= CAP_HEIGHT_MM + SIZE_TOLERANCE_MM


def _height_on_cap(project: Project, width: float, height: float) -> float:
    """How much of the height of a cap is needed.  0 for other fabrics."""
    if project.fabric != "cap":
        return 0.0
    # what lies on its side in the hoop is as high as it is wide
    sideways = all(item.rotation % 180 == 90 for item in project.items if not item.hidden)
    return width if sideways else height


def _hoop_checks(stitched: Stitched, stats: Stats) -> List[Check]:
    hoop = stitched.project.hoop
    fits = _fits(stats.width, stats.height, hoop)
    if not fits and not must_be_turned(hoop, stats):
        return [_too_large(stitched, stats)]
    checks = []
    if not fits:
        checks.append(Check("turned", "tip", "It fits into the hoop sideways",
                            "The file for the machine will be turned: the top of the design points to the right side of the hoop. "
                            "Hoop your fabric that way.", fix=Fix("Show it turned", _turned(stitched, stats))))
    elif not _is_inside(stats.bounds, hoop):
        return [Check("outside", "error", "Part of the design is outside of the hoop", fix=Fix("Center everything", _centered(stitched, stats)))]
    else:
        checks += _position_checks(stitched, stats)
    height = _height_on_cap(stitched.project, stats.width, stats.height)
    if height > CAP_HEIGHT_MM + SIZE_TOLERANCE_MM:
        checks.append(Check("cap-height", "warning", "Too high for a cap",
                            f"It is {round(height, 1):g} mm high. Above {CAP_HEIGHT_MM:.0f} mm most caps get too round to lie flat.",
                            fix=_scale_fix(stitched, stats, CAP_HEIGHT_MM / height * 0.99, "Make it smaller")))
    return checks


def _too_large(stitched: Stitched, stats: Stats) -> Check:
    hoop, width, height = stitched.project.hoop, stats.width, stats.height
    upright, sideways = min(hoop.width / width, hoop.height / height), min(hoop.width / height, hoop.height / width)
    turn = sideways > WORTH_TURNING * upright
    fix = _scale_fix(stitched, stats, 0.97 * (sideways if turn else upright), "Make it fit", turn)
    return Check("too-large", "error", "Too big for the hoop",
                 f"It is {round(width, 1):g} × {round(height, 1):g} mm, the hoop has {hoop.width:.0f} × {hoop.height:.0f} mm."
                 + ("" if fix else " Make some of it smaller or move it closer together."), fix=fix)


def _is_inside(bounds: Sequence[float], hoop: Hoop) -> bool:
    left, top, right, bottom = bounds
    return max(-left, right) <= hoop.width / 2 + SIZE_TOLERANCE_MM and max(-top, bottom) <= hoop.height / 2 + SIZE_TOLERANCE_MM


def _middle(stats: Stats) -> Tuple[float, float]:
    left, top, right, bottom = stats.bounds
    return (left + right) / 2, (top + bottom) / 2


def _position_checks(stitched: Stitched, stats: Stats) -> List[Check]:
    """The file for the machine has no position."""
    x, y = _middle(stats)
    distance = max(abs(x), abs(y))
    if distance <= (OFF_CENTER_MM if any(item.x or item.y for item in stitched.project.items) else FAR_OFF_CENTER_MM):
        return []
    distances = [f"{whole_mm(value)} mm {directions[value > 0]}"
                 for value, directions in zip(stats.offset or (), (("left of", "right of"), ("above", "below"))) if value]
    level = "warning" if distance > FAR_OFF_CENTER_MM else "tip"
    return [Check("off-center", level, "The machine stitches it in the middle of the hoop",
                  f"Here it is {' and '.join(distances)} the middle, but the machine doesn't know that. Move it there with the arrows on its screen, "
                  "or hoop your fabric so that the middle of the hoop is where the middle of the design should be.",
                  fix=Fix("Center it", _centered(stitched, stats)))]


def whole_mm(value: float) -> int:
    """Without the direction, and rounded like toFixed(0) on the page: 12.5 is 13"""
    return int(abs(value) + 0.5)


def offset_on_machine(hoop: Hoop, stats: Stats) -> Optional[List[float]]:
    """How far the design has to be moved with the arrows of the machine until it is at the place it has here: mm to the right and down.

    None: the machine has no room for that, because the hoop is turned there."""
    x, y = _middle(stats)
    left, top, right, bottom = stats.bounds
    if must_be_turned(hoop, stats):
        # like machine.turned
        x, y = -y, x
        left, top, right, bottom = -bottom, left, -top, right
    if max(abs(x), abs(y)) <= OFF_CENTER_MM:
        return [0.0, 0.0]
    if not _is_inside((left, top, right, bottom), hoop):
        return None
    return [round(value, 1) if abs(value) >= TINY_MOVE_MM else 0.0 for value in (x, y)]


def _centered(stitched: Stitched, stats: Stats) -> List[Dict[str, Any]]:
    x, y = _middle(stats)
    return [change for item in stitched.project.items for change in
            (_change(item, "x", round(item.x - x, 2)), _change(item, "y", round(item.y - y, 2)))]


def _turned(stitched: Stitched, stats: Stats) -> List[Dict[str, Any]]:
    x, y = _middle(stats)
    return [change for item in stitched.project.items for change in
            (_change(item, "rotation", (item.rotation + 90) % 360),
             _change(item, "x", round(y - item.y, 2)), _change(item, "y", round(item.x - x, 2)))]


def _scale_fix(stitched: Stitched, stats: Stats, factor: float, label: str, turn: bool = False) -> Optional[Fix]:
    """Only for a single item: the parts of a bigger design shouldn't change behind the back of the user."""
    items = [item for item in stitched.project.items if not item.hidden]
    if len(items) != 1:
        return None
    item = items[0]
    key, value = ("settings.height", text_settings(item).height) if item.type == "text" else \
        ("width", item.width or stitched.items[item.id].size[0])
    placed = [change for change in (_turned if turn else _centered)(stitched, stats) if change["item"] == item.id]
    for change in placed:
        if change["key"] in ("x", "y"):
            change["value"] = round(change["value"] * factor, 2)
    return Fix(label, [_change(item, key, round(value * factor, 1)), *placed])


def _layers(fabric: Fabric, stitches: int) -> int:
    usual = 2 if fabric.stabilizer.endswith(TWO_LAYERS) else 1
    if stitches <= fabric.many_stitches:
        return usual
    return 3 if usual == 2 or stitches > 2.5 * fabric.many_stitches else 2


def stabilizer(fabric: Fabric, stitches: int = 0) -> str:
    """What has to be below the fabric.  Many stitches need more of it than usual."""
    layers = LAYERS.get(_layers(fabric, stitches))
    kind = fabric.stabilizer.removesuffix(TWO_LAYERS)
    return f"{kind}, {layers}" if layers else kind


def _stabilizer_checks(stats: Stats, fabric: Fabric) -> List[Check]:
    if stats.stitches <= fabric.many_stitches:
        return []
    kind = fabric.stabilizer.split(",")[0].lower()
    more = LAYERS[_layers(fabric, stats.stitches)]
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


def _density_checks(stitched: Stitched, runs: Sequence[np.ndarray]) -> List[Check]:
    density = thread_density(runs)
    # a few dense spots are normal, for example where lines meet
    very_dense, dense = (density > TOO_DENSE_THREAD).sum(), (density > DENSE_THREAD).sum()
    if very_dense >= max(5, 0.02 * len(density)) or dense >= max(8, 0.1 * len(density)) or density.max() > NEST_THREAD:
        only_pictures = all(item.type == "picture" for item in stitched.project.items if not item.hidden)
        return [Check("density", "warning", "Very dense in places",
                      "Many stitches lie on top of each other there. The fabric turns stiff and needles can break. "
                      + ("Less detail, fewer colors or a bigger size help." if only_pictures else "Make the design bigger or use fewer layers."))]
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
    amounts: Dict[str, int] = {}
    names: Dict[str, str] = {}
    for block, thread in zip(blocks, machine.block_threads(blocks)):
        if not block.applique:
            amounts[block.color] = amounts.get(block.color, 0) + block.stitches
            names[block.color] = thread.name
    chosen = {unit.color for unit in stitched.units if unit.chosen}
    pairs: List[Tuple[float, str, str]] = []
    for first, second in combinations(amounts, 2):
        distance = color_distance(machine.rgb(first), machine.rgb(second))
        # a color which somebody has chosen stays
        if distance < CLOSE_COLORS and not {first, second} <= chosen:
            pairs.append((distance, first, second))
    for _distance, first, second in sorted(pairs)[:MAX_TRIED_PAIRS]:
        keep = first if amounts[first] >= amounts[second] else second
        colors = _with_one_thread(stitched, {first, second}, keep)
        saved = count_thread_changes(stitched.units) - _thread_changes_with(stitched, colors)
        if saved > 0:
            name = names[keep].lower()
            less_work = "a thread change" if saved == 1 else f"{saved} thread changes"
            changes = [_change(item, "colors", colors[item.id]) for item in stitched.project.items if item.id in colors]
            return [Check("similar-colors", "tip", "Two threads look almost the same", f"Use one {name} for both and save {less_work}.",
                          fix=Fix("Use one thread", changes))]
    return []


def _name_checks(stitched: Stitched, blocks: Sequence[MachineBlock]) -> List[Check]:
    """Skin can be "Amber Red" for the machine, and nobody should put that on the needle."""
    # who has chosen a thread knows it
    chosen = {unit.color for unit in stitched.units if unit.chosen}
    names = dict.fromkeys(thread.name for block, thread in zip(blocks, machine.block_threads(blocks)) if not block.applique
                          and block.color not in chosen and color_distance(machine.rgb(block.color), machine.rgb(thread.color)) > OTHER_THREAD)
    if not names:
        return []
    quoted = " and ".join(filter(None, (", ".join(f"“{name}”" for name in list(names)[:-1]), f"“{list(names)[-1]}”")))
    return [Check("thread-names", "tip", "Choose the thread by its color, not by its name",
                  f"The machine has no name for every color. What it calls {quoted} should look like the color you see here.")]


def _with_one_thread(stitched: Stitched, both: Set[str], keep: str) -> Dict[str, Dict[str, Optional[str]]]:
    """The new colors of the items in which something changes."""
    result: Dict[str, Dict[str, Optional[str]]] = {}
    for unit in stitched.units:
        # Also what only shares one of these threads: the partners for sharing are chosen anew when something changes.
        if unit.color in both and not unit.applique and not (unit.color == keep and (unit.chosen or unit.source_color == keep)):
            result.setdefault(unit.item.id, dict(unit.item.colors))[unit.source_color] = keep
    return result


def _thread_changes_with(stitched: Stitched, colors: Dict[str, Dict[str, Optional[str]]]) -> int:
    project = replace(stitched.project, items=[replace(item, colors=colors.get(item.id, item.colors)) for item in stitched.project.items])
    return count_thread_changes(arrange(project, stitched.items))


def _change(item: Item, key: str, value: Any) -> Dict[str, Any]:
    return {"item": item.id, "key": key, "value": value}
