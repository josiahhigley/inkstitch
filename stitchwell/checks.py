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

import cv2
import numpy as np
import shapely
from lib.svg import PIXELS_PER_MM
from lib.threads.similar import CLOSE_COLORS, color_distance

from . import machine
from .digitize.color import to_lab
from .digitize.grade import PALE_LINES
from .digitize.words import is_rough
from .engine import Stitched, arrange, count_thread_changes
from .fabrics import FABRICS, FOR_SMALL_LETTERS, Fabric, get_fabric
from .layers import OVERLAP_MM
from .lettering import smallest_height
from .machine import UNITS_PER_MM, MachineBlock
from .model import Hoop, Item, Project, text_settings
from .thread_words import OTHER_THREAD, thread_words
from .units import duration, listed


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
    # what has to be below the fabric, and the film on top of it if this design needs one
    stabilizer: str = ""
    topping: str = ""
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
# Letters which are lower than this sink into soft fabrics without a film (mm)
SMALL_LETTERS_MM = 20.0
# What is less different from the fabric than this can hardly be seen (CIEDE2000), and what is better has this much more or less light (Lab)
HARD_TO_SEE, EASY_TO_SEE = 14.0, 35.0
# White snow on white fabric is fine.  With more than this share of its stitches nobody recognizes the design any more.
HIDDEN_SHARE = 0.6
# Two things are in each other's way if they share this much of the smaller one, unless that is much smaller: it can be meant to be there
COVERED, MUCH_SMALLER = 0.5, 0.25
# The same if the larger one has stitches on less than this share of itself.  In a sketch something small can hide an eye.
ONLY_LINES, LINES_COVERED, MUCH_SMALLER_THAN_LINES = 0.6, 0.3, 0.1
# Nobody sees something any more which is covered so much
BURIED = 0.8
# What is narrower than this disappears between the loops of a towel (mm), unless so much of a design is wider
THIN_MM, WIDE_SHARE = 1.2, 0.3
# Gaps between stitches which are smaller than this belong to a thing (mm)
GAP_MM = 8
# Copies which get larger together still need this gap between them (mm)
COPIES_APART_MM = 2.0
# Two things only cover each other if both have stitches near this share of what they have in common.  A wreath around a picture has not.
TOUCHING = 0.4
# Lace has holes up to this size (mm).  It holds a letter which has this much of itself on the lace.
LACE_GAP_MM, HELD = 4.0, 0.5
# so many pairs of threads which look the same are tried out
MAX_TRIED_PAIRS = 4
# A beginner doesn't expect that a picture needs more than the first one.  The second one is worse than colors which aren't quite right.
LONG_MINUTES, VERY_LONG_MINUTES = 60, 90
# Clip art has about 10 trims, and a filled photo can have more than 100
MANY_TRIMS = 40
# the checks which are about the settings of a picture and not about its place in the hoop, the most important one first
ABOUT_THE_PICTURE = ("too-many-stitches", "too-many-colors", "density", "long-stitches")

NO_COLORS = "This file has no colors, only the places where the thread changes. The colors you see are made up: choose your own."


# whether everything has room in the hoop if this item gets larger by this factor, and its copies as large as it is then
HasRoom = Callable[[Item, float], bool]


def run_checks(stitched: Stitched, stats: Stats, blocks: Sequence[MachineBlock]) -> List[Check]:
    checks: List[Check] = []
    fabric = get_fabric(stitched.project.fabric)
    has_room = partial(_has_room, stitched, _item_bounds(blocks))
    for item in stitched.project.items:
        if item.id in stitched.items:
            checks += _item_checks(stitched, item, fabric, has_room)
    if blocks:
        checks += _hoop_checks(stitched, stats, blocks)
        checks += _covered_checks(stitched, blocks) or _touching_checks(stitched)
        checks += _back_checks(stitched)
        if fabric.id != "film":
            checks += _fabric_color_checks(stitched, blocks)
        checks += _limit_checks(stitched, stats)
        checks += _density_checks(stitched, [run.points / UNITS_PER_MM for block in blocks for run in block.runs])
        checks += _stitch_checks(blocks)
        checks += _thin_line_checks(stitched, blocks, fabric)
        checks += _film_checks(stitched, fabric) or _stabilizer_checks(stats, fabric)
        checks += _color_checks(stitched, blocks)
        checks += _name_checks(stitched, blocks)
    order = {"error": 0, "warning": 1, "tip": 2}
    return sorted(_once(checks), key=lambda check: order[check.level])


def _once(checks: Sequence[Check]) -> List[Check]:
    """What is the same for several copies is only said for the first one, and its button changes all of them."""
    found: Dict[Tuple[str, str, str], Check] = {}
    result = []
    for check in checks:
        first = found.setdefault((check.id, check.title, check.detail), check)
        # the list of what is in the hoop marks each one with an error
        if first is check or check.level == "error":
            result.append(check)
        elif first.fix and check.fix:
            first.fix.changes += check.fix.changes
    return result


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
    if "hard-to-see" in found:
        return Verdict("fair", "Its thread looks nearly like the fabric, so it can hardly be seen. "
                               "You can choose another thread or fabric in the next step.")
    if stats.minutes > (LONG_MINUTES if grade == "good" else VERY_LONG_MINUTES):
        return Verdict("fair", f"About {duration(stats.minutes)} at the machine.", slow=True)
    return Verdict("fair" if trims else grade, " ".join(filter(None, (advice, trims))))


# ------------------------------------------------------------------------------------------------------------ items

def _item_checks(stitched: Stitched, item: Item, fabric: Fabric, has_room: HasRoom) -> List[Check]:
    result = stitched.items[item.id]
    name = name_of(item)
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


def name_of(item: Item) -> str:
    return item.name or text_settings(item).text or {"text": "The text", "design": "The design"}.get(item.type, "The picture")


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

def _limit_checks(stitched: Stitched, stats: Stats) -> List[Check]:
    checks = []
    if stats.stitches > machine.MAX_STITCHES:
        level = "error" if stats.stitches > machine.HARD_MAX_STITCHES else "warning"
        types = {item.type for item in stitched.project.items if not item.hidden}
        # a bought design has as many stitches in every size
        advice = "Use fewer details or make it smaller." if types == {"picture"} else (
            "Look for a smaller version of it, or stitch it in two parts." if len(stitched.items) == 1 else "Stitch it in two parts.")
        checks.append(Check("too-many-stitches", level, f"{stats.stitches:,} stitches are a lot for the machine",
                            f"Brother gives {machine.MAX_STITCHES:,} as the limit for this hoop, and the machine may refuse the file. {advice}"))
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


def _has_room(stitched: Stitched, bounds: Dict[str, np.ndarray], item: Item, factor: float) -> bool:
    if item.id not in bounds:
        return True
    project, size = stitched.project, factor * _size_of(stitched, item)[1]
    about = _about(item, project)
    copies = [other for other in project.items if other.id in bounds and _about(other, project) == about]
    resized = dict(bounds)
    for copy in copies:
        center = np.array([copy.x, copy.y])
        resized[copy.id] = center + (bounds[copy.id] - center) * max(1, size / _size_of(stitched, copy)[1])
    before, after = (_gaps(np.array([boxes[copy.id] for copy in copies])) for boxes in (bounds, resized))
    if np.any((before > 0) & (after < COPIES_APART_MM)):
        return False
    width, height = np.max([box[1] for box in resized.values()], axis=0) - np.min([box[0] for box in resized.values()], axis=0)
    fits = _fits(width, height, project.hoop) or _fits(height, width, project.hoop)
    return fits and _height_on_cap(project, width, height) <= CAP_HEIGHT_MM + SIZE_TOLERANCE_MM


def _about(item: Item, project: Project) -> Tuple[str, str, str, float]:
    """What the check about the size of an item is about.  Copies share one, and its button is for all of them.  The same word in another
    font has its own, unless the same height is easy to read."""
    smallest = smallest_height(text_settings(item), get_fabric(project.fabric)) if item.type == "text" else 0.0
    return item.type, item.file, name_of(item), smallest


def _gaps(boxes: np.ndarray) -> np.ndarray:
    """How far each of them is from each other one.  Less than 0: they overlap, like each one with itself."""
    first, last = boxes[:, 0], boxes[:, 1]
    return np.maximum(first[:, None] - last, first - last[:, None]).max(axis=2)


def _height_on_cap(project: Project, width: float, height: float) -> float:
    """How much of the height of a cap is needed.  0 for other fabrics."""
    if project.fabric != "cap":
        return 0.0
    # what lies on its side in the hoop is as high as it is wide
    sideways = all(item.rotation % 180 == 90 for item in project.items if not item.hidden)
    return width if sideways else height


def _hoop_checks(stitched: Stitched, stats: Stats, blocks: Sequence[MachineBlock]) -> List[Check]:
    hoop = stitched.project.hoop
    fits = _fits(stats.width, stats.height, hoop)
    if not fits and not must_be_turned(hoop, stats):
        return [_too_large(stitched, stats, blocks)]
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


def _too_large(stitched: Stitched, stats: Stats, blocks: Sequence[MachineBlock]) -> Check:
    hoop, width, height = stitched.project.hoop, stats.width, stats.height
    upright, sideways = min(hoop.width / width, hoop.height / height), min(hoop.width / height, hoop.height / width)
    turn = sideways > WORTH_TURNING * upright
    fix = _scale_fix(stitched, stats, 0.97 * (sideways if turn else upright), "Make it fit", turn) or _into_the_hoop(stitched, blocks)
    subject = "It is" if len(stitched.items) == 1 else "Everything together is"
    return Check("too-large", "error", "Too big for the hoop",
                 f"{subject} {round(width, 1):g} × {round(height, 1):g} mm, the hoop has {hoop.width:.0f} × {hoop.height:.0f} mm.", fix=fix)


def _into_the_hoop(stitched: Stitched, blocks: Sequence[MachineBlock]) -> Fix:
    """Only what is too big itself gets smaller, and only what is outside moves."""
    room = np.array([stitched.project.hoop.width, stitched.project.hoop.height])
    changes, too_big = [], []
    bounds = _item_bounds(blocks)
    for item in stitched.project.items:
        if item.id not in bounds:
            continue
        center = np.array([item.x, item.y])
        box = bounds[item.id] - center
        size = box[1] - box[0]
        if (size > room + SIZE_TOLERANCE_MM).any():
            too_big.append(item)
            upright, sideways = (room / size).min(), (room / size[::-1]).min()
            factor = 0.97 * upright
            if sideways > WORTH_TURNING * upright:
                factor = 0.97 * min(sideways, 1.0)
                (left, top), (right, bottom) = box
                box = np.array([(-bottom, left), (-top, right)])
                changes.append(_change(item, "rotation", (item.rotation + 90) % 360))
            key, value = _size_of(stitched, item)
            changes.append(_change(item, key, round(float(value * factor), 1)))
            box = box * factor
        moved = center + np.maximum(-room / 2 - (box[0] + center), 0) - np.maximum(box[1] + center - room / 2, 0)
        changes += [_change(item, key, round(float(new), 2)) for key, old, new in zip("xy", center, moved) if abs(new - old) > SIZE_TOLERANCE_MM]
    label = "Move everything into the hoop" if not too_big else f"Make “{name_of(too_big[0])}” fit" if len(too_big) == 1 else "Make them fit"
    return Fix(label, changes)


def _covered_checks(stitched: Stitched, blocks: Sequence[MachineBlock]) -> List[Check]:
    """Pictures and designs which lie on top of each other, maybe because they were all put into the middle of the hoop."""
    items = [item for item in stitched.project.items if item.id in stitched.items]
    if len(items) < 2:
        return []
    # a piece of fabric is there to be covered
    wanted = {item.id for item in items if not any(unit.applique for unit in stitched.items[item.id].units)}
    drawn = _drawn(blocks, wanted, 1)
    shapes = {owner: _without_holes(cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, _disk(GAP_MM))) for owner, canvas in drawn.items()}
    near = {owner: cv2.dilate(canvas, _disk(GAP_MM)) > 0 for owner, canvas in drawn.items()}
    found = []
    for lower, upper in combinations([item for item in items if item.id in shapes], 2):
        below, above = int(shapes[lower.id].sum()), int(shapes[upper.id].sum())
        common = shapes[lower.id] & shapes[upper.id]
        shared, smaller = int(common.sum()), min(below, above)
        if any((near[item.id] & common).sum() <= TOUCHING * shared for item in (lower, upper)):
            continue
        larger = lower if below >= above else upper
        only_lines = (drawn[larger.id] > 0).sum() < ONLY_LINES * max(below, above)
        covered, much_smaller = (LINES_COVERED, MUCH_SMALLER_THAN_LINES) if only_lines else (COVERED, MUCH_SMALLER)
        in_the_way = "text" not in (lower.type, upper.type) and shared > covered * smaller and smaller > much_smaller * max(below, above)
        if in_the_way or shared > BURIED * below:
            found.append((lower, upper))
    if not found:
        return []
    lower, upper = found[0]
    others = [item for item in items if any(item in pair for pair in found[1:]) and item not in found[0]]
    more = f" The same happens to {listed([f'“{name_of(item)}”' for item in others])}." if others else ""
    return [Check("covered", "warning", f"“{name_of(upper)}” lies on top of “{name_of(lower)}”",
                  "The machine stitches both, one over the other: it gets thick and stiff, and what is below is hidden or hard to recognize. "
                  f"Move one of them, or put it into a project of its own.{more}", upper.id)]


def _drawn(blocks: Sequence[MachineBlock], wanted: Set[str], pixels_per_mm: float) -> Dict[str, np.ndarray]:
    """For each item where it has stitches.  All pictures show the same part of the hoop."""
    runs = [(owner, piece * (pixels_per_mm / UNITS_PER_MM)) for block in blocks for run in block.runs for owner, piece in run.pieces()
            if owner in wanted]
    if not runs:
        return {}
    margin = GAP_MM * pixels_per_mm
    start = np.min([piece.min(axis=0) for _owner, piece in runs], axis=0) - margin
    width, height = (np.max([piece.max(axis=0) for _owner, piece in runs], axis=0) - start + margin).astype(int) + 1
    result: Dict[str, np.ndarray] = {}
    for owner, piece in runs:
        canvas = result.setdefault(owner, np.zeros((height, width), dtype=np.uint8))
        cv2.polylines(canvas, [(piece - start).astype(np.int32)], False, 1)
    return result


def _without_holes(canvas: np.ndarray) -> np.ndarray:
    """The whole face for a sketch which only has its lines"""
    outlines, _tree = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(np.zeros_like(canvas), outlines, -1, 1, cv2.FILLED) > 0


def _disk(size: float) -> np.ndarray:
    return np.asarray(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (round(size),) * 2))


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
    key, value = _size_of(stitched, item)
    placed = [change for change in (_turned if turn else _centered)(stitched, stats) if change["item"] == item.id]
    for change in placed:
        if change["key"] in ("x", "y"):
            change["value"] = round(change["value"] * factor, 2)
    return Fix(label, [_change(item, key, round(value * factor, 1)), *placed])


def _size_of(stitched: Stitched, item: Item) -> Tuple[str, float]:
    """The setting for the size of an item and its value"""
    if item.type == "text":
        return "settings.height", text_settings(item).height
    return "width", item.width or stitched.items[item.id].size[0]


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


def topping(fabric: Fabric, stitched: Stitched) -> str:
    """The film on top of the fabric, if this design needs it."""
    kind = fabric.topping.removesuffix(FOR_SMALL_LETTERS)
    small_letters = any(item.type == "text" and text_settings(item).height < SMALL_LETTERS_MM
                        for item in stitched.project.items if item.id in stitched.items)
    return kind if small_letters or not fabric.topping.endswith(FOR_SMALL_LETTERS) else ""


def _back_checks(stitched: Stitched) -> List[Check]:
    """What is stitched after the back is attached goes through it.  It isn't certain that there is one, so this is only a tip."""
    items = {item.id: item for item in stitched.project.items}
    checks = []
    for item_id, place in stitched.on_applique.items():
        # Somebody can choose to stitch it at the end.  A step before that could have been chosen for another design.
        is_too_late = not place.chosen if place.before_step is None else place.back_step is not None and place.before_step > place.back_step
        if not is_too_late or place.back_step is None and not place.is_unclear:
            continue
        name, below = name_of(items[item_id]), name_of(items[place.applique])
        detail = (f"It is stitched when “{below}” is {'finished' if place.before_step is None else 'nearly finished'}. "
                  "If you tape fabric under the hoop for a back, the stitches show there.")
        fix = None
        if place.is_unclear:
            detail += (f" The instructions of “{below}” say which step holds the back. Select “{name}”, click “Stitched after the design below it” "
                       "and choose this step.")
        else:
            fix = Fix("Stitch it before the back", [_change(items[item_id], "before_step", place.back_step)])
        checks.append(Check("through-back", "tip", f"“{name}” would go through a back", detail, item_id, fix))
    return checks


def _touching_checks(stitched: Stitched) -> List[Check]:
    """Tags need a gap between them, because the fabric of one would be laid over the other one."""
    is_film = stitched.project.fabric == "film"
    tags = [item_id for item_id, result in stitched.items.items()
            # without a step which holds the fabric it is lace
            if result.units and any(piece.finish_before is not None or is_film and len(piece.steps) > 2 for piece in result.pieces)]
    shapes = {item_id: shapely.union_all([unit.geometry for unit in stitched.units if unit.item.id == item_id]) for item_id in tags}
    items = {item.id: item for item in stitched.project.items}
    for lower, upper in combinations(shapes, 2):
        # a small applique can lie on a large one
        is_on_it = any(place.applique == other for item_id, other in ((lower, upper), (upper, lower)) if (place := stitched.on_applique.get(item_id)))
        is_on_it = is_on_it or any(shapes[one].convex_hull.contains(shapes[other]) for one, other in ((lower, upper), (upper, lower)))
        if is_on_it or not shapely.dwithin(shapes[lower], shapes[upper], OVERLAP_MM * PIXELS_PER_MM):
            continue
        name, other = name_of(items[lower]), name_of(items[upper])
        steps = [unit.step for unit in stitched.units if unit.item.id in (lower, upper)]
        one_by_one = items[lower].file == items[upper].file and steps != sorted(steps)
        return [Check("touching", "warning", f"Two “{name}” touch each other" if name == other else f"“{name}” and “{other}” touch each other",
                      "The fabric of one would lie on the edge of the other. Leave a gap between them."
                      + (" Then the machine also makes both at the same time, with fewer stops." if one_by_one else ""),
                      upper)]
    return []


def _film_checks(stitched: Stitched, fabric: Fabric) -> List[Check]:
    """Tags and other things which are made in the hoop: there is only film in it, and the fabric is laid on top.  Their edge is stitched
    again after the decoration, an applique on a shirt doesn't do this."""
    film = get_fabric("film")
    if fabric is film:
        return _loose_letter_checks(stitched)
    if not _made_in_the_hoop(stitched):
        return []
    changes = {"fabric": film.id}
    if stitched.project.fabric_color in [fabric.color for fabric in FABRICS]:
        changes["fabric_color"] = film.color
    return [Check("film", "tip", "Is there only film in the hoop?",
                  "This looks like a tag or something else which is made in the hoop. Then you hoop only the film and lay the fabric on top of it.",
                  fix=Fix("Yes, film only", [{"item": None, "key": key, "value": value} for key, value in changes.items()]))]


def _made_in_the_hoop(stitched: Stitched) -> Set[str]:
    # somebody who stitches something before the back wants to have one
    with_back = {place.applique for place in stitched.on_applique.values() if place.chosen and place.before_step is not None
                 and place.back_step is not None and place.before_step <= place.back_step}
    return with_back | {item_id for item_id, item in stitched.items.items() if any(piece.finish_before is not None for piece in item.pieces)}


def _loose_letter_checks(stitched: Stitched) -> List[Check]:
    """Lace is made for film.  Letters need something which holds them."""
    loose = [item for item in stitched.project.items if item.type == "text" and stitched.items.get(item.id) and stitched.items[item.id].units
             and item.id not in stitched.on_applique and not _is_held(stitched, item)]
    return [Check("loose-letters", "warning", f"“{name_of(item)}” falls apart without fabric",
                  "The film is washed out, and then nothing holds the letters. Put them on a tag, or choose the fabric you stitch on.", item.id)
            for item in loose[:1]]


def _is_held(stitched: Stitched, text: Item) -> bool:
    """Whether each letter lies on the stitches of something else, for example on lace"""
    gap = LACE_GAP_MM / 2 * PIXELS_PER_MM
    others = shapely.union_all([unit.geometry for unit in stitched.units if unit.item.type != "text"]).buffer(gap).buffer(-gap)
    letters = shapely.get_parts(shapely.union_all([unit.geometry for unit in stitched.units if unit.item.id == text.id]))
    return bool((shapely.area(shapely.intersection(letters, others)) >= HELD * shapely.area(letters)).all())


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


def _thin_line_checks(stitched: Stitched, blocks: Sequence[MachineBlock], fabric: Fabric) -> List[Check]:
    if not is_rough(fabric):
        return []
    items = {item.id: item for item in stitched.project.items if item.type != "text"}
    pixels_per_mm = 4.0
    checks = []
    for owner, canvas in _drawn(blocks, set(items), pixels_per_mm).items():
        # the rows of an area are closer than this
        solid = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, _disk(0.7 * pixels_per_mm))
        wide = cv2.morphologyEx(solid, cv2.MORPH_OPEN, _disk(THIN_MM * pixels_per_mm))
        if wide.sum() < WIDE_SHARE * solid.sum():
            better = "Use the style “Filled”" if items[owner].type == "picture" else "Use a design with areas instead of lines"
            checks.append(Check("thin-lines", "warning", "Thin lines sink into this fabric",
                                f"Most of “{name_of(items[owner])}” is thin lines. The loops or the pile of this fabric ({fabric.name}) hide them, "
                                f"at the latest after washing. {better}, or a smoother fabric.", owner))
    return checks


# ------------------------------------------------------------------------------------------------------------ colors

def _color_checks(stitched: Stitched, blocks: Sequence[MachineBlock]) -> List[Check]:
    """Two threads which look the same, or have the same name on the machine, are one thread change too many."""
    amounts: Dict[str, int] = {}
    names: Dict[str, str] = {}
    words = {}
    for block, thread, about in zip(blocks, machine.block_threads(blocks), thread_words(blocks)):
        if not block.applique:
            amounts[block.color] = amounts.get(block.color, 0) + block.stitches
            names[block.color] = thread.name
            words[block.color] = about.looks or thread.name.lower()
    chosen = {unit.color for unit in stitched.units if unit.chosen}
    pairs: List[Tuple[float, str, str]] = []
    for first, second in combinations(amounts, 2):
        distance = color_distance(machine.rgb(first), machine.rgb(second))
        # a color which somebody has chosen stays
        same = distance < CLOSE_COLORS or names[first] == names[second] and distance < OTHER_THREAD
        if same and not {first, second} <= chosen:
            pairs.append((distance, first, second))
    for distance, first, second in sorted(pairs)[:MAX_TRIED_PAIRS]:
        keep = first if amounts[first] >= amounts[second] else second
        colors = _with_one_thread(stitched, {first, second}, keep)
        saved = count_thread_changes(stitched.units) - _thread_changes_with(stitched, colors)
        if saved > 0:
            less_work = "a thread change" if saved == 1 else f"{saved} thread changes"
            changes = [_change(item, "colors", colors[item.id]) for item in stitched.project.items if item.id in colors]
            title = "Two threads look almost the same" if distance < CLOSE_COLORS else f"The machine calls two threads “{names[keep]}”"
            return [Check("similar-colors", "tip", title, f"Use one {words[keep]} for both and save {less_work}.",
                          fix=Fix("Use one thread", changes))]
    return []


def _name_checks(stitched: Stitched, blocks: Sequence[MachineBlock]) -> List[Check]:
    """Skin can be "Amber Red" for the machine, and nobody should put that on the needle."""
    # who has chosen a thread knows it
    chosen = {unit.color for unit in stitched.units if unit.chosen}
    # the list of the threads has the others, too
    misleading = dict.fromkeys((words.looks, thread.name) for block, thread, words in zip(blocks, machine.block_threads(blocks), thread_words(blocks))
                               if words.looks and block.color not in chosen
                               and color_distance(machine.rgb(block.color), thread.rgb) > OTHER_THREAD)
    if not misleading:
        return []
    texts = [f"The {looks} thread is “{name}” there." for looks, name in misleading]
    return [Check("thread-names", "tip", "Choose the thread by its color, not by its name",
                  f"The machine has no name for every color. {' '.join(texts)}")]


def _fabric_color_checks(stitched: Stitched, blocks: Sequence[MachineBlock]) -> List[Check]:
    """Black thread on a black shirt"""
    fabric = machine.rgb(stitched.project.fabric_color)
    names = {block.color: words.looks or thread.name.lower()
             for block, thread, words in zip(blocks, machine.block_threads(blocks), thread_words(blocks))}
    # the stitches of each item with each thread
    found: Dict[str, Dict[str, int]] = {}
    for block in blocks:
        for owner, points in (piece for run in block.runs if not block.applique for piece in run.pieces()):
            amounts = found.setdefault(owner, {})
            amounts[block.color] = amounts.get(block.color, 0) + len(points)
    # a tag lies on film, and what is on it has a fabric of its own
    tags = _made_in_the_hoop(stitched)
    tags |= {item_id for item_id, place in stitched.on_applique.items() if place.applique in tags}
    checks = []
    for item in stitched.project.items:
        if item.id in tags:
            continue
        amounts = found.get(item.id, {})
        hidden = [color for color in amounts if color_distance(machine.rgb(color), fabric) < HARD_TO_SEE]
        if not hidden or sum(amounts[color] for color in hidden) < HIDDEN_SHARE * sum(amounts.values()):
            continue
        main = max(hidden, key=lambda color: amounts[color])
        thread = _easy_to_see(main, fabric)
        colors = dict(item.colors)
        colors.update({unit.source_color: thread.color for unit in stitched.units if unit.item.id == item.id and unit.color in hidden})
        checks.append(Check("hard-to-see", "warning", f"“{name_of(item)}” can hardly be seen on this fabric",
                            f"The {names[main]} thread looks nearly like the fabric. "
                            f"Choose a thread which is much {_lighter_or_darker(thread, fabric)}. If your fabric has another color, choose that.",
                            item.id, Fix(f"Use {thread.name}", [_change(item, "colors", colors)])))
    return checks


def _easy_to_see(color: str, fabric: machine.RGB) -> machine.MachineThread:
    """The thread which has the same kind of color, but much more or less light than the fabric."""
    ground = _lab(fabric)[0]
    clear = [thread for thread in machine.machine_threads() if abs(_lab(thread.rgb)[0] - ground) > EASY_TO_SEE]
    kind = _lab(machine.rgb(color))[1:]
    return min(clear, key=lambda thread: float(np.hypot(*(_lab(thread.rgb)[1:] - kind)) - 0.5 * abs(_lab(thread.rgb)[0] - ground)))


def _lighter_or_darker(thread: machine.MachineThread, fabric: machine.RGB) -> str:
    return "lighter" if _lab(thread.rgb)[0] > _lab(fabric)[0] else "darker"


def _lab(color: machine.RGB) -> np.ndarray:
    return to_lab(np.array([color]))[0]


def _with_one_thread(stitched: Stitched, both: Set[str], keep: str) -> Dict[str, Dict[str, Optional[str]]]:
    """The new colors of the items in which something changes."""
    result: Dict[str, Dict[str, Optional[str]]] = {}
    for unit in stitched.units:
        # Also what only shares one of these threads: the partners for sharing are chosen anew when something changes.
        if unit.color in both and not unit.applique and not (unit.color == keep and (unit.chosen or unit.source_color.startswith(keep))):
            result.setdefault(unit.item.id, dict(unit.item.colors))[unit.source_color] = keep
    return result


def _thread_changes_with(stitched: Stitched, colors: Dict[str, Dict[str, Optional[str]]]) -> int:
    project = replace(stitched.project, items=[replace(item, colors=colors.get(item.id, item.colors)) for item in stitched.project.items])
    return count_thread_changes(arrange(project, stitched.items))


def _change(item: Item, key: str, value: Any) -> Dict[str, Any]:
    return {"item": item.id, "key": key, "value": value}
