# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""What has to be done when the machine stops for an applique.

The steps of an applique follow the same line: the first one shows where the piece of fabric goes, the next one holds it, and in the end
satin covers its edge.  Nothing in the file says which step is which, except in files of Brother's own software.  A wrong hint could ruin
the shirt, so there is only a hint if there can't be another reason for these stitches.
"""

from dataclasses import dataclass
from itertools import takewhile
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry

from .designs import (ALONG_LINE_MM, COARSE_PIXEL_MM, FOLLOWED, MAX_PLACEMENT_LINES, SAME_LINE_MM, DesignBlock, StitchMap, _can_be_thin,
                      _is_thin)
from .machine import APPLIQUE_ENTRIES, UNITS_PER_MM, MachineBlock

PLACE = "Lay the fabric over this line"
TRIM = "Trim the fabric close to the stitches"
CUT_OUT = "Stitch this on the fabric for the applique, then cut it out along the line"
# for designs which are made in the hoop, like tags: they have a front, often a back, and their edge is stitched at the end
TRIM_IF_TOLD = "Trim the fabric now if the instructions say so"
BACK = "If it gets a back, tape that fabric under the hoop now"
UNKNOWN = "The machine stops here"
# several of them are told in this order
HINTS = (CUT_OUT, TRIM, TRIM_IF_TOLD, PLACE, BACK)

MATERIAL, POSITION = (next(entry for entry, name in APPLIQUE_ENTRIES.items() if name == f"Applique {word}") for word in ("material", "position"))

# Millimeters of thread for each millimeter of the line.  Satin of 2 mm has about 10, lines and an open zigzag have 1 to 5.
COVERING_THREAD = 7.0
# So much inside of the line is decoration (mm)
DECORATION_MM = 10.0
# A line which holds a back repeats an earlier one.  The lines of a frame are farther apart (mm)
REPEATED_MM = 0.5
# longer names are cut off in hints
NAME_LENGTH = 24


@dataclass
class Piece:
    """A piece of fabric which is laid down while the machine waits."""
    # what is inside of the line which shows its place, in the units of the stitches
    area: BaseGeometry
    # the steps which follow the line: the first one shows its place, the next one holds the fabric
    steps: List[int]
    # Everything on the fabric has to be finished before this step: it follows the line again after the design has decorated the piece.
    # A back is attached like that, and whatever comes later is stitched through it.
    finish_before: Optional[int] = None
    # Nothing tells whether there is a back, but then it is attached by this step
    maybe_before: Optional[int] = None
    # Several steps could hold a back, or one of them holds the fabric on top of a batting
    is_unclear: bool = False
    # like an applique on a shirt, which never gets a back
    has_satin_edge: bool = False

    @property
    def step(self) -> int:
        return self.steps[0]


def is_tag(pieces: Sequence[Piece], is_film: bool) -> bool:
    """Whether a design is made in the hoop.  With only film in it (is_film) that is everything with a step which holds the fabric, without one
    it is lace."""
    return any(piece.finish_before is not None or is_film and len(piece.steps) > 2 for piece in pieces)


def pieces_of(blocks: Sequence[DesignBlock]) -> List[Piece]:
    """The pieces of fabric of a design which is made in steps"""
    steps = [[run.points for run in block.runs if len(run.points) > 1] for block in blocks]
    pieces = []
    done: List[np.ndarray] = []
    for number, step in enumerate(steps[:-1]):
        lines = _new_lines(step, done)
        if lines is None:
            break
        for line in lines:
            following = [number + 1 + index for index, runs in enumerate(steps[number + 1:]) if _is_followed(line, _runs_along([line], runs))]
            if following and _is_closed(line):
                done.append(line)
                pieces.append(_new_piece(line, steps, [number, *following]))
    return pieces


def _new_piece(line: np.ndarray, steps: Sequence[Sequence[np.ndarray]], following: List[int]) -> Piece:
    area = _inside(line)
    thin = list(takewhile(lambda step: _thread_along(line, _runs_along([line], steps[step])) < COVERING_THREAD, following))
    again = _again_after_decoration(line, area, steps, thin)
    if again is not None and _repeats(line, steps, thin, again):
        return Piece(area, following, again, is_unclear=_can_be_earlier(line, steps, thin, again))
    repeats = [step for step in thin[2:] if _repeats(line, steps, thin, step)] if again is None else [again]
    return Piece(area, following, None, repeats[0] if len(repeats) == 1 else None, len(repeats) > 1, len(thin) < len(following))


def _again_after_decoration(line: np.ndarray, area: BaseGeometry, steps: Sequence[Sequence[np.ndarray]], following: Sequence[int],
                            between: Sequence[Sequence[np.ndarray]] = ()) -> Optional[int]:
    """The first step which follows the line again after something else has been stitched on the fabric.

    following: the steps which follow the line, the first one shows the place of the fabric and the second one holds it
    between: what else is stitched on the fabric before each step
    """
    for held, again in zip(following[1:], following[2:]):
        if any(_decorates(line, area, step) for step in [*steps[held + 1:again], *between[held + 1:again + 1]]):
            return again
    return None


def _can_be_earlier(line: np.ndarray, steps: Sequence[Sequence[np.ndarray]], following: Sequence[int], again: int) -> bool:
    """Whether a step before this one could hold a back as well: it repeats the line, and only lines around the edge follow, like the ones which
    are stitched through everything at the end"""
    before = [step for step in following[2:] if step < again and _repeats(line, steps, following, step)]
    return bool(before) and all(_is_thin(LineString(run)) and _is_closed(run) for step in steps[before[-1] + 1:again] for run in step)


def _repeats(line: np.ndarray, steps: Sequence[Sequence[np.ndarray]], following: Sequence[int], again: int) -> bool:
    """Whether a step follows the same line as one of those before.  A zigzag crosses this line, another line of a frame is beside it."""
    new = _runs_along([line], steps[again])
    before = [_runs_along([line], steps[step]) for step in following if step < again]
    return any(min(_mean_distance(new, old), _mean_distance(old, new)) <= REPEATED_MM for old in before)


def _mean_distance(runs: Sequence[np.ndarray], others: Sequence[np.ndarray]) -> float:
    return float(np.mean(StitchMap(others, SAME_LINE_MM, 0.1).distances(np.concatenate(runs))))


def _decorates(line: np.ndarray, area: BaseGeometry, runs: Sequence[np.ndarray]) -> bool:
    along = {id(run) for run in _runs_along([line], runs)}
    length = 0.0
    for run in runs:
        if id(run) not in along:
            middles = _middles(run)
            length += float(np.hypot(*np.diff(run, axis=0).T)[shapely.contains_xy(area, middles[:, 0], middles[:, 1])].sum())
    return length > DECORATION_MM


def _inside(line: np.ndarray) -> BaseGeometry:
    """What is inside of a closed line and doesn't touch it"""
    around = StitchMap([line], SAME_LINE_MM, COARSE_PIXEL_MM).area(SAME_LINE_MM)
    return shapely.union_all([Polygon(ring) for part in shapely.get_parts(around) for ring in part.interiors])


def _new_lines(step: Sequence[np.ndarray], done: Sequence[np.ndarray]) -> Optional[List[np.ndarray]]:
    """The thin lines of a step which don't follow another one.  None: there are so many that this is no applique, or nobody knows any more
    which of the later lines belong to these."""
    lines = [points for points in step if _can_be_thin(LineString(points))]
    if len(lines) > MAX_PLACEMENT_LINES:
        return None
    return [line for line in lines if not (done and _all_close(done, line, ALONG_LINE_MM)) and _is_thin(LineString(line))]


def _is_followed(line: np.ndarray, runs: Sequence[np.ndarray]) -> bool:
    """runs: those along the line"""
    return bool(runs) and bool(np.mean(StitchMap(runs, SAME_LINE_MM, COARSE_PIXEL_MM).distances(line) <= SAME_LINE_MM) > FOLLOWED)


def stop_hints(blocks: Sequence[MachineBlock], appliques: Mapping[str, Sequence[int]], decorations: Mapping[str, Sequence[str]] = {},
               names: Mapping[str, str] = {}, scales: Mapping[str, float] = {}, is_turned: bool = False) -> List[str]:
    """For each block what has to be done after it, or "".

    appliques: for each item which is one the entries of its steps, see APPLIQUE_ENTRIES.  The blocks don't know them any more when
    somebody has chosen a thread for a step.
    decorations: the other items which are stitched on their fabric before they are finished
    names: of the appliques, if there are several of them
    scales: how much larger than in its file an applique is.  The hints have to be about the same steps as pieces_of, which only knows the file.
    """
    found: List[Dict[str, Set[str]]] = [{} for _block in blocks]
    places: Dict[str, np.ndarray] = {}
    for item_id, entries in appliques.items():
        scale = scales.get(item_id, 1.0)
        steps = _steps(blocks, item_id, scale)
        if steps:
            points = np.concatenate([run for runs in steps.values() for run in runs])
            places[item_id] = (points.min(axis=0) + points.max(axis=0)) / 2 * scale
        numbers = list(steps)
        if not any(entries):
            others = [other for decoration in decorations.get(item_id, ()) for other in _steps(blocks, decoration, scale).items()]
            between = [[run for number, runs in others if before <= number < after for run in runs] for before, after in zip([0, *numbers], numbers)]
            hints, backs = _hints_from_lines(list(steps.values()), between)
            for step in backs:
                # something else can be stitched on the front between the steps of the applique
                found[numbers[step] - 1].setdefault(item_id, set()).add(BACK)
        elif len(entries) == len(steps):
            hints = _hints_from_entries(entries)
        else:
            hints = [{UNKNOWN} for _step in steps]
        for number, hints_of_step in zip(numbers, hints):
            if hints_of_step:
                found[number].setdefault(item_id, set()).update(hints_of_step)
    several_backs = sum(any(BACK in hints for hints in items.values()) for items in found) > 1
    called = _told_apart(names, places, is_turned)
    # after the last block the machine is finished
    return [_one_hint(items, block.stop, called, several_backs) if number < len(blocks) else ""
            for number, (block, items) in enumerate(zip(blocks, found), 1)]


def _one_hint(found: Mapping[str, Set[str]], stop: bool, names: Mapping[str, str], several_backs: bool) -> str:
    """found: the hints for each applique
    names: what the appliques are called, "" if nothing tells them apart"""
    owners: Dict[str, List[str]] = {}
    for item_id, hints in found.items():
        # the one for the back must not get lost
        if BACK in hints or len(hints) == 1 and UNKNOWN not in hints:
            owners.setdefault(". ".join(hint for hint in HINTS if hint in hints), []).append(names.get(item_id, ""))
    if not owners:
        return UNKNOWN if found or stop else ""
    [(text, text_names), *others] = owners.items()
    if not others and len(text_names) == len(found) and not (several_backs and BACK in text):
        return text
    known = [name for of_hint in owners.values() for name in dict.fromkeys(of_hint)]
    if "" in known or len(set(known)) < len(known):
        # copies have the same name, so it doesn't tell which one is meant
        return ". ".join(owners) if any(BACK in text for text in owners) else UNKNOWN
    texts = [f"{' and '.join(dict.fromkeys(of_hint))}: {text}" for text, of_hint in owners.items()]
    return ". ".join(text[0].upper() + text[1:] for text in texts)


def called_in_notes(names: Mapping[str, str], centers: Mapping[str, Tuple[float, float]], is_turned: bool) -> Dict[str, str]:
    """What things in the hoop are called if a note isn't about all of them: “Tag”, or the upper “Tag” if there are two of them"""
    told_apart = _told_apart(names, {item_id: np.array(center) for item_id, center in centers.items()}, is_turned)
    return {item_id: name or f"one “{_short(names[item_id])}”" for item_id, name in told_apart.items()}


def called_together(names: Mapping[str, str]) -> Dict[str, str]:
    """What things in the hoop are called if a note is about all of them which have this name: “Scissors”"""
    return {item_id: f"“{name}”" for item_id, name in _short_names(names).items()}


def _told_apart(names: Mapping[str, str], places: Mapping[str, np.ndarray], is_turned: bool) -> Dict[str, str]:
    """What the appliques are called in hints.  Each needs a name of its own, because a back under the wrong one ruins it."""
    if is_turned:
        # like machine.turned: somebody looks at the hoop, not at the screen
        places = {item_id: np.array([-y, x]) for item_id, (x, y) in places.items()}
    called = _short_names({item_id: names[item_id] for item_id in places if names.get(item_id)})
    result = {item_id: f"“{name}”" for item_id, name in called.items()}
    for same in _same_names(called):
        where = _where([places[item_id] for item_id in same])
        result.update({item_id: f"the {word} “{called[item_id]}”{' in the hoop' if is_turned else ''}" if len(set(where)) == len(same) else ""
                       for item_id, word in zip(same, where)})
    return result


def _short_names(names: Mapping[str, str]) -> Dict[str, str]:
    called = {item_id: _short(name) for item_id, name in names.items()}
    for same in _same_names(called):
        # the files of a set are often different only at the end
        called.update({item_id: _short(names[item_id], NAME_LENGTH // 2) for item_id in same if len({names[other] for other in same}) > 1})
    return called


def _same_names(called: Mapping[str, str]) -> List[List[str]]:
    groups: Dict[str, List[str]] = {}
    for item_id, name in called.items():
        groups.setdefault(name, []).append(item_id)
    return [group for group in groups.values() if len(group) > 1]


def _where(places: Sequence[np.ndarray]) -> List[str]:
    """Words for the places of things in the hoop"""
    low, high = np.min(places, axis=0), np.max(places, axis=0)
    width, height = high - low
    middle = (low + high) / 2
    result = []
    for x, y in places:
        words = ["lower" if y > middle[1] else "upper"] if height > width / 2 else []
        words += ["right" if x > middle[0] else "left"] if width > height / 2 else []
        result.append(" ".join(words))
    return result


def _short(name: str, end: int = 0) -> str:
    """end: so many of the last characters are kept"""
    return name[:NAME_LENGTH - end].rstrip() + "…" + name[len(name) - end:].lstrip() if len(name) > NAME_LENGTH else name


def _steps(blocks: Sequence[MachineBlock], item_id: str, scale: float) -> Dict[int, List[np.ndarray]]:
    """The stitches of an item (mm) in each block it is in, as if it was not enlarged by this factor."""
    steps: Dict[int, List[np.ndarray]] = {}
    for number, block in enumerate(blocks):
        for run in block.runs:
            for owner, points in run.pieces():
                if owner == item_id and len(points) > 1:
                    steps.setdefault(number, []).append(points / (UNITS_PER_MM * scale))
    return steps


def _hints_from_entries(entries: Sequence[int]) -> List[Set[str]]:
    # Without a step for the position nobody knows whether the first line is meant for the piece or for the place where it goes
    hints = {MATERIAL: {CUT_OUT if POSITION in entries else UNKNOWN}, POSITION: {PLACE}}
    return [hints.get(entry, set()) for entry in entries]


def _hints_from_lines(steps: Sequence[List[np.ndarray]], between: Sequence[List[np.ndarray]]) -> Tuple[List[Set[str]], Set[int]]:
    """What has to be done after each step, and the steps before which a back is attached

    between: what else is stitched on the fabric before each step"""
    hints: List[Set[str]] = [set() for _step in steps]
    backs: Set[int] = set()
    done: List[np.ndarray] = []
    # nothing follows the lines of the last step
    for number, step in enumerate(steps[:-1]):
        lines = _new_lines(step, done)
        if lines is None:
            break
        if not lines:
            continue
        along = [_runs_along(lines, other) for other in steps[number:]]
        close = [StitchMap(runs, SAME_LINE_MM, COARSE_PIXEL_MM) if runs else None for runs in along]
        for line in lines:
            follows = [stitches is not None and np.mean(stitches.distances(line) <= SAME_LINE_MM) > FOLLOWED for stitches in close]
            thread = [_thread_along(line, runs) if follow else 0.0 for runs, follow in zip(along, follows)]
            # this step is only a line, and the next one follows it
            if thread[0] < COVERING_THREAD and thread[1]:
                done.append(line)
                hints_for_line, back = _hints_for_line(line, thread, steps[number:], between[number:])
                if any(_is_followed(line, _runs_along([line], other)) for other in steps[:number]):
                    # the fabric is there already, its line was a zigzag or has gaps
                    hints_for_line, back = dict.fromkeys(hints_for_line, UNKNOWN), None
                for other, hint in hints_for_line.items():
                    hints[number + other].add(hint)
                if back is not None:
                    backs.add(number + back)
    return hints, backs


def _hints_for_line(line: np.ndarray, thread: Sequence[float], steps: Sequence[Sequence[np.ndarray]],
                    between: Sequence[Sequence[np.ndarray]]) -> Tuple[Dict[int, str], Optional[int]]:
    """thread: how much of it follows the line in the step with the line and in all later ones

    Returns what has to be done after these steps, and the step before which a back is attached."""
    following = [step for step, amount in enumerate(thread) if amount]
    cover = next((step for step in following if thread[step] >= COVERING_THREAD), None)
    # the last step needs nothing after it
    before = following[1:-1] if cover is None else following[1:following.index(cover)]
    if not _is_closed(line):
        return {step: UNKNOWN for step in [0] + before}, None
    thin = following if cover is None else following[:following.index(cover)]
    inside = _inside(line)
    again = _again_after_decoration(line, inside, steps, thin)
    # somebody could have chosen a step for what is stitched on it
    chosen = _again_after_decoration(line, inside, steps, thin, between)
    if chosen is not None and _repeats(line, steps, thin, chosen) and (
            any(step > chosen and _repeats(line, steps, thin, step) for step in thin) if again is None else
            chosen < again and _can_be_earlier(line, steps, thin, again)):
        # this step holds the back, or the fabric on top of a batting
        return {step: UNKNOWN for step in [0] + before}, chosen
    again = chosen if again is None else again
    if again is not None and _repeats(line, steps, thin, again):
        # Between the line and the decoration there is only the step which holds the fabric, so the line shows its place
        is_held_once = len([step for step in before if step < again]) == 1
        hints = {step: TRIM_IF_TOLD if is_held_once or step >= again else UNKNOWN for step in before + [again] if step < len(steps) - 1}
        return {**hints, 0: PLACE if is_held_once else UNKNOWN}, again
    if cover is None:
        return {step: UNKNOWN for step in [0] + before}, None
    return {0: PLACE, **{step: TRIM if len(before) == 1 else UNKNOWN for step in before}}, None


def _all_close(runs: Sequence[np.ndarray], points: np.ndarray, distance: float) -> bool:
    return bool((StitchMap(runs, distance, COARSE_PIXEL_MM).distances(points) <= distance).all())


def _runs_along(lines: Sequence[np.ndarray], runs: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Those which never leave the lines.  An area which covers a line doesn't follow it."""
    around = StitchMap(lines, ALONG_LINE_MM, COARSE_PIXEL_MM)
    return [run for run in runs if (around.distances(np.concatenate([run, _middles(run)])) <= ALONG_LINE_MM).all()]


def _thread_along(line: np.ndarray, runs: Sequence[np.ndarray]) -> float:
    """Millimeters of thread for each millimeter of the line"""
    around = StitchMap([line], ALONG_LINE_MM, COARSE_PIXEL_MM)
    length = sum(float(np.hypot(*np.diff(run, axis=0).T)[around.distances(_middles(run)) <= ALONG_LINE_MM].sum()) for run in runs)
    # Some lines are stitched twice, so their length is measured by what they cover: a band which is 1 mm wide, up to the middle of its last pixels
    once = StitchMap([line], 0.5)
    return length / (float(np.count_nonzero(once.covered(0.5 - once.pixel / 2))) * once.pixel ** 2)


def _middles(points: np.ndarray) -> np.ndarray:
    return (points[1:] + points[:-1]) / 2


def _is_closed(line: np.ndarray) -> bool:
    """A piece of fabric has a line all around it."""
    around = StitchMap([line], SAME_LINE_MM, COARSE_PIXEL_MM).area(SAME_LINE_MM)
    return bool(shapely.get_num_interior_rings(shapely.get_parts(around)).any())
