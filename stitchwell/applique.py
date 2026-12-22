# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""What has to be done when the machine stops for an applique.

The steps of an applique follow the same line: the first one shows where the piece of fabric goes, the next one holds it, and in the end
satin covers its edge.  Nothing in the file says which step is which, except in files of Brother's own software.  A wrong hint could ruin
the shirt, so there is only a hint if there can't be another reason for these stitches.
"""

from typing import Dict, List, Mapping, Sequence, Set

import numpy as np
import shapely
from shapely.geometry import LineString

from .designs import ALONG_LINE_MM, COARSE_PIXEL_MM, FOLLOWED, MAX_PLACEMENT_LINES, SAME_LINE_MM, StitchMap, _can_be_thin, _is_thin
from .machine import APPLIQUE_ENTRIES, UNITS_PER_MM, MachineBlock

PLACE = "Lay the fabric over this line"
TRIM = "Trim the fabric close to the stitches"
CUT_OUT = "Stitch this on the fabric for the applique, then cut it out along the line"
UNKNOWN = "The machine stops here"

MATERIAL, POSITION = (next(entry for entry, name in APPLIQUE_ENTRIES.items() if name == f"Applique {word}") for word in ("material", "position"))

# Millimeters of thread for each millimeter of the line.  Satin of 2 mm has about 10, lines and an open zigzag have 1 to 5.
COVERING_THREAD = 7.0


def stop_hints(blocks: Sequence[MachineBlock], appliques: Mapping[str, Sequence[int]]) -> List[str]:
    """For each block what has to be done after it, or "".

    appliques: for each item which is one the entries of its steps, see APPLIQUE_ENTRIES.  The blocks don't know them any more when
    somebody has chosen a thread for a step.
    """
    found: List[Set[str]] = [set() for _block in blocks]
    for item_id, entries in appliques.items():
        steps = _steps(blocks, item_id)
        if not any(entries):
            hints = _hints_from_lines(list(steps.values()))
        elif len(entries) == len(steps):
            hints = _hints_from_entries(entries)
        else:
            hints = [{UNKNOWN} for _step in steps]
        for number, hints_of_step in zip(steps, hints):
            found[number] |= hints_of_step
    # after the last block the machine is finished
    return [_one_hint(hints, block.stop) if number < len(blocks) else "" for number, (block, hints) in enumerate(zip(blocks, found), 1)]


def _one_hint(hints: Set[str], stop: bool) -> str:
    if len(hints) == 1:
        return next(iter(hints))
    return UNKNOWN if hints or stop else ""


def _steps(blocks: Sequence[MachineBlock], item_id: str) -> Dict[int, List[np.ndarray]]:
    """The stitches of an item (mm) in each block it is in."""
    steps: Dict[int, List[np.ndarray]] = {}
    for number, block in enumerate(blocks):
        for run in block.runs:
            for owner, points in run.pieces():
                if owner == item_id and len(points) > 1:
                    steps.setdefault(number, []).append(points / UNITS_PER_MM)
    return steps


def _hints_from_entries(entries: Sequence[int]) -> List[Set[str]]:
    # Without a step for the position nobody knows whether the first line is meant for the piece or for the place where it goes
    hints = {MATERIAL: {CUT_OUT if POSITION in entries else UNKNOWN}, POSITION: {PLACE}}
    return [hints.get(entry, set()) for entry in entries]


def _hints_from_lines(steps: Sequence[List[np.ndarray]]) -> List[Set[str]]:
    hints: List[Set[str]] = [set() for _step in steps]
    done: List[np.ndarray] = []
    # nothing follows the lines of the last step
    for number, step in enumerate(steps[:-1]):
        lines = [points for points in step if _can_be_thin(LineString(points))]
        if len(lines) > MAX_PLACEMENT_LINES:
            # not an applique, or nobody knows any more which of the later lines belong to these
            break
        lines = [line for line in lines if not (done and _all_close(done, line, ALONG_LINE_MM)) and _is_thin(LineString(line))]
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
                for other, hint in _hints_for_line(line, thread).items():
                    hints[number + other].add(hint)
    return hints


def _hints_for_line(line: np.ndarray, thread: Sequence[float]) -> Dict[int, str]:
    """thread: how much of it follows the line in the step with the line and in all later ones"""
    following = [step for step, amount in enumerate(thread) if amount]
    cover = next((step for step in following if thread[step] >= COVERING_THREAD), None)
    # the last step needs nothing after it
    before = following[1:-1] if cover is None else following[1:following.index(cover)]
    if cover is None or not _is_closed(line):
        return {step: UNKNOWN for step in [0] + before}
    return {0: PLACE, **{step: TRIM if len(before) == 1 else UNKNOWN for step in before}}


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
