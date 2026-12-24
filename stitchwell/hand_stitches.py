# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Lines which look as if they were stitched by hand: thick, with stitches one can count.

Every stitch is made of five threads.  They start and end in the middle of the line and go over both of its sides in between.  So a
stitch is thin at its ends like a grain of rice, and the needle doesn't use the same hole again and again as with a bean stitch.
Where the pen goes over a line for a second time, the first way is only one thread, which disappears below the other ones.

A line is an array with the shape (number of points, 2), and all lengths are mm.
"""

from itertools import groupby
from typing import List, Sequence, Tuple

import numpy as np
from lib.stitches.running_stitch import even_running_stitch
from lib.utils.geometry import Point
from shapely import STRtree
from shapely import points as shapely_points

Line = np.ndarray

# Straight lines have stitches of this length.  Curves get shorter ones, which stay so close to the line that small letters are easy to read.
STITCH_MM = 2.2
TOLERANCE_MM = 0.15
# Shorter stitches would only be lumps, and without a corner which was too close to another point some would be longer than this
SHORTEST_MM = 0.9
LONGEST_MM = 2.8
# The threads at the sides are so far from the middle.  With the thread itself the line is about a millimeter wide.
SIDE_MM = 0.28
THREAD_MM = 0.4
WIDTH_MM = 2 * SIDE_MM + THREAD_MM
# They are shorter than the ones in the middle at both ends: at most this much, and this part of a short stitch
INSET_MM = 0.3
INSET_PART = 0.14
# Lines which are closer together than this and have the same direction are one line
SAME_LINE_MM = 0.5
SAME_DIRECTION = 0.97
# How exact lines are compared
STEP_MM = 0.25
# A dot is a small area: larger than a stitch is thick, not larger than a stitch is long, and with this distance between the threads
DOT_MM = (1.5, 2.4)
DOT_SPACING_MM = 0.22
# Fonts draw dots as scribbles, sometimes two of them in one go.  Their size compared to a capital letter: larger ones are signs like +.
DOT_SIZE = 0.3
TWO_DOTS_SIZE = (0.2, 0.38)
# The least room between the lines of two such dots.  If they were closer, the thread between them would not be cut.
DOTS_APART_MM = 1.2
# Some fonts draw a dot as a star, but a star which is larger than this is the sign *
STAR_SIZE = 0.2
# A round ring which is larger than this is the one of å, smaller ones are dots
RING_SIZE = 0.1


def hand_stitches(lines: Sequence[Line], height: float, width: float = WIDTH_MM) -> List[List[Line]]:
    """The needle points of each line, sometimes in two parts.

    The lines are the ones of one letter in stitching order.  height: of a capital letter.  width: of the line in mm
    """
    factor = max(width / WIDTH_MM, 1.0)
    side = max((width - THREAD_MM) / 2, SIDE_MM)
    lines = [_with_steps(line) for line in lines]
    drawn = _drawn_again(lines, SAME_LINE_MM * factor)
    stitched = [_dots(line, height, side, factor) or [_stitch(line, *again, side)] for line, again in zip(lines, drawn)]
    return [[_without_short(part) for part in parts] for parts in stitched]


def _lengths(line: Line) -> np.ndarray:
    """The way from the start of the line to each of its points."""
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])


def _with_steps(line: Line) -> Line:
    """The same line with more points.  The old ones stay, because some of them are corners."""
    lengths = _lengths(line)
    places = np.union1d(lengths, np.linspace(0, lengths[-1], int(lengths[-1] / STEP_MM) + 2))
    # points which are nearly the same have no direction
    places = places[np.concatenate([[True], np.diff(places) > 1e-3])]
    return np.stack([np.interp(places, lengths, line[:, axis]) for axis in (0, 1)], axis=1)


def _drawn_again(lines: Sequence[Line], same_line: float = SAME_LINE_MM) -> List[Tuple[np.ndarray, Line]]:
    """For the steps of each line: whether the same line is drawn once more after them, and where that is."""
    steps = np.concatenate([np.diff(line, axis=0) for line in lines])
    middles = np.concatenate([(line[:-1] + line[1:]) / 2 for line in lines])
    length = np.maximum(np.hypot(*steps.T), 1e-9)
    along = steps / length[:, None]
    way = np.cumsum(length)
    # only steps which are close to each other: all pairs of a very large letter would need gigabytes
    dots = np.array(shapely_points(middles), dtype=object)
    first, second = STRtree(dots.tolist()).query(dots, predicate="dwithin", distance=same_line)
    direction = (along[first] * along[second]).sum(axis=1)
    later = way[second] - way[first]
    # what follows directly is the line itself, but not if it goes back
    same = (direction < -SAME_DIRECTION) & (later > 0) | (direction > SAME_DIRECTION) & (later > 2 * same_line)
    first, second = first[same], second[same]
    order = np.lexsort((second, np.hypot(*(middles[first] - middles[second]).T), first))
    drawn_again, closest = np.unique(first[order], return_index=True)
    again = np.zeros(len(middles), dtype=bool)
    again[drawn_again] = True
    nearest = middles.copy()
    nearest[drawn_again] = middles[second[order[closest]]]
    ends = np.cumsum([len(line) - 1 for line in lines])[:-1]
    return list(zip(np.split(again, ends), np.split(nearest, ends)))


def _dots(line: Line, height: float, side: float = SIDE_MM, factor: float = 1.0) -> List[Line]:
    """The dots which are drawn with this line: a scribble, a star or a ring.  [] if it is something else, which is stitched as a line."""
    left, top = line.min(axis=0)
    right, bottom = line.max(axis=0)
    size, length = max(right - left, bottom - top), _lengths(line)[-1]
    long, short = np.linalg.svd(line - line.mean(axis=0), compute_uv=False)
    middle = (top + bottom) / 2
    if size < STAR_SIZE * height and length > 5.5 * size and short > 0.6 * long:
        return [_dot((left + right) / 2, middle, size, side, factor)]
    if _distance(line[0], line[-1]) > 0.2 * size:
        return []
    # there and back a few times, a star has more lines
    is_scribble = 3.3 * size < length < 5.5 * size
    if is_scribble and TWO_DOTS_SIZE[0] * height < size < TWO_DOTS_SIZE[1] * height and short < 0.66 * long:
        # like the ones of ë
        each = min(bottom - top, size / 2)
        apart = max(size - each, each + DOTS_APART_MM * factor)
        return [_dot((left + right + shift * apart) / 2, middle, each, side, factor) for shift in (-1, 1)]
    center = np.array([(left + right) / 2, middle])
    free = np.hypot(*(line - center).T).min() / size
    if free > 0.4 and RING_SIZE * height < size < DOT_MM[1] * factor:
        # large enough for a hole
        return [np.array(_thick(_needle_points(center + (line - center) * DOT_MM[1] * factor / size), side))]
    # an accent like the one of â goes there and back too, but not through its middle
    is_accent = is_scribble and free > 0.1
    if size < (DOT_SIZE * height if is_scribble else DOT_MM[1] * factor) and short > 0.6 * long and not is_accent:
        return [_dot(*center, size, side, factor)]
    return []


def _dot(center_x: float, center_y: float, size: float, side: float = SIDE_MM, factor: float = 1.0) -> Line:
    """Threads from one side to the other."""
    # what the font has is the middle of a thick line
    size = min(max(size + side, DOT_MM[0] * factor), DOT_MM[1] * factor)
    # the first and the last thread are not at the edge, because they would be too short there
    x = np.linspace(-0.4, 0.4, round(0.8 * size / DOT_SPACING_MM) + 1) * size
    y = np.sqrt(size ** 2 / 4 - x ** 2) * (-1) ** np.arange(len(x))
    return np.array(_split(np.stack([center_x + x, center_y + y], axis=1)))


def _stitch(line: Line, again: np.ndarray, nearest: Line, side: float = SIDE_MM) -> Line:
    points: List[np.ndarray] = [line[0]]
    for hidden, start, end in _parts(again, np.hypot(*np.diff(line, axis=0).T)):
        if hidden:
            # below the line which follows, also if the font isn't exact.  The corner where it turns back belongs to both.
            way = np.vstack([points[-1:], nearest[start:end], line[end:end + 1]])
            points += _needle_points(way)[1:]
        else:
            points[-1:] = _thick(_needle_points(line[start:end + 1]), side)
    return np.array(points)


def _parts(again: np.ndarray, lengths: np.ndarray) -> List[Tuple[bool, int, int]]:
    """Parts of a line which are drawn again and others, with the numbers of their first and last point.  Very short ones are not worth it."""
    again = again.copy()
    for wanted in (True, False):
        for value, start, end in _runs(again):
            if value == wanted and lengths[start:end].sum() < SHORTEST_MM and end - start < len(again):
                again[start:end] = not value
    return _runs(again)


def _runs(values: np.ndarray) -> List[Tuple[bool, int, int]]:
    result = []
    start = 0
    for value, run in groupby(values.tolist()):
        end = start + len(list(run))
        result.append((value, start, end))
        start = end
    return result


def _needle_points(line: Line) -> List[np.ndarray]:
    points = [np.array([stitch.x, stitch.y]) for stitch in even_running_stitch(_points(line), [STITCH_MM], TOLERANCE_MM)]
    result = points[:1]
    for point in [*(point for point in points[1:-1] if _distance(point, points[-1]) >= SHORTEST_MM), points[-1]]:
        if _distance(point, result[-1]) < SHORTEST_MM and point is not points[-1]:
            continue
        _append(result, point)
    return result


def _points(line: Line) -> List[Point]:
    return [Point(x, y) for x, y in line.tolist()]


def _distance(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.hypot(*(second - first)))


def _thick(points: Sequence[np.ndarray], side_mm: float = SIDE_MM) -> List[np.ndarray]:
    """Five threads for each stitch.  A wider line gets more threads, so the gaps stay closed."""
    result = [points[0]]
    offsets = [0.0] if side_mm <= SIDE_MM else list(np.linspace(-side_mm, side_mm, max(3, int(round(2 * side_mm / SIDE_MM)) + 1)))
    for start, end in zip(points, points[1:]):
        step, length = end - start, _distance(start, end)
        if length < SHORTEST_MM / 2:
            # all of the line is only so long
            _append(result, end)
            continue
        inset = step / length * min(INSET_MM, INSET_PART * length)
        across = np.array([-step[1], step[0]]) / length
        if side_mm <= SIDE_MM:
            side = across * side_mm
            for point in (end - inset - side, start + inset - side, end - inset + side, start + inset + side, end):
                _append(result, point)
            continue
        # from one side to the other, alternating, so the needle stays near the stitch
        if len(result) % 2:
            offsets = offsets[::-1]
        for offset in offsets:
            _append(result, start + inset + across * offset)
            _append(result, end - inset + across * offset)
        _append(result, end)
    return result


def _append(result: List[np.ndarray], point: np.ndarray) -> None:
    """Add a needle point, with others in between if the stitch would be too long for a thick line."""
    if result:
        start, distance = result[-1], _distance(result[-1], point)
        steps = int(np.ceil(distance / LONGEST_MM)) if distance > LONGEST_MM else 1
        for step in range(1, steps):
            result.append(start + (point - start) * (step / steps))
    result.append(point)


def _split(points: Sequence[np.ndarray]) -> List[np.ndarray]:
    result = [points[0]]
    for point in points[1:]:
        _append(result, point)
    return result


def _without_short(points: Sequence[np.ndarray]) -> Line:
    """Drop needle points which would make a stitch shorter than the machine test allows."""
    result = [points[0]]
    for point in points[1:-1]:
        if _distance(result[-1], point) >= 0.4:
            result.append(point)
    if len(points) > 1:
        if len(result) > 1 and _distance(result[-1], points[-1]) < 0.4:
            result[-1] = points[-1]
        elif _distance(result[-1], points[-1]) > 0:
            result.append(points[-1])
    return np.array(result)
