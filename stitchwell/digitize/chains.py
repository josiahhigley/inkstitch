# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Stitch many lines without cutting the thread: the way to the next line follows lines which are there anyway."""

from dataclasses import dataclass
from heapq import heappop, heappush
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
from shapely import STRtree, points as shapely_points
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from ..artwork import ArtShape
from ..fabrics import Fabric
from .curves import lengths, resample, simplify_line
from .shapes import THREAD_MM, Maker, path_data

STITCH_MM = 2.2
# Cutting the thread takes as long as sewing this many mm more than once
LONGEST_WAY = 70.0
# steps up to this length between two lines are hardly seen
SHORT_STEP = 1.3
# these two lines look like one
TOUCHING = 0.4
# Thin lines which are connected bend to each other over this length (mm).  Their pointed end looks like a lock of hair or a pen which isn't
# lifted, a square one like a maze.
BEND = 5.0
# longer ones catch on everything
LONGEST_STITCH = 7.0
# A spot which is wider is an area: long stitches from side to side would catch on everything.  Length of its stitches (mm)
WIDEST_SATIN, FILL_STITCH = 10.0, 3.6
# how far the line of stitches below such an area is from its edge (mm)
INSET = 0.7
# wider stripes need a line of stitches below them
NEEDS_UNDERLAY = 1.3


@dataclass
class Line:
    """What is stitched in one go.  All coordinates are mm."""
    center: np.ndarray
    # every stitch goes forward, back and forward again
    bold: bool = False
    # stitches go from side to side.  Both have the same number of points.
    rails: Optional[Tuple[np.ndarray, np.ndarray]] = None
    # how much 1 mm of it would be missed
    weight: float = 1.0
    # A part of a face.  A step from the nose to the mouth would change it, so it is only connected with what it touches.
    alone: bool = False


# a line and if it is stitched from its end to its start, or the way to the next one
Step = Union[Tuple[Line, bool], np.ndarray]


class _Web:
    """All points of all lines, and where it is possible to get from one line to another one."""

    def __init__(self, lines: List[Line], reach: float, hidden: np.ndarray, maker: Maker) -> None:
        """hidden: where nobody sees a step to the next line.  reach: longest step, mm"""
        self.lines = lines
        parts = [resample(line.center, 1.0)[0] for line in lines]
        self.starts = np.concatenate([[0], np.cumsum([len(part) for part in parts])])
        self.points = np.vstack(parts)
        self.line_of = np.repeat(np.arange(len(lines)), [len(part) for part in parts])
        self.links: List[List[Tuple[int, float]]] = [[] for _point in self.points]
        for first in range(len(self.points) - 1):
            if self.line_of[first] == self.line_of[first + 1]:
                self._link(first, first + 1, 1.0)
        close_to_end = np.zeros(len(self.points), dtype=bool)
        for ends in (self.starts[:-1], self.starts[1:] - 1):
            for shift in (-1, 0, 1):
                node = np.clip(ends + shift, 0, len(self.points) - 1)
                close_to_end[node[self.line_of[node] == self.line_of[ends]]] = True
        for first, second in self._steps(reach, hidden, maker):
            # steps between the middles of two lines look like a ladder
            self._link(first, second, 3.0 if close_to_end[first] and close_to_end[second] else 9.0)

    def _link(self, first: int, second: int, factor: float) -> None:
        cost = factor * float(np.hypot(*(self.points[first] - self.points[second])))
        self.links[first].append((second, cost))
        self.links[second].append((first, cost))

    def _steps(self, reach: float, hidden: np.ndarray, maker: Maker) -> List[Tuple[int, int]]:
        """The shortest step from every point to every other line close to it."""
        dots = np.array(shapely_points(self.points), dtype=object)
        first, second = STRtree(dots.tolist()).query(dots, predicate="dwithin", distance=reach)
        others = self.line_of[first] != self.line_of[second]
        first, second = first[others], second[others]
        sizes = np.hypot(*(self.points[first] - self.points[second]).T)
        order = np.lexsort((sizes, self.line_of[second], first))
        first, second, sizes = first[order], second[order], sizes[order]
        keys = first * len(self.lines) + self.line_of[second]
        closest = np.concatenate([[True], np.diff(keys) != 0]) if len(keys) else np.zeros(0, dtype=bool)
        first, second, sizes = first[closest], second[closest], sizes[closest]
        middle = np.array([maker.picture.width_mm, maker.picture.height_mm]) / 2
        height, width = hidden.shape
        seen = np.zeros(len(first))
        for share in (0.2, 0.4, 0.6, 0.8):
            place = (((1 - share) * self.points[first] + share * self.points[second] + middle) * maker.picture.pixels_per_mm).astype(int)
            seen += ~hidden[np.clip(place[:, 1], 0, height - 1), np.clip(place[:, 0], 0, width - 1)]
        alone = np.array([line.alone for line in self.lines])[self.line_of]
        good = np.where(alone[first] | alone[second], sizes < TOUCHING, (sizes < SHORT_STEP) | (seen <= 1))
        return list(zip(first[good].tolist(), second[good].tolist()))

    def bend(self, node: int, end: np.ndarray) -> None:
        """Move the end of a line."""
        index = int(self.line_of[node])
        nodes = slice(self.starts[index], self.starts[index + 1])
        at_start = node == nodes.start
        self.points[nodes] = bent(self.points[nodes], end, at_start, BEND)
        self.lines[index].center = bent(self.lines[index].center, end, at_start, BEND)

    def is_thin(self, node: int) -> bool:
        line = self.lines[self.line_of[node]]
        return line.rails is None and not line.bold

    def go(self, way: List[int]) -> np.ndarray:
        """The points of a way.  Thin lines bend to where the thread comes from."""
        start, before, node = way[0], way[-2], way[-1]
        if self.is_thin(node):
            # both of them if it goes from one end to another one
            both = before == start and self.is_thin(start)
            meeting = (self.points[before] + self.points[node]) / 2 if both else self.points[before].copy()
            if both:
                self.bend(start, meeting)
            self.bend(node, meeting)
        return self.points[way]

    def ends(self, line: int) -> Tuple[int, int]:
        return int(self.starts[line]), int(self.starts[line + 1]) - 1

    def way(self, start: int, waiting: Set[int]) -> Optional[List[int]]:
        """The shortest way along lines to the end of one which isn't stitched yet."""
        costs, before, queue = {start: 0.0}, {start: start}, [(0.0, start)]
        done: Set[int] = set()
        while queue:
            cost, node = heappop(queue)
            if node in done:
                continue
            done.add(node)
            line = int(self.line_of[node])
            if line in waiting and node in self.ends(line):
                return _back(before, node)
            for other, extra in self.links[node]:
                if cost + extra < min(costs.get(other, np.inf), LONGEST_WAY):
                    costs[other], before[other] = cost + extra, node
                    heappush(queue, (cost + extra, other))
        return None

    def closest_end(self, position: np.ndarray, waiting: Set[int]) -> int:
        nodes = np.array([node for line in sorted(waiting) for node in self.ends(line)])
        return int(nodes[np.argmin(np.hypot(*(self.points[nodes] - position).T))])


def _back(before: Dict[int, int], node: int) -> List[int]:
    result = [node]
    while before[result[-1]] != result[-1]:
        result.append(before[result[-1]])
    return result[::-1]


def bent(points: np.ndarray, end: np.ndarray, at_start: bool, reach: float) -> np.ndarray:
    """The same line with another end, and without a corner on the way to it.  reach: how much of the line moves"""
    along = lengths(points)
    away = along if at_start else along[-1] - along
    share = np.clip(1 - away / min(reach, 0.5 * along[-1]), 0, 1) ** 2
    result: np.ndarray = points + share[:, None] * (end - points[0 if at_start else -1])
    return result


def connected(lines: List[Line], reach: float, hidden: np.ndarray, maker: Maker) -> List[List[Step]]:
    """Every chain is stitched with one thread.  hidden: pixels where a step to the next line may be.  reach: length of these steps, mm"""
    lines = [line for line in lines if len(line.center) > 1 and lengths(line.center)[-1] > 0.3]
    if not lines:
        return []
    web = _Web(lines, reach, hidden, maker)
    waiting = set(range(len(lines)))
    result: List[List[Step]] = []
    here: Optional[int] = None
    while waiting:
        way = web.way(here, waiting) if here is not None else None
        if way is None:
            position = web.points[here] if here is not None else web.points.min(axis=0)
            node = web.closest_end(position, waiting)
            result.append([])
        else:
            node = way[-1]
            if len(way) > 1:
                result[-1].append(web.go(way))
        index = int(web.line_of[node])
        start, end = web.ends(index)
        result[-1].append((lines[index], node != start))
        waiting.discard(index)
        here = start if node != start else end
    return result


def value_of(chain: List[Step]) -> float:
    """How much it would be missed.  The way between its lines doesn't count."""
    return sum(step[0].weight * float(lengths(step[0].center)[-1]) for step in chain if isinstance(step, tuple))


def to_shape(chains: List[List[Step]], color: str, fabric: Fabric, on_thread: bool = False) -> Optional[ArtShape]:
    """One shape, so that the lines stay in this order.  The thread is only cut between the chains.

    on_thread: the lines lie on areas which are stitched already, which hold the fabric
    """
    paths, areas = [], []
    for chain in chains:
        stitches: List[np.ndarray] = []
        for step in chain:
            line, backwards = step if isinstance(step, tuple) else (Line(step), False)
            stitches.append(_stitches_of(line, backwards, fabric.satin_spacing / 2, not on_thread))
            areas.append(_area_of(line))
        points = np.vstack(stitches)
        points = points[np.concatenate([[True], np.hypot(*np.diff(points, axis=0).T) > 0.15])]
        if len(points) > 1:
            paths.append(path_data(points))
    if not paths:
        return None
    return ArtShape(color, " ".join(paths), "run", unary_union(areas), THREAD_MM, {"stroke_method": "manual_stitch"})


def _area_of(line: Line) -> BaseGeometry:
    if line.rails is None:
        return LineString(simplify_line(line.center, 0.05)).buffer(THREAD_MM / 2, quad_segs=2)
    return Polygon(np.vstack([line.rails[0], line.rails[1][::-1]])).buffer(0)


def _stitches_of(line: Line, backwards: bool, spacing: float, underlay: bool) -> np.ndarray:
    center = line.center[::-1] if backwards else line.center
    if line.rails is None:
        points = _even(center)
        if not line.bold:
            return points
        there, back = points[1:], points[:-1]
        return np.vstack([points[:1], np.stack([there, back, there], axis=1).reshape(-1, 2)])
    left, right = (rail[::-1] if backwards else rail for rail in line.rails)
    if np.hypot(*(right - left).T).max() > WIDEST_SATIN:
        return _filled(left, right, spacing, underlay)
    points = _from_side_to_side(left, right, spacing)
    if underlay and np.median(np.hypot(*(left - right).T)) > NEEDS_UNDERLAY and lengths(center)[-1] > 1.5:
        below = _even(center[2:-2] if len(center) > 8 else center)
        return np.vstack([below, below[::-1], points])
    return points


def _from_side_to_side(left: np.ndarray, right: np.ndarray, spacing: float) -> np.ndarray:
    along = np.maximum(lengths(left), lengths(right))
    count = max(3, round(along[-1] / spacing) + 1)
    at = np.interp(np.linspace(0, along[-1], count), along, np.arange(len(along)))
    index = np.arange(len(left))
    sides = [np.stack([np.interp(at, index, rail[:, axis]) for axis in (0, 1)], axis=1) for rail in (left, right)]
    result = np.where((np.arange(count) % 2 == 0)[:, None], sides[0], sides[1])
    if np.hypot(*(sides[1] - sides[0]).T).max() < LONGEST_STITCH:
        return result
    # one stitch more in every row of a big nose, not always at the same place
    between = result[:-1] + (result[1:] - result[:-1]) * np.array([0.4, 0.5, 0.6])[np.arange(count - 1) % 3, None]
    return np.vstack([np.stack([result[:-1], between], axis=1).reshape(-1, 2), result[-1:]])


def _filled(left: np.ndarray, right: np.ndarray, spacing: float, underlay: bool) -> np.ndarray:
    """An open mouth: rows of short stitches.  All lines from the left to the right side are parallel."""
    across = (right - left).sum(axis=0)
    axis = across / np.hypot(*across)
    down = np.array([-axis[1], axis[0]])
    down = down if (left[-1] - left[0]) @ down > 0 else -down
    heights = left @ down
    rows = np.arange(heights[0] + spacing / 2, heights[-1], spacing)
    starts, ends = (np.interp(rows, heights, side @ axis) for side in (left, right))
    result = []
    if underlay:
        inside = [np.stack([side @ axis + inset, heights], axis=1) for side, inset in ((left, INSET), (right, -INSET))]
        inside = [side[(right - left) @ axis > 3 * INSET] for side in inside]
        result += [_even(np.vstack([inside[0], inside[1][::-1], inside[0][:1]]))]
    for number, (row, start, end) in enumerate(zip(rows, starts, ends)):
        # the needle never makes holes side by side, they would be seen as a line
        holes = (np.arange(np.floor(start / FILL_STITCH), end / FILL_STITCH + 1) + (0, 0.5, 0.25, 0.75)[number % 4]) * FILL_STITCH
        along = np.array([start, *holes[(holes > start + 0.8) & (holes < end - 0.8)], end])
        result.append(np.stack([along if number % 2 == 0 else along[::-1], np.full(len(along), row)], axis=1))
    points: np.ndarray = np.vstack(result) @ np.stack([axis, down])
    return points


def _even(line: np.ndarray) -> np.ndarray:
    """Stitches which follow the line."""
    corners = simplify_line(line, 0.07)
    result = [corners[0]]
    for corner in corners[1:]:
        size = float(np.hypot(*(corner - result[-1])))
        if size < 0.5 and corner is not corners[-1]:
            continue
        count = max(1, int(np.ceil(size / STITCH_MM)))
        result += [result[-1] + (corner - result[-1]) * share for share in np.arange(1, count + 1) / count]
    return np.array(result)
