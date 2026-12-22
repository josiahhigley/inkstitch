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
# thin lines end this much earlier when the next one starts beside them.  A slanted step looks like a pen which isn't lifted, a square one
# like a maze.
SHORTER = 0.7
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
        for first, second in self._steps(reach, hidden, maker):
            self._link(first, second, 3.0)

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
        good = (sizes < SHORT_STEP) | (seen <= 1)
        return list(zip(first[good].tolist(), second[good].tolist()))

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


def _without_corners(way: List[int], line_of: np.ndarray) -> List[int]:
    """Leaves a line one point (1 mm) before the place which is closest to the next line, so that the step is slanted."""
    lines = line_of[way]
    return [node for number, node in enumerate(way)
            if not (1 < number < len(way) - 1 and lines[number - 2] == lines[number - 1] == lines[number] != lines[number + 1])]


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
                result[-1].append(web.points[_without_corners(way, web.line_of)])
        index = int(web.line_of[node])
        start, end = web.ends(index)
        result[-1].append((lines[index], node != start))
        waiting.discard(index)
        here = start if node != start else end
    return result


def size_of(chain: List[Step]) -> float:
    """mm of lines, without the way between them"""
    return sum(float(lengths(step[0].center)[-1]) for step in chain if isinstance(step, tuple))


def worth_a_cut(chains: List[List[Step]], smallest: float) -> List[List[Step]]:
    """Without what is too small to be missed.  smallest: mm² of thread"""
    return [chain for chain in chains if sum(_area_of(step[0]).area for step in chain if isinstance(step, tuple)) >= smallest]


def to_shape(chains: List[List[Step]], color: str, fabric: Fabric, on_thread: bool = False) -> Optional[ArtShape]:
    """One shape, so that the lines stay in this order.  The thread is only cut between the chains.

    on_thread: the lines lie on areas which are stitched already, which hold the fabric
    """
    paths, areas = [], []
    for chain in map(_with_slanted_steps, chains):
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


def _with_slanted_steps(chain: List[Step]) -> List[Step]:
    result = list(chain)
    for index, (first, second) in enumerate(zip(chain, chain[1:])):
        if isinstance(first, tuple) and isinstance(second, tuple) and all(line.rails is None and not line.bold for line, _backwards in (first, second)):
            result[index] = _shortened(result[index], at_end=True)
            result[index + 1] = _shortened(second, at_end=False)
    return result


def _shortened(step: Step, at_end: bool) -> Step:
    assert isinstance(step, tuple)
    line, backwards = step
    along = lengths(line.center)
    if along[-1] < 6 * SHORTER:
        return step
    start, end = (SHORTER, along[-1]) if at_end == backwards else (0.0, along[-1] - SHORTER)
    at = np.concatenate([[start], along[(along > start) & (along < end)], [end]])
    return Line(np.stack([np.interp(at, along, line.center[:, axis]) for axis in (0, 1)], axis=1)), backwards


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
    return np.where((np.arange(count) % 2 == 0)[:, None], sides[0], sides[1])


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
