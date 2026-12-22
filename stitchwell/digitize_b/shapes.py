# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Write columns, lines and areas as shapes for the engine, in an order in which the needle travels little."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, MultiLineString, Point
from shapely.geometry.base import BaseGeometry

from ..artwork import ArtShape
from ..fabrics import Fabric
from .columns import Column
from .trace import path_data, polygon_path, resample, simplify

RUNG_DISTANCE = 2.5
# Lines which are closer together than this are stitched without cutting the thread (mm)
CONNECTED = 0.6
RUN_THREAD = 0.4
# points of a ring which are stitched twice
RING_LAP = 4


@dataclass
class Line:
    """Something thin which is stitched as single stitches."""
    points: np.ndarray
    closed: bool = False
    width: float = RUN_THREAD


def area_shape(color: str, geometry: BaseGeometry, angle: float) -> ArtShape:
    return ArtShape(color, polygon_path(geometry), "fill", geometry, params={
        "angle": f"{angle % 180:g}",
        # longer stitches where nobody sees them
        "fill_underlay_max_stitch_length_mm": "5"})


def _satin_params(fabric: Fabric, column: Column, one_way: bool) -> Dict[str, str]:
    params = {"satin_column": "true"}
    if one_way:
        # the walk in the middle goes to the far end and the satin comes back, so the needle ends where it started
        params["center_walk_underlay"] = "true"
        params["center_walk_underlay_repeats"] = "1"
    if column.width < 1.6:
        # there is no room for more below narrow satin
        params["contour_underlay"] = params["zigzag_underlay"] = "false"
        params["center_walk_underlay"] = "true"
    return params


def satin_shape(color: str, column: Column, fabric: Fabric, one_way: bool = False) -> Optional[ArtShape]:
    left, right = column.left, column.right
    if column.closed:
        # a bit more than once around, so no gap opens where the ring closes
        count = 1 + min(len(left) // 8, RING_LAP)
        left, right = np.concatenate([left, left[:count]]), np.concatenate([right, right[:count]])
    if len(left) < 2:
        return None
    rails = [simplify(left, False, 0.03), simplify(right, False, 0.03)]
    if any(len(rail) < 2 for rail in rails):
        return None
    rungs = _rungs(left, right, rails)
    if not rungs:
        return None
    lines = [(rail, False) for rail in rails] + [(rung, False) for rung in rungs]
    return ArtShape(color, path_data(lines), "satin", column.shape, column.width, _satin_params(fabric, column, one_way))


def _rungs(left: np.ndarray, right: np.ndarray, rails: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Lines across the column which tell the engine what is opposite to what."""
    lengths = np.concatenate([[0], np.cumsum(np.hypot(*np.diff((left + right) / 2, axis=0).T))])
    rail_lines = [LineString(rail) for rail in rails]
    count = max(1, int(lengths[-1] / RUNG_DISTANCE))
    if count == 2:
        # two rungs and two rails look the same to the engine
        count = 3
    positions = np.linspace(0, lengths[-1], count + 2)[1:-1]
    rungs: List[np.ndarray] = []
    lines: List[LineString] = []
    for position in positions:
        index = int(np.argmin(np.abs(lengths - position)))
        index = min(max(index, 1), len(left) - 2) if len(left) > 2 else 0
        across = right[index] - left[index]
        length = float(np.hypot(*across))
        if length < 1e-6:
            continue
        extra = across / length * min(0.15, 0.3 * length)
        rung = np.array([left[index] - extra, right[index] + extra])
        line = LineString(rung)
        if any(line.distance(other) < 0.05 for other in lines):
            continue
        if all(isinstance(line.intersection(rail), Point) for rail in rail_lines):
            rungs.append(rung)
            lines.append(line)
    if len(rungs) == 2:
        rungs.pop()
    return rungs


def run_shape(color: str, points: np.ndarray, width: float, repeats: int = 0, stitch_length: float = 2.2) -> Optional[ArtShape]:
    if len(points) < 2 or np.hypot(*np.diff(points, axis=0).T).sum() < 0.5:
        return None
    params = {"running_stitch_length_mm": f"{stitch_length:g}", "running_stitch_tolerance_mm": "0.1"}
    if repeats:
        params["bean_stitch_repeats"] = str(repeats)
    line = LineString(points)
    return ArtShape(color, path_data([(points, False)]), "run", line.buffer(max(width, RUN_THREAD) / 2), max(width, 0.3), params)


# ------------------------------------------------------------------------------------------------------------ routes

@dataclass
class _Node:
    column: Column
    children: List[Tuple[float, '_Node']] = field(default_factory=list)


def satin_route(color: str, columns: Sequence[Column], fabric: Fabric, start: Optional[np.ndarray] = None) -> List[ArtShape]:
    """Connected columns are stitched in one go: walk along a line, stitch what branches off, and come back on top of it."""
    shapes: List[ArtShape] = []
    if not columns:
        return shapes
    waiting = set(range(len(columns)))
    links = _links(columns)
    position = start if start is not None else np.array(columns[0].center[0])
    while waiting:
        first = min(waiting, key=lambda index: columns[index].shape.distance(Point(position)))
        group = _group(first, links, waiting)
        root = _root(group, columns, links)
        waiting -= group
        position = _stitch_group(color, root, columns, links, group, fabric, position, shapes)
    return shapes


def _links(columns: Sequence[Column]) -> List[Set[int]]:
    links: List[Set[int]] = [set() for _column in columns]
    tree = STRtree([column.shape for column in columns])
    for index, column in enumerate(columns):
        for other in tree.query(column.shape, predicate="dwithin", distance=CONNECTED):
            if other != index:
                links[index].add(int(other))
                links[int(other)].add(index)
    return links


def _group(first: int, links: List[Set[int]], waiting: Set[int]) -> Set[int]:
    group = {first}
    frontier = [first]
    while frontier:
        for other in links[frontier.pop()] & waiting - group:
            group.add(other)
            frontier.append(other)
    return group


def _root(group: Set[int], columns: Sequence[Column], links: List[Set[int]]) -> int:
    """The line everything else branches off is stitched last, so it covers the ends of the others."""
    return max(group, key=lambda index: (columns[index].closed, not any(columns[index].joints), len(links[index]), columns[index].length))


def _stitch_group(color: str, root: int, columns: Sequence[Column], links: List[Set[int]], group: Set[int], fabric: Fabric,
                  position: np.ndarray, shapes: List[ArtShape]) -> np.ndarray:
    done: Set[int] = {root}

    def visit(index: int, arrive: np.ndarray) -> np.ndarray:
        """Stitch a column with everything which hangs on it.  Returns where the needle is afterwards."""
        column = columns[index]
        center = column.center
        if column.closed:
            column = column.rolled(int(np.argmin(np.hypot(*(center - arrive).T))))
            center = column.center
        elif np.hypot(*(center[-1] - arrive)) < np.hypot(*(center[0] - arrive)):
            column = column.reversed()
            center = column.center
        line = LineString(np.concatenate([center, center[:1]]) if column.closed else center)
        children = []
        for other in links[index]:
            if other in group and other not in done:
                done.add(other)
                children.append(other)
        meets = {other: line.project(_meeting(column, columns[other])) for other in children}
        now = line.project(Point(arrive))
        walked = arrive
        for other in sorted(children, key=lambda child: meets[child]):
            target = meets[other]
            here = np.array(line.interpolate(target).coords[0])
            if abs(target - now) > 1.5 and np.hypot(*(here - walked)) > 1.5:
                _walk(color, line, now, target, shapes)
            walked = visit(other, here)
            now = line.project(Point(walked))
        shape = satin_shape(color, column, fabric, one_way=not column.closed)
        if shape is not None:
            shapes.append(shape)
        return np.array(center[0])
    return visit(root, position)


def _meeting(column: Column, other: Column) -> Point:
    """Where two columns touch."""
    common = column.shape.intersection(other.shape)
    if common.is_empty:
        ends = [Point(other.center[index]) for index in (0, -1)]
        return min(ends, key=lambda end: end.distance(column.shape))
    return common.centroid


def _walk(color: str, line: LineString, start: float, end: float, shapes: List[ArtShape]) -> None:
    from shapely.ops import substring
    part = substring(line, start, end)
    if isinstance(part, LineString) and part.length > 0.5:
        shape = run_shape(color, np.array(part.coords), RUN_THREAD, stitch_length=2.5)
        if shape is not None:
            shapes.append(shape)


def line_route(color: str, lines: Sequence[Line], start: Optional[np.ndarray] = None) -> List[ArtShape]:
    """Connected thin lines become one path which runs along each line and back again, like redwork."""
    shapes: List[ArtShape] = []
    waiting = set(range(len(lines)))
    geometries = [LineString(np.concatenate([line.points, line.points[:1]]) if line.closed else line.points) for line in lines]
    tree = STRtree(geometries) if geometries else None
    links: List[Set[int]] = [set() for _line in lines]
    for index, geometry in enumerate(geometries):
        assert tree is not None
        for other in tree.query(geometry, predicate="dwithin", distance=CONNECTED):
            if other != index:
                links[index].add(int(other))
                links[int(other)].add(index)
    position = start if start is not None else np.zeros(2)
    while waiting:
        first = min(waiting, key=lambda index: geometries[index].distance(Point(position)))
        group = _group(first, links, waiting)
        waiting -= group
        ends = [(float(np.hypot(*(lines[index].points[side] - position))) - (1000 if len(links[index]) <= 1 else 0), index)
                for index in group for side in (0, -1)]
        root = min(ends)[1]
        done = {root}
        path = _redwork(root, lines, geometries, links, group, done, position)
        points = np.array(path)
        width = float(np.average([lines[index].width for index in group], weights=[max(geometries[index].length, 0.1) for index in group]))
        shape = run_shape(color, simplify(points, False, 0.04), width, repeats=1 if width > 0.55 else 0, stitch_length=2.0)
        if shape is not None:
            shapes.append(shape)
            position = points[-1]
    return shapes


def _redwork(index: int, lines: Sequence[Line], geometries: Sequence[LineString], links: List[Set[int]], group: Set[int],
             done: Set[int], arrive: np.ndarray) -> List[Tuple[float, float]]:
    """There and back again, with everything which branches off on the way."""
    line, geometry = lines[index], geometries[index]
    if line.closed:
        shift = int(np.argmin(np.hypot(*(line.points - arrive).T)))
        points = np.roll(line.points, -shift, axis=0)
        geometry = LineString(np.concatenate([points, points[:1]]))
    children = [other for other in links[index] if other in group and other not in done]
    done.update(children)
    here = geometry.project(Point(arrive))
    stops = sorted((geometry.project(_closest(geometry, geometries[other])), other) for other in children)
    path: List[Tuple[float, float]] = []

    def along(start: float, end: float) -> None:
        from shapely.ops import substring
        part = substring(geometry, start, end)
        if isinstance(part, LineString):
            path.extend((x, y) for x, y in part.coords)

    def branch(position: float, other: int) -> None:
        point = np.array(geometry.interpolate(position).coords[0])
        path.append((float(point[0]), float(point[1])))
        path.extend(_redwork(other, lines, geometries, links, group, done, point))
        path.append((float(point[0]), float(point[1])))
    now = here
    # to the start, then to the end with all branches, then back
    along(now, 0.0)
    now = 0.0
    for position, other in stops:
        along(now, position)
        branch(position, other)
        now = position
    along(now, geometry.length)
    along(geometry.length, here)
    return path


def _closest(geometry: BaseGeometry, other: BaseGeometry) -> Point:
    from shapely.ops import nearest_points
    return nearest_points(geometry, other)[0]


def outline_of(polygons: Sequence[BaseGeometry]) -> BaseGeometry:
    return MultiLineString([ring for polygon in polygons for ring in [polygon.exterior, *polygon.interiors]])


def even_points(points: np.ndarray, spacing: float, closed: bool) -> np.ndarray:
    return resample(points, spacing, closed)
