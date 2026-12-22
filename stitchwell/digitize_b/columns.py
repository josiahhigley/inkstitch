# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Satin columns and lines from the pen strokes of a shape, with clean ends and joints."""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from .medial import JOINT, STEP, Stroke
from .trace import gaussian, polygons_of

# How far a line goes into the one it ends at (mm)
MIN_LAP, MAX_LAP = 0.35, 0.9
# Satin gets no narrower than this at its ends, very short stitches make knots (mm)
MIN_END_WIDTH = 0.7


@dataclass
class Column:
    """A stripe between two rails.  Points with the same index are opposite to each other."""
    left: np.ndarray
    right: np.ndarray
    closed: bool = False
    # which ends touch an other column or an area
    joints: Tuple[bool, bool] = (False, False)
    _shape: Optional[BaseGeometry] = field(default=None, repr=False)

    @property
    def center(self) -> np.ndarray:
        return (self.left + self.right) / 2

    @property
    def widths(self) -> np.ndarray:
        return np.hypot(*(self.left - self.right).T)

    @property
    def width(self) -> float:
        return float(np.median(self.widths))

    @property
    def length(self) -> float:
        center = self.center
        if self.closed:
            center = np.concatenate([center, center[:1]])
        return float(np.hypot(*np.diff(center, axis=0).T).sum())

    @property
    def shape(self) -> BaseGeometry:
        if self._shape is None:
            left, right = self.left, self.right
            if self.closed:
                left, right = np.concatenate([left, left[:1]]), np.concatenate([right, right[:1]])
            quads = shapely.polygons(np.stack([left[:-1], left[1:], right[1:], right[:-1]], axis=1))
            self._shape = unary_union([quad if quad.is_valid else quad.convex_hull for quad in quads]).buffer(0.01).simplify(0.02)
        return self._shape

    def reversed(self) -> 'Column':
        return Column(self.right[::-1], self.left[::-1], self.closed, (self.joints[1], self.joints[0]), self._shape)

    def rolled(self, start: int) -> 'Column':
        """The same ring with an other start."""
        return Column(np.roll(self.left, -start, axis=0), np.roll(self.right, -start, axis=0), True, self.joints, self._shape)


def _normals(points: np.ndarray, closed: bool) -> np.ndarray:
    if closed:
        steps = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    else:
        steps = np.gradient(points, axis=0) if len(points) > 2 else np.repeat(points[-1:] - points[:1], len(points), axis=0)
    steps = steps / np.maximum(np.hypot(*steps.T), 1e-9)[:, None]
    return np.stack([-steps[:, 1], steps[:, 0]], axis=1)


def _tangent(stroke: Stroke, at_end: bool) -> np.ndarray:
    """The direction in which the stroke leaves at one of its ends."""
    count = max(2, min(len(stroke.points), round(1.2 * float(np.median(stroke.radius)) / STEP) + 2))
    direction = stroke.points[-1] - stroke.points[-count] if at_end else stroke.points[0] - stroke.points[count - 1]
    return direction / max(float(np.hypot(*direction)), 1e-9)


def _body(points: np.ndarray, radius: np.ndarray, closed: bool) -> Column:
    normals = _normals(points, closed)
    left, right = _inner_limits(points, radius, closed)
    return Column(points + normals * left[:, None], points - normals * right[:, None], closed)


def _inner_limits(points: np.ndarray, radius: np.ndarray, closed: bool) -> Tuple[np.ndarray, np.ndarray]:
    """In narrow curves the inner rail must not run backwards, so it stays outside of the center of the curve."""
    if len(points) < 5:
        return radius, radius
    if closed:
        before, after = points - np.roll(points, 2, axis=0), np.roll(points, -2, axis=0) - points
    else:
        index = np.arange(len(points))
        before, after = points - points[np.maximum(index - 2, 0)], points[np.minimum(index + 2, len(points) - 1)] - points
    angle = np.arctan2(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0], (before * after).sum(axis=1))
    angle[np.hypot(*before.T) < 1e-9] = 0
    angle[np.hypot(*after.T) < 1e-9] = 0
    curve_radius = 2 * STEP / np.maximum(np.abs(angle), 1e-6)
    limit = 0.92 * curve_radius
    left = np.where(angle > 0, np.minimum(radius, limit), radius)
    right = np.where(angle < 0, np.minimum(radius, limit), radius)
    return left, right


def build_columns(strokes: Sequence[Stroke], region: Polygon, areas: Optional[BaseGeometry] = None) -> List[Column]:
    """Columns for the strokes of a region.  areas: what isn't stitched as a line, lines run into it."""
    # first everything which doesn't depend on others, then what ends there
    columns = [_column(stroke, region, []) for stroke in strokes]
    tree = STRtree([column.shape for column in columns]) if columns else None
    result = []
    for index, (stroke, column) in enumerate(zip(strokes, columns)):
        if tree is not None and not stroke.closed and JOINT in (stroke.start, stroke.end):
            around = column.shape.buffer(2 * float(stroke.radius.max()) + 2)
            others = [columns[other].shape for other in tree.query(around) if other != index]
            column = _column(stroke, region, others + ([areas] if areas is not None else []))
        result.append(column)
    return result


def _column(stroke: Stroke, region: Polygon, others: Sequence[BaseGeometry]) -> Column:
    if stroke.closed:
        return _body(stroke.points, stroke.radius, True)
    points = stroke.points
    left, right = (limit.copy() for limit in _inner_limits(points, stroke.radius, False))
    touches = [False, False]
    for at_end, kind in ((False, stroke.start), (True, stroke.end)):
        half = float(stroke.radius[-1 if at_end else 0])
        tip, direction = points[-1 if at_end else 0], _tangent(stroke, at_end)
        distance = None
        if kind == JOINT:
            if not others:
                continue
            reach = LineString([tip, tip + direction * (4 * half + 2)]).intersection(region)
            reach = min(getattr(reach, "geoms", [reach]), key=lambda part: part.distance(Point(tip)))
            if isinstance(reach, LineString) and reach.length > 1e-3:
                if Point(reach.coords[0]).distance(Point(tip)) > Point(reach.coords[-1]).distance(Point(tip)):
                    reach = LineString(reach.coords[::-1])
                distance = _way_into(reach, others)
            touches[1 if at_end else 0] = distance is not None
        if distance is None:
            more, more_left, more_right = _cap(tip, direction, half, region)
        else:
            count = max(1, round(distance / STEP))
            steps = np.linspace(distance / count, distance, count)
            more, more_left, more_right = tip + direction * steps[:, None], np.full(count, half), np.full(count, half)
        if at_end:
            points, left, right = np.concatenate([points, more]), np.concatenate([left, more_left]), np.concatenate([right, more_right])
        else:
            # left and right change sides when looking back
            points, left, right = np.concatenate([more[::-1], points]), np.concatenate([more_right[::-1], left]), \
                np.concatenate([more_left[::-1], right])
    normals = _normals(gaussian(points, 1.5, False), False)
    for at_end in (False, True):
        if touches[at_end]:
            _flare(points, normals, left, right, region, at_end, others)
    return Column(points + normals * left[:, None], points - normals * right[:, None], False, (touches[0], touches[1]))


def _flare(points: np.ndarray, normals: np.ndarray, left: np.ndarray, right: np.ndarray, region: Polygon, at_end: bool,
           others: Sequence[BaseGeometry]) -> None:
    """Widen a line where it runs into an other one, so the corners between them are covered."""
    half = float(np.median(left))
    count = min(len(points) // 2, round(2.2 * half / STEP))
    order = list(range(len(points) - count, len(points)) if at_end else range(count - 1, -1, -1))
    end = Point(points[-1 if at_end else 0])
    target = min(others, key=lambda other: other.distance(end))
    hidden = shapely.contains_xy(target, points[order, 0], points[order, 1])
    for sides, sign in ((left, 1.0), (right, -1.0)):
        width = half
        for index, inside in zip(order, hidden):
            if inside:
                # below or on top of the other line it only has to hold
                sides[index] = max(sides[index], width - 0.3)
                continue
            center = Point(points[index])
            ray = LineString([points[index], points[index] + sign * normals[index] * 1.9 * half]).intersection(region)
            free = next((part.length for part in getattr(ray, "geoms", [ray]) if part.distance(center) < 1e-3), half)
            width = min(max(free, sides[index]), width + 0.7 * STEP, 1.9 * half)
            sides[index] = max(width, sides[index])


def _way_into(ray: LineString, shapes: Sequence[BaseGeometry]) -> Optional[float]:
    """The distance from the start of the ray to a good place to end in one of the shapes."""
    best = None
    for shape in shapes:
        inside = ray.intersection(shape)
        for part in getattr(inside, "geoms", [inside]):
            if not isinstance(part, LineString) or part.length < 1e-3:
                continue
            entry, leave = sorted(ray.project(Point(part.coords[index])) for index in (0, -1))
            distance = entry + float(np.clip(0.4 * (leave - entry), min(MIN_LAP, leave - entry), MAX_LAP))
            if best is None or distance < best:
                best = distance
    return best


def _cap(tip: np.ndarray, direction: np.ndarray, half: float, region: Polygon) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Go on to the end of the shape and follow its outline there."""
    normal = np.array([-direction[1], direction[0]])
    step = 0.12
    points, left, right = [], [], []
    for number in range(1, int((3.2 * half + 1) / step)):
        center = tip + direction * number * step
        if not region.covers(Point(center)):
            break
        across = LineString([center + normal * half * 1.02, center - normal * half * 1.02]).intersection(region)
        own = next((part for part in getattr(across, "geoms", [across]) if part.distance(Point(center)) < 1e-6 and part.length > 0), None)
        if own is None:
            break
        sides = [float((np.array(coordinate) - center) @ normal) for coordinate in own.coords]
        points.append(center)
        left.append(min(max(sides), half))
        right.append(min(-min(sides), half))
    enough = [index for index in range(len(points)) if left[index] + right[index] >= min(MIN_END_WIDTH, 1.2 * half)]
    count = enough[-1] + 1 if enough else 0
    return np.array(points[:count]).reshape(-1, 2), np.array(left[:count]), np.array(right[:count])


def blob_column(polygon: Polygon, max_width: float) -> Optional[Column]:
    """Satin for a compact shape like an eye or a drop: stitches across its long axis.  None if the shape isn't suitable."""
    outline = np.array(polygon.exterior.coords)
    box = polygon.minimum_rotated_rectangle
    if not isinstance(box, Polygon):
        return None
    corners = np.array(box.exterior.coords)
    sides = corners[1] - corners[0], corners[2] - corners[1]
    long_side = max(sides, key=lambda side: float(np.hypot(*side)))
    length, width = float(np.hypot(*long_side)), polygon.area / max(float(np.hypot(*long_side)), 1e-9)
    if length < 0.5 or min(np.hypot(*side) for side in sides) > max_width:
        return None
    if width > 0.75 * length:
        # round things look calm with stitches which lie flat
        direction = np.array([0.0, 1.0])
    else:
        direction = long_side / length
    normal = np.array([-direction[1], direction[0]])
    along = outline @ direction
    low, high = float(along.min()), float(along.max())
    count = max(3, int(np.ceil((high - low) / 0.15)))
    middle = np.array(polygon.centroid.coords[0])
    left, right = [], []
    reach = length + 5
    for position in np.linspace(low, high, count + 2)[1:-1]:
        center = middle + direction * (position - middle @ direction)
        across = LineString([center + normal * reach, center - normal * reach]).intersection(polygon)
        parts = [part for part in getattr(across, "geoms", [across]) if part.length > 0.05]
        if not parts:
            continue
        if len(parts) > 1:
            return None
        ends = np.array(parts[0].coords)
        order = np.argsort(ends @ normal)
        left.append(ends[order[-1]])
        right.append(ends[order[0]])
    lefts, rights = np.array(left).reshape(-1, 2), np.array(right).reshape(-1, 2)
    enough = np.flatnonzero(np.hypot(*(lefts - rights).T) > min(MIN_END_WIDTH, 0.5 * width)) if len(lefts) else np.array([])
    if len(enough) < 3:
        return None
    chosen = slice(int(enough[0]), int(enough[-1]) + 1)
    return Column(lefts[chosen], rights[chosen])


def uncovered(region: Polygon, columns: Sequence[Column], min_area: float) -> List[Polygon]:
    """Parts of a shape which would stay without thread."""
    if not columns:
        return [region]
    covered = unary_union([column.shape for column in columns])
    rest = region.difference(covered.buffer(0.15))
    return polygons_of(rest.buffer(-0.25).buffer(0.35), min_area)
