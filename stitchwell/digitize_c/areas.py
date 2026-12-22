# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Areas of color: which ones there are, how far they reach below others, and how they are stitched."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon

from ..artwork import ArtShape
from .color import difference
from .curves import polygons_of
from .masks import (NOTHING, closed, components, distance_inside, distance_to, fill_from_neighbours, grow, opened, parts_of)
from .shapes import Maker

UNKNOWN = -2
# How far colors reach below what is on top of them.  Fabric pulls together and would show between them.
OVERLAP_MM = 0.6
BELOW_LINES_MM = 0.8


@dataclass
class Limits:
    """What is too small, in mm and mm².  They depend on the detail setting."""
    speck: float
    contrast_speck: float
    narrow: float
    line_max: float = 5.0
    satin_max: float = 6.2
    smooth: float = 0.3
    # small details have to differ this much from what is around them
    contrast: float = 22.0


def absorb_specks(labels: np.ndarray, colors: np.ndarray, limits: Limits, ppm: float, whiskers: bool = True) -> Tuple[np.ndarray, int]:
    """Small parts become a part of what is around them.  Returns the number of visible details which are lost."""
    labels = labels.copy()
    lost = 0
    if whiskers:
        for index in range(NOTHING, len(colors)):
            mask = labels == index
            rest = mask & ~opened(mask, 0.12 * ppm)
            for box, part, area in parts_of(rest, margin=3):
                if area < 0.6 * ppm ** 2:
                    labels[box] = fill_from_neighbours(labels[box], part)
    for _round in range(2):
        for index in range(NOTHING, len(colors)):
            for box, part, area in parts_of(labels == index, margin=3, diagonal=False):
                size = area / ppm ** 2
                if size >= limits.speck:
                    continue
                around = labels[box][grow(part, 1.5) & ~part]
                if not len(around):
                    continue
                neighbours, counts = np.unique(around, return_counts=True)
                contrast = 100.0
                if index != NOTHING and neighbours[counts.argmax()] != NOTHING:
                    contrast = float(difference(colors[index], colors[neighbours[counts.argmax()]]))
                if index == NOTHING:
                    if size >= 0.5 * limits.speck:
                        continue
                elif size >= limits.contrast_speck and contrast > limits.contrast and 2 * distance_inside(part).max() > 0.7 * ppm:
                    continue
                lost += index != NOTHING and size > 0.4 and contrast > 12
                if len(neighbours) == 1:
                    labels[box][part] = neighbours[0]
                else:
                    labels[box] = fill_from_neighbours(labels[box], part)
    return labels, lost


# --------------------------------------------------------------------------------------------------- lines or areas

def find_line_masks(labels: np.ndarray, colors: np.ndarray, limits: Limits, ppm: float) -> Dict[int, np.ndarray]:
    """For each color the pixels which belong to lines.  Colors with lines are sorted, the main color of outlines is the first one."""
    result: Dict[int, np.ndarray] = {}
    all_lines = np.zeros(labels.shape, dtype=bool)
    for index in np.argsort(colors[:, 0]):
        mask = labels == index
        lines = np.zeros(labels.shape, dtype=bool)
        for box, part, _area in parts_of(mask, margin=2):
            for piece in _thin_parts(part, limits, ppm):
                # Something thin between outlines is an area, the outlines lie on top of its edges
                edge = grow(piece, 1.5) & ~piece & ~part
                if edge.any() and all_lines[box][edge].mean() > 0.4:
                    continue
                lines[box] |= piece
        if lines.any():
            result[int(index)] = lines
            all_lines |= lines
    return result


def _thin_parts(part: np.ndarray, limits: Limits, ppm: float) -> List[np.ndarray]:
    distance = distance_inside(part)
    widest = 2 * float(distance.max())
    limit = limits.line_max * ppm
    if widest <= limit:
        return [part] if part.sum() > 3.0 * widest ** 2 else []
    core = grow(distance > limit / 2, limit / 2 + 1) & part
    result = []
    for box, piece, area in parts_of(part & ~core, margin=3):
        width = 4 * float(distance[box][piece].mean())
        if area < 2.5 * width ** 2 or area / max(width, 1) < 3 * ppm:
            continue
        # a corner of an area is wide where it starts
        contact = grow(core[box], 1.5) & piece
        _count, _parts, stats = components(contact)
        if len(stats) > 1 and stats[1:, cv2.CC_STAT_AREA].max() > 2.1 * width * 1.5:
            continue
        whole = np.zeros(part.shape, dtype=bool)
        whole[box] = piece
        # it reaches a little into the area, so that they hold together
        result.append(whole | (grow(whole, 0.9 * ppm) & core & grow(whole, 0.9 * ppm)))
    return result


def area_map(labels: np.ndarray, line_masks: Dict[int, np.ndarray], ppm: float) -> np.ndarray:
    """The areas below the lines: every area reaches a little below the lines at its edge."""
    result = labels.copy()
    lines = np.zeros(labels.shape, dtype=bool)
    for mask in line_masks.values():
        lines |= mask
    if not lines.any():
        return result
    result[lines] = UNKNOWN
    known = result >= 0
    if not known.any():
        result[lines] = NOTHING
        return result
    nearest = fill_from_neighbours(result, ~known)
    filled = result.copy()
    # A line inside of an area doesn't cut it into pieces
    for index in np.unique(result[known]):
        inside = closed(result == index, 2.1 * ppm) & lines
        filled[inside & (filled == UNKNOWN)] = index
    below = lines & (distance_to(known) <= BELOW_LINES_MM * ppm)
    filled[below] = nearest[below]
    filled[filled == UNKNOWN] = NOTHING
    return filled


# ------------------------------------------------------------------------------------------------------------- shapes

@dataclass
class Area:
    label: int
    polygon: Polygon
    # position in the stitching order of the colors
    level: int
    shape: Optional[ArtShape] = None
    angle: float = 0.0


@dataclass
class AreaMaker:
    maker: Maker
    limits: Limits
    # color of each label
    names: Sequence[str]
    areas: List[Area] = field(default_factory=list)

    def add_all(self, areas: np.ndarray, details: np.ndarray, order: Sequence[int]) -> None:
        """areas: a map of the areas, details: a map of everything which can be seen, order: labels from the bottom to the top."""
        ppm = self.maker.picture.pixels_per_mm
        level = np.full(len(self.names) + 2, 99)
        for position, label in enumerate(order):
            level[label] = position
        level_map = np.where(areas >= 0, level[areas], -1)
        for position, label in enumerate(order):
            mask = opened(areas == label, 0.4 * self.limits.narrow * ppm)
            for box, part, _area in parts_of(mask, margin=round(2 * ppm), diagonal=False):
                below = grow(part, OVERLAP_MM * ppm) & (level_map[box] > position)
                part = _fill_small_holes(part | below, details[box], ppm)
                for polygon in polygons_of(part, ppm, self.limits.smooth, self.limits.contrast_speck * 0.7 * ppm ** 2):
                    self.areas.append(Area(label, _moved(polygon, box), position))

    def shapes(self) -> List[ArtShape]:
        fills: List[Area] = []
        for area in self.areas:
            area.shape = self._satin(area)
            if area.shape is None:
                fills.append(area)
        _choose_angles(fills)
        for area in fills:
            area.shape = self.maker.fill(self.names[area.label], area.polygon, area.angle)
        return [area.shape for area in self.areas if area.shape is not None]

    def _satin(self, area: Area) -> Optional[ArtShape]:
        """Small round, long or pointed shapes look best with stitches from side to side."""
        ppm = self.maker.picture.pixels_per_mm
        rails = slice_into_rails(area.polygon, self.limits.satin_max * ppm, 0.25 * ppm)
        if rails is None:
            return None
        left, right = (self.maker.to_mm(rail) for rail in rails)
        return self.maker.satin_from_rails(self.names[area.label], left, right)


def _moved(polygon: Polygon, box: Tuple[slice, slice]) -> Polygon:
    offset = (box[1].start, box[0].start)
    return Polygon(np.array(polygon.exterior.coords) + offset, [np.array(ring.coords) + offset for ring in polygon.interiors])


def _fill_small_holes(mask: np.ndarray, details: np.ndarray, ppm: float) -> np.ndarray:
    """A small detail is stitched on top of the area, without a hole below it."""
    result = mask.copy()
    count, holes, stats = components(~mask, diagonal=False)
    edge = np.unique(np.concatenate([holes[0], holes[-1], holes[:, 0], holes[:, -1]]))
    for index in range(1, count):
        if index in edge or stats[index, cv2.CC_STAT_AREA] > 14 * ppm ** 2:
            continue
        hole = holes == index
        content = np.unique(details[hole & ~grow(mask, 2)])
        if len(content) <= 1 and NOTHING not in content and distance_inside(hole).max() < 1.7 * ppm:
            result |= hole
    return result


def slice_into_rails(polygon: Polygon, max_width: float, step: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Cut a simple shape across its long axis.  None if stitches from side to side would be too long or leave the shape."""
    if polygon.interiors or polygon.area > 6 * max_width ** 2:
        return None
    box = np.array(polygon.minimum_rotated_rectangle.exterior.coords)[:4]
    sides = box[1] - box[0], box[2] - box[1]
    sizes = [float(np.hypot(*side)) for side in sides]
    best = None
    for long, short in ((0, 1), (1, 0)):
        if sizes[short] > max_width or (best is not None and sizes[long] < 1.15 * sizes[short]):
            continue
        rails = _slices(polygon, sides[long] / max(sizes[long], 1e-6), step)
        if rails is not None and (best is None or sizes[long] > sizes[short]):
            best = rails
    return best


def _slices(polygon: Polygon, axis: np.ndarray, step: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    outline = np.array(polygon.exterior.coords)
    along = outline @ axis
    across = np.array([-axis[1], axis[0]])
    reach = np.abs(outline @ across).max() + 10
    start, end = float(along.min()), float(along.max())
    count = max(4, round((end - start) / step))
    left, right = [], []
    for position in np.linspace(start, end, count + 1)[1:-1]:
        cut = polygon.intersection(LineString([axis * position - across * reach, axis * position + across * reach]))
        if cut.is_empty:
            continue
        if cut.geom_type != "LineString":
            parts = [part for part in getattr(cut, "geoms", []) if part.length > 0.3 * step]
            if len(parts) != 1:
                return None
            cut = parts[0]
        points = np.array(cut.coords)
        points = points[np.argsort(points @ across)]
        left.append(points[0])
        right.append(points[-1])
    if len(left) < 4:
        return None
    first, second = np.array(left), np.array(right)
    widths = np.hypot(*(second - first).T)
    keep = np.flatnonzero(widths > max(0.18 * widths.max(), 0.4 * step))
    first, second = first[keep[0]:keep[-1] + 1], second[keep[0]:keep[-1] + 1]
    # stitches must not run along the outline
    slope = max(np.abs(np.diff(first @ across)).max(initial=0), np.abs(np.diff(second @ across)).max(initial=0))
    return (first, second) if len(first) >= 4 and slope < 6 * step else None


def _choose_angles(areas: List[Area]) -> None:
    """Follow the long axis of long shapes.  Neighbours get clearly different directions, then light shows where one ends."""
    choices = (45.0, 135.0, 20.0, 160.0, 70.0, 110.0, 90.0, 0.0)
    done: List[Area] = []
    for area in sorted(areas, key=lambda area: -area.polygon.area):
        axis, length = _long_axis(area.polygon)
        neighbours = [other for other in done if other.polygon.distance(area.polygon) < 15]
        best, best_cost = 45.0, float("inf")
        for number, choice in enumerate((*choices, (axis + 35) % 180, (axis - 35) % 180, axis)):
            cost = 0.03 * number
            if length > 1.7:
                # rows along a long shape are few and calm, rows exactly along it make the edge ragged
                off = _angle_between(choice, axis)
                cost += 0.6 * abs(off - 35) / 90 * min(length - 1, 2)
            for other in neighbours:
                gap = _angle_between(choice, other.angle)
                if other.label != area.label:
                    cost += max(0.0, 40 - gap) / 25
                else:
                    cost += gap / 200
            if cost < best_cost:
                best, best_cost = choice, cost
        area.angle = best
        done.append(area)


def _angle_between(first: float, second: float) -> float:
    gap = abs(first - second) % 180
    return min(gap, 180 - gap)


def _long_axis(polygon: Polygon) -> Tuple[float, float]:
    """Direction in degrees, counted like the engine does it (counterclockwise), and how much longer than wide it is."""
    box = np.array(polygon.minimum_rotated_rectangle.exterior.coords)[:4]
    sides = [box[1] - box[0], box[2] - box[1]]
    sizes = [float(np.hypot(*side)) for side in sides]
    long = int(np.argmax(sizes))
    return float(np.degrees(np.arctan2(-sides[long][1], sides[long][0])) % 180), sizes[long] / max(min(sizes), 1e-6)
