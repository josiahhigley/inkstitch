# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Areas of color: which ones there are, how far they reach below others, and how they are stitched."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from shapely.affinity import scale, translate
from shapely.geometry import LineString, Polygon

from ..artwork import ArtShape
from ..fabrics import Fabric
from .color import difference
from .curves import polygons_of
from .masks import (NOTHING, Slices, closed, components, distance_inside, distance_to, fill_from_neighbours, grow, opened, parts_of)
from .shapes import Maker

UNKNOWN = -2
# lightness, 0...100
DARK = 35.0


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
    # smaller holes are filled, compared with specks
    hole: float = 0.5
    # Lines which are wider than this have the same width everywhere, unless they are long lines of a pen
    bold: float = 2.6
    bold_pen: float = 2.6
    # Outlines this close to a circle, an ellipse or a straight line become perfect
    tolerance: float = 0.12


def absorb_specks(labels: np.ndarray, colors: np.ndarray, limits: Limits, ppm: float, whiskers: bool = True) -> Tuple[np.ndarray, int]:
    """Small parts become a part of what is around them.  Returns the number of visible details which are lost."""
    labels = labels.copy()
    if whiskers:
        _shave(labels, len(colors), ppm)
    lost = 0
    for _round in range(2):
        for index in range(NOTHING, len(colors)):
            for box, part, area in parts_of(labels == index, margin=3, diagonal=False):
                size = area / ppm ** 2
                around = labels[box][grow(part, 1.5) & ~part] if size < 2 * limits.speck else np.zeros(0, dtype=int)
                if not len(around):
                    continue
                neighbours, counts = np.unique(around, return_counts=True)
                outside = int(neighbours[counts.argmax()])
                contrast = float(difference(colors[index], colors[outside])) if NOTHING not in (index, outside) else 100.0
                # nobody sees a small dark gray window on black
                dark = NOTHING not in (index, outside) and max(colors[index][0], colors[outside][0]) < DARK
                if size >= limits.speck and not (dark and contrast < limits.contrast):
                    continue
                if _is_detail(part, size, contrast, limits, ppm) if index != NOTHING else size >= limits.hole * limits.speck:
                    continue
                lost += index != NOTHING and size > 0.4 and contrast > 12
                if len(neighbours) == 1:
                    labels[box][part] = outside
                else:
                    labels[box] = fill_from_neighbours(labels[box], part)
    return labels, lost


def _is_detail(part: np.ndarray, size: float, contrast: float, limits: Limits, ppm: float) -> bool:
    return bool(size >= limits.contrast_speck and contrast > limits.contrast and 2 * distance_inside(part).max() > 0.7 * ppm)


def _shave(labels: np.ndarray, count: int, ppm: float) -> None:
    """Remove hairs which are thinner than any thread."""
    for index in range(NOTHING, count):
        mask = labels == index
        for box, part, area in parts_of(mask & ~opened(mask, 0.12 * ppm), margin=3):
            if area < 0.6 * ppm ** 2:
                labels[box] = fill_from_neighbours(labels[box], part)


def close_gaps(labels: np.ndarray, colors: np.ndarray, ppm: float) -> None:
    """Fill narrow transparent rings between an outline and what is inside of it.  Nobody sees them on white paper, but on fabric."""
    for box, part, _area in parts_of(labels == NOTHING, margin=2, diagonal=False):
        rows, columns = np.nonzero(part)
        at_border = (0 in rows or 0 in columns or part.shape[0] - 1 in rows or part.shape[1] - 1 in columns)
        if at_border or 2 * distance_inside(part).max() > 3.5 * ppm:
            continue
        around = labels[box][grow(part, 1.5) & ~part]
        neighbours, counts = np.unique(around, return_counts=True)
        big = [int(label) for label, number in zip(neighbours, counts) if number > 0.2 * len(around)]
        if len(big) > 1:
            labels[box][part] = max(big, key=lambda label: colors[label][0])


# --------------------------------------------------------------------------------------------------- lines or areas

def find_line_masks(labels: np.ndarray, colors: np.ndarray, limits: Limits, ppm: float, hand_drawn: bool = False) -> Dict[int, np.ndarray]:
    """For each color the pixels which belong to lines.  Colors with lines are sorted, the main color of outlines is the first one."""
    result: Dict[int, np.ndarray] = {}
    all_lines = np.zeros(labels.shape, dtype=bool)
    for index in np.argsort(colors[:, 0]):
        mask = labels == index
        lines = np.zeros(labels.shape, dtype=bool)
        parts = [(box, part, _rays_of(part, ppm) if hand_drawn and np.hypot(*part.shape) < 9 * ppm else _thin_parts(part, limits, ppm))
                 for box, part, _area in parts_of(mask, margin=2)]
        if hand_drawn:
            _treat_pairs_alike(parts)
        for box, part, pieces in parts:
            for piece in pieces:
                if piece is not part and _is_in_between(piece, part, labels[box], colors, int(index)):
                    continue
                # Something thin between outlines is an area, the outlines lie on top of its edges
                edge = grow(piece, 1.5) & ~piece & ~part
                if edge.any() and all_lines[box][edge].mean() > 0.4:
                    continue
                lines[box] |= piece
        if lines.any():
            result[int(index)] = lines
            all_lines |= lines
    return result


def _treat_pairs_alike(parts: List[Tuple[Slices, np.ndarray, List[np.ndarray]]]) -> None:
    """Two eyes are never quite equal in a drawing.  If one of them is an area, the other one is no line."""
    sizes = np.array([(*part.shape, part.sum()) for _box, part, _pieces in parts], dtype=float).reshape(-1, 3)
    is_line = np.array([sum(piece.sum() for piece in pieces) > 0.5 * part.sum() for _box, part, pieces in parts], dtype=bool)
    for index in np.flatnonzero(is_line):
        ratios = sizes[~is_line] / sizes[index]
        if ((ratios > 0.6) & (ratios < 1.7)).all(axis=1).any():
            parts[index][2].clear()


def _thin_parts(part: np.ndarray, limits: Limits, ppm: float) -> List[np.ndarray]:
    distance = distance_inside(part)
    widest = 2 * float(distance.max())
    limit = limits.line_max * ppm
    # something small like an eye is painted
    bold = limits.bold_pen if np.hypot(*part.shape) > 20 * ppm else limits.bold
    if widest <= limit:
        return [part] if part.sum() > 3.0 * widest ** 2 and _is_stripe(distance, part, ppm, bold) else []
    core = grow(distance > limit / 2, limit / 2 + 1) & part
    _drop_meeting_points(core, part, distance, ppm)
    result = []
    # without the thin crust around the area
    rest = part & ~core
    for box, piece, area in parts_of(opened(rest, 0.35 * ppm) | rest & ~grow(core, 0.6 * ppm), margin=3):
        width = 4 * float(distance[box][piece].mean())
        if area < 2.5 * width ** 2 or area / max(width, 1) < 3 * ppm or not _is_stripe(distance[box], piece, ppm, bold - 1.2):
            continue
        # a corner of an area is wide where it starts, but there can also be a long outline behind it
        contact = grow(core[box], 1.5) & piece
        count, _parts, stats = components(contact)
        # a short bridge between two parts of an area
        if count > 2 and area / max(width, 1) < 9 * ppm:
            continue
        widest_contact = stats[1:, cv2.CC_STAT_AREA].max() if count > 1 else 0
        if widest_contact > 2.1 * width * 1.5 and area / max(width, 1) < 5 * widest_contact:
            continue
        whole = np.zeros(part.shape, dtype=bool)
        whole[box] = piece
        result.append(whole)
    return result


def _drop_meeting_points(core: np.ndarray, part: np.ndarray, distance: np.ndarray, ppm: float) -> None:
    """Where bold lines meet at a sharp angle they are wide, but this is still not an area."""
    thin = part & ~core
    ridge = thin & (distance >= cv2.dilate(distance, np.ones((3, 3), dtype=np.uint8)) - 1e-3) & (distance > 0.4 * ppm)
    if not ridge.any():
        return
    typical = float(np.median(distance[ridge]))
    for box, piece, area in parts_of(core):
        if distance[box][piece].max() < 1.9 * typical and area < 0.25 * thin.sum():
            core[box] &= ~piece


def _is_stripe(distance: np.ndarray, piece: np.ndarray, ppm: float, bold: float) -> bool:
    """Lines which are wider than bold (mm) have the same width everywhere, otherwise it is an area which happens to be narrow."""
    ridge = piece & (distance >= cv2.dilate(distance, np.ones((3, 3), dtype=np.uint8)) - 1e-3)
    widths = 2 * distance[ridge] / ppm
    if not len(widths) or np.percentile(widths, 90) < bold:
        return True
    return bool(np.percentile(widths, 25) > 0.7 * np.percentile(widths, 90))


def _is_in_between(piece: np.ndarray, part: np.ndarray, labels: np.ndarray, colors: np.ndarray, index: int) -> bool:
    """Outlines are darker or brighter than both sides.  This is only the narrow part of an area between two others."""
    around = labels[grow(piece, 1.5) & ~piece & ~part]
    around = around[around != NOTHING]
    if not len(around):
        return False
    steps = colors[around][:, 0] - colors[index][0]
    return bool((steps > 5).mean() > 0.2 and (steps < -5).mean() > 0.2)


def _rays_of(part: np.ndarray, ppm: float) -> List[np.ndarray]:
    """A small thing with thin lines around a thick middle, like an eye with its lashes."""
    distance = distance_inside(part)
    widest = 2 * float(distance.max())
    if widest < 1.2 * ppm:
        return [part]
    limit = max(1.0 * ppm, 0.62 * widest)
    core = grow(distance > limit / 2, limit / 2 + 1) & part
    result = []
    for box, piece, area in parts_of(part & ~core, margin=3):
        if area > 0.6 * ppm ** 2 and np.hypot(*(size.stop - size.start - 6 for size in box)) > 1.3 * ppm:
            result.append(np.zeros(part.shape, dtype=bool))
            result[-1][box] = piece
    return result


def _overlap(fabric: Fabric) -> float:
    """How far colors reach below what is on top of them, in mm.  Fabric pulls together and would show between them.

    Both sides also get wider by the compensation for the fabric.
    """
    return max(0.1, 1.1 - 2.5 * fabric.pull_compensation)


def _wide_line(fabric: Fabric) -> float:
    """Wider lines inside of an area have nothing of it below them, in mm.  On rough fabrics there is more thread anyway."""
    return 3.8 - 3.5 * fabric.pull_compensation


def area_map(labels: np.ndarray, line_masks: Dict[int, np.ndarray], ppm: float, fabric: Fabric,
             covered: Optional[np.ndarray] = None) -> np.ndarray:
    """The areas below the lines: every area reaches a little below the lines at its edge.

    covered: where the stitches of the lines are.  There must be no hole where they are narrower than in the picture.
    """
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
        inside = closed(result == index, _wide_line(fabric) / 2 * ppm) & lines
        filled[inside & (filled == UNKNOWN)] = index
    below = lines & (distance_to(known) <= _overlap(fabric) * ppm)
    filled[below] = nearest[below]
    if covered is not None:
        with_edge = fill_from_neighbours(result, result == UNKNOWN)
        filled[lines & ~covered] = with_edge[lines & ~covered]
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
        ppm, overlap = self.maker.picture.pixels_per_mm, _overlap(self.maker.fabric)
        level = np.full(len(self.names) + 2, 99)
        for position, label in enumerate(order):
            level[label] = position
        level_map = np.where(areas >= 0, level[areas], -1)
        for position, label in enumerate(order):
            mask = opened(areas == label, 0.4 * self.limits.narrow * ppm)
            for box, part, _area in parts_of(mask, margin=round(2 * ppm), diagonal=False):
                below = grow(part, overlap * ppm) & (level_map[box] > position)
                part = _fill_small_holes(part | below, details[box], ppm)
                for polygon in polygons_of(part, ppm, self.limits.smooth, self.limits.contrast_speck * 0.7 * ppm ** 2,
                                           self.limits.tolerance):
                    self.areas.append(Area(label, _moved(polygon, box), position))

    def shapes(self) -> List[ArtShape]:
        fills: List[List[Area]] = []
        for group in _equal_shapes(self.areas):
            if not self._make_satin(group):
                fills.append(group)
        _choose_angles(fills)
        for area in [area for group in fills for area in group]:
            area.shape = self.maker.fill(self.names[area.label], area.polygon, area.angle)
        return [area.shape for area in self.areas if area.shape is not None]

    def _make_satin(self, group: List[Area]) -> bool:
        """Small round, long or pointed shapes look best with stitches from side to side.  In equal shapes they have the same direction."""
        ppm = self.maker.picture.pixels_per_mm
        for axis in _axes(group[0].polygon, self.limits.satin_max * ppm):
            cuts = [slice_into_rails(area.polygon, self.limits.satin_max * ppm, 0.25 * ppm, axis) for area in group]
            shapes = [self.maker.satin_from_rails(self.names[area.label], self.maker.to_mm(cut[0]), self.maker.to_mm(cut[1]))
                      for area, cut in zip(group, cuts) if cut is not None]
            if len(shapes) == len(group) and None not in shapes:
                for area, shape in zip(group, shapes):
                    area.shape = shape
                return True
        return False


def _equal_shapes(areas: List[Area]) -> List[List[Area]]:
    """Eyes, wheels and other things which are found several times, also mirrored.  The biggest one is the first of its group."""
    groups: List[List[Area]] = []
    for area in sorted(areas, key=lambda area: -area.polygon.area):
        for group in groups:
            if group[0].label == area.label and _are_equal(group[0].polygon, area.polygon):
                group.append(area)
                break
        else:
            groups.append([area])
    return groups


def _are_equal(first: Polygon, second: Polygon) -> bool:
    if second.area < 0.75 * first.area:
        return False
    first, second = (translate(shape, -shape.centroid.x, -shape.centroid.y).buffer(0) for shape in (first, second))
    return any(first.intersection(other).area > 0.85 * second.area for other in (second, scale(second, -1, 1, origin=(0, 0))))


def shapes_of(labels: np.ndarray, line_masks: Dict[int, np.ndarray], names: Sequence[str], limits: Limits, maker: Maker,
              covered: Optional[np.ndarray] = None) -> List[ArtShape]:
    """Everything which is not a line, in stitching order.  names: the color of each label."""
    below = area_map(labels, line_masks, maker.picture.pixels_per_mm, maker.fabric, covered)
    found, counts = np.unique(below[below >= 0], return_counts=True)
    order = [int(label) for label in found[np.argsort(-counts)]]
    # the color of the outlines comes last, together with the lines
    order = [label for label in order if label not in line_masks] + [label for label in reversed(line_masks) if label in order]
    area_maker = AreaMaker(maker, limits, names)
    area_maker.add_all(below, labels, order)
    return area_maker.shapes()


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


def _axes(polygon: Polygon, max_width: float) -> List[np.ndarray]:
    """Directions along which a shape could be cut into short stitches, the best one first."""
    box = _corners(polygon)
    sides = [box[1] - box[0], box[2] - box[1]]
    sizes = [float(np.hypot(*side)) for side in sides]
    long = int(np.argmax(sizes))
    if sizes[long] < 1.15 * sizes[1 - long]:
        # the direction of a round thing would be a matter of luck
        return [np.array([0.0, 1.0]), np.array([1.0, 0.0])] if sizes[long] <= max_width else []
    return [sides[index] / max(sizes[index], 1e-6) for index in (long, 1 - long)
            if sizes[1 - index] <= max_width and sizes[index] > sizes[1 - index] / 1.15]


def slice_into_rails(polygon: Polygon, max_width: float, step: float, axis: Optional[np.ndarray] = None) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Cut a simple shape across this axis, or across the best one.

    None if stitches from side to side would be too long or leave the shape.
    """
    if polygon.interiors or polygon.is_empty or polygon.area > 6 * max_width ** 2:
        return None
    for direction in _axes(polygon, max_width) if axis is None else [axis]:
        rails = _slices(polygon, direction, step)
        if rails is not None and np.hypot(*(rails[1] - rails[0]).T).max() <= 1.05 * max_width:
            return rails
    return None


def _slices(polygon: Polygon, axis: np.ndarray, step: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    outline = np.array(polygon.exterior.coords)
    along = outline @ axis
    across = np.array([-axis[1], axis[0]])
    reach = np.abs(outline @ across).max() + 10
    start, end = float(along.min()), float(along.max())
    count = max(4, round((end - start) / step))
    left, right = [], []
    # two more close to the ends, which are often round
    first_cut = 0.3 * (end - start) / count
    for position in [start + first_cut, *np.linspace(start, end, count + 1)[1:-1], end - first_cut]:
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


def _choose_angles(groups: List[List[Area]]) -> None:
    """Follow the long axis of long shapes.  Neighbours get clearly different directions, then light shows where one ends.

    All areas of a group get the same direction.
    """
    choices = (45.0, 135.0, 20.0, 160.0, 70.0, 110.0, 90.0, 0.0)
    done: List[Area] = []
    for group in groups:
        axis, length = _long_axis(group[0].polygon)
        neighbours = [other for other in done if any(other.polygon.distance(area.polygon) < 15 for area in group)]
        best, best_cost = 45.0, float("inf")
        for number, choice in enumerate((*choices, (axis + 35) % 180, (axis - 35) % 180, axis)):
            cost = 0.03 * number
            if length > 1.7:
                # rows along a long shape are few and calm, rows exactly along it make the edge ragged
                off = _angle_between(choice, axis)
                cost += 0.6 * abs(off - 35) / 90 * min(length - 1, 2)
            for other in neighbours:
                gap = _angle_between(choice, other.angle)
                if other.label != group[0].label:
                    cost += max(0.0, 40 - gap) / 25
                else:
                    cost += gap / 200
            if cost < best_cost:
                best, best_cost = choice, cost
        for area in group:
            area.angle = best
        done += group


def _angle_between(first: float, second: float) -> float:
    gap = abs(first - second) % 180
    return min(gap, 180 - gap)


def _corners(polygon: Polygon) -> np.ndarray:
    """The narrowest rectangle around a shape."""
    rectangle = polygon.minimum_rotated_rectangle
    return np.array(rectangle.exterior.coords if isinstance(rectangle, Polygon) else [polygon.bounds[:2]] * 4)[:4]


def _long_axis(polygon: Polygon) -> Tuple[float, float]:
    """Direction in degrees, counted like the engine does it (counterclockwise), and how much longer than wide it is."""
    box = _corners(polygon)
    sides = [box[1] - box[0], box[2] - box[1]]
    sizes = [float(np.hypot(*side)) for side in sides]
    long = int(np.argmax(sizes))
    return float(np.degrees(np.arctan2(-sides[long][1], sides[long][0])) % 180), sizes[long] / max(min(sizes), 1e-6)
