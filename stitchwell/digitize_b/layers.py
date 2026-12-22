# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""The stacking of the picture: areas below, lines and small details on top.

The lines are taken off first.  What was below them is filled in from the sides, so the areas become simple shapes, as if
someone had colored the page before drawing the outlines.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from shapely.geometry import MultiPoint, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from ..fabrics import Fabric
from .colors import difference
from .columns import Column, blob_column, build_columns, uncovered
from .labels import NOTHING, disk, fill_from_neighbours, parts_of
from .medial import cut_areas, find_strokes, medial_axis, prune
from .shapes import Line
from .trace import polygons_of, rasterize, trace

# How far an area goes on below what lies on top of it (mm)
UNDERLAP = 0.7
# An area isn't interrupted below lines up to about this width (mm)
SOLID_BELOW = 3.2


@dataclass
class Limits:
    """How small things may be, in mm and mm²."""
    # areas of a color which is similar to what is around them, and with a clear contrast
    min_area: float
    min_detail: float
    # stripes up to this width are satin
    max_satin: float
    min_satin: float
    # thinner than this is a line of single stitches
    min_line: float

    @classmethod
    def for_fabric(cls, fabric: Fabric, detail: float) -> 'Limits':
        detail = float(np.clip(detail, 0, 1))
        rough = fabric.min_satin_width
        return cls(min_area=float(np.interp(detail, [0, 0.5, 1], [12, 5, 2.5])) * (0.7 + 0.3 * rough),
                   min_detail=float(np.interp(detail, [0, 0.5, 1], [4, 1.3, 0.6])) * rough,
                   max_satin=min(fabric.max_satin_width, 6.5), min_satin=rough, min_line=0.62 * rough)


@dataclass
class Area:
    """A filled shape."""
    label: int
    geometry: BaseGeometry
    angle: float = 0.0


@dataclass
class Layer:
    """Everything of one color which is stitched together."""
    label: int
    areas: List[Area] = field(default_factory=list)
    columns: List[Column] = field(default_factory=list)
    lines: List[Line] = field(default_factory=list)


def clean(labels: np.ndarray, palette: np.ndarray, pixels_per_mm: float, limits: Limits) -> Tuple[np.ndarray, int]:
    """Merge specks into what is around them.  Returns the new labels and how many details were lost."""
    lost = 0
    square = pixels_per_mm ** 2
    for _pass in range(4):
        count, parts, part_labels, stats = parts_of(labels)
        areas = stats[:, cv2.CC_STAT_AREA] / square
        changed = False
        for part in np.argsort(areas[1:]) + 1:
            if areas[part] > limits.min_area:
                break
            left, top, width, height = stats[part, :4]
            window = (slice(max(top - 2, 0), top + height + 2), slice(max(left - 2, 0), left + width + 2))
            own = parts[window] == part
            around = (cv2.dilate(own.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~own
            neighbours, sizes = np.unique(labels[window][around], return_counts=True)
            if not len(neighbours):
                continue
            label = int(part_labels[part])
            closest = int(neighbours[np.argmax(sizes)])
            if label == NOTHING:
                # a hole: closed if it is tiny, otherwise the fabric can be seen
                if areas[part] < limits.min_detail:
                    labels[window][own] = closest
                    changed = True
                continue
            real = [int(other) for other in neighbours if other != NOTHING]
            contrast = min((float(difference(palette[label], palette[other])) for other in real), default=100.0)
            thickness = 2 * cv2.distanceTransform(cv2.copyMakeBorder(own.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
                                                  cv2.DIST_L2, 3).max() / pixels_per_mm
            if areas[part] >= limits.min_detail and contrast > 18 and thickness > 0.45:
                continue
            if areas[part] > 0.15:
                lost += 1
            labels[window][own] = closest
            changed = True
        if not changed:
            break
    return labels, lost


def build_layers(labels: np.ndarray, palette: np.ndarray, pixels_per_mm: float, limits: Limits, smooth: float = 0.2) -> List[Layer]:
    """The layers in the order of stitching."""
    ink = _line_color(labels, palette)
    base = np.full(labels.shape, NOTHING, dtype=np.int32)
    owners: List[int] = []
    outlines = Layer(ink)
    above = np.zeros(labels.shape, dtype=bool)
    if ink != NOTHING:
        # outlines are taken off first
        mask = labels == ink
        for polygon in trace(mask, pixels_per_mm, smooth):
            if polygon.area < 0.3:
                continue
            columns, lines, areas = split_shape(polygon, limits, True)
            outlines.columns += columns
            outlines.lines += lines
            for area in areas:
                base[rasterize(area, labels.shape, pixels_per_mm) & mask] = len(owners)
                owners.append(ink)
        above = mask & (base == NOTHING)
    for label in range(len(palette)):
        if label == ink or not (labels == label).any():
            continue
        parts = _same_below_lines(labels == label, above, pixels_per_mm)
        for part in range(1, parts.max() + 1):
            base[(parts == part) & (labels == label)] = len(owners)
            owners.append(label)

    order = _order(base, owners, len(palette), ink, above, pixels_per_mm)
    layers: List[Layer] = []
    for (late, label), index, polygons in _simple_areas(base, above, labels == NOTHING, owners, order, pixels_per_mm):
        layer = next((layer for layer in layers if layer.label == label), None)
        if layer is None or late:
            if layers and layers[-1].label == label:
                layer = layers[-1]
            else:
                layer = Layer(label)
                layers.append(layer)
        for polygon in polygons:
            columns, lines, areas = ([], [], [polygon]) if label == ink else split_shape(polygon, limits, False)
            layer.columns += columns
            layer.lines += lines
            layer.areas += [Area(label, area) for area in areas]
    if outlines.columns or outlines.lines:
        # with the dark areas, but below small lights
        dark = [layer for layer in layers if layer.label == ink]
        if dark:
            dark[0].columns += outlines.columns
            dark[0].lines += outlines.lines
        else:
            late_from = next((position for position, layer in enumerate(layers) if any(layer.label == other.label for other in layers[:position])),
                             len(layers))
            layers.insert(late_from, outlines)
    return layers


def _same_below_lines(mask: np.ndarray, lines: np.ndarray, pixels_per_mm: float) -> np.ndarray:
    """Number the parts of a color.  Parts with only a line between them belong together."""
    if lines.any():
        radius = SOLID_BELOW / 2 * pixels_per_mm + 1
        padding = int(radius) + 2
        padded = cv2.copyMakeBorder(mask.astype(np.uint8), padding, padding, padding, padding, cv2.BORDER_CONSTANT, value=0)
        closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, disk(radius))[padding:-padding, padding:-padding] > 0
        mask = mask | (closed & lines)
    return cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)[1]


Rank = Tuple[int, int]


def _order(base: np.ndarray, owners: List[int], colors: int, ink: int, above: np.ndarray, pixels_per_mm: float) -> List[Tuple[Rank, int]]:
    """Each color is stitched once, the big ones first and the outlines last.

    Only small lights inside of something which is stitched later, like the sparkle of an eye, are put on top at the end.
    """
    sizes = np.bincount(base[base != NOTHING], minlength=len(owners)) / pixels_per_mm ** 2
    totals = np.zeros(colors)
    for index, label in enumerate(owners):
        totals[label] += sizes[index]
    position = {int(label): place for place, label in enumerate(sorted(range(colors), key=lambda label: (label == ink, -totals[label])))}
    result = []
    kernel = disk(0.3 * pixels_per_mm + 1)
    for index, label in enumerate(owners):
        late = 0
        if sizes[index] < 25:
            own = base == index
            window = _window(own, len(kernel))
            ring = (cv2.dilate(own[window].astype(np.uint8), kernel) > 0) & ~own[window]
            around = base[window][ring]
            holders = around[around != NOTHING]
            if len(holders) > 0.9 * ring.sum() and above[window][ring].mean() < 0.02:
                holder = int(np.bincount(holders).argmax())
                if (holders == holder).mean() > 0.9 and position[owners[holder]] > position[label]:
                    late = 1
        result.append(((late, position[label]), index))
    result.sort(key=lambda entry: (entry[0], -sizes[entry[1]]))
    return result


def _line_color(labels: np.ndarray, palette: np.ndarray) -> int:
    """The thread of the outlines, if there is one which is really dark."""
    dark = [index for index in range(len(palette)) if (labels == index).any()]
    if not dark:
        return NOTHING
    best = min(dark, key=lambda index: float(palette[index][0]))
    return best if palette[best][0] < 45 else NOTHING


def split_shape(polygon: Polygon, limits: Limits, outlines: bool) -> Tuple[List[Column], List[Line], List[Polygon]]:
    """Decide for each part of a shape how it is stitched: satin columns, thin lines, or an area."""
    average = 2 * polygon.area / max(polygon.length, 1e-9)
    if average > 2.5 * limits.max_satin:
        return [], [], [polygon]
    axis = medial_axis(polygon, float(np.clip(average / 4, 0.12, 0.3)))
    if not axis.neighbours:
        return _compact(polygon, limits)
    prune(axis)
    circles = cut_areas(axis, limits.max_satin)
    strokes = find_strokes(axis) if axis.neighbours else []
    if len(circles):
        # parts of an area which stick out are only lines if they are really long and thin
        ratio = 1.3 if outlines else 5.0
        thin = limits.max_satin if outlines else 0.55 * limits.max_satin
        strokes = [stroke for stroke in strokes if stroke.length > ratio * stroke.width and stroke.width < thin]
        if not strokes:
            return [], [], [polygon]
        return _mixed(polygon, circles, strokes, limits)
    total = sum(stroke.length for stroke in strokes)
    widest = max((stroke.width for stroke in strokes), default=0.0)
    if not strokes or (len(strokes) == 1 and total < 0.9 * widest and not strokes[0].closed):
        return _compact(polygon, limits)
    if any(stroke.closed and stroke.length < 5.5 * stroke.width for stroke in strokes):
        # the stitches would pile up in the middle of such a small ring
        return [], [], [polygon]
    fine = [stroke for stroke in strokes if stroke.width < limits.min_line]
    if sum(stroke.length for stroke in fine) > 0.6 * total:
        return [], [Line(stroke.points, stroke.closed, stroke.width) for stroke in strokes], []
    columns = build_columns(_not_too_thin(strokes, limits), polygon)
    rest = uncovered(polygon, columns, 0.6)
    missing = sum(part.area for part in rest) / polygon.area
    if missing > (0.25 if outlines else 0.12) and average > 1.2 * limits.min_satin:
        return [], [], [polygon]
    if not outlines and total / len(strokes) < float(np.interp(average, [1.5, 3.0, 5.0], [1.0, 2.5, 4.0])) * average:
        # wide shapes with short arms look calmer as one area
        return [], [], [polygon]
    return columns, [], [part for part in rest if part.area > limits.min_detail]


def _not_too_thin(strokes: List, limits: Limits) -> List:
    for stroke in strokes:
        if stroke.width < limits.min_satin:
            stroke.radius = stroke.radius * (limits.min_satin / stroke.width)
        stroke.radius = np.maximum(stroke.radius, 0.35 * limits.min_satin)
    return strokes


def _compact(polygon: Polygon, limits: Limits) -> Tuple[List[Column], List[Line], List[Polygon]]:
    """Eyes, buttons and other small things without a direction."""
    column = blob_column(polygon, limits.max_satin)
    if column is None:
        column = blob_column(polygon.buffer(0.3).buffer(-0.3), limits.max_satin)
    if column is None or column.length < 0.8:
        return [], [], [polygon]
    if column.width < limits.min_satin:
        # small eyes and dots have to be big enough to be seen
        grow = (limits.min_satin - column.width) / 2
        column = blob_column(polygon.buffer(grow), limits.max_satin) or column
    return [column], [], []


def _mixed(polygon: Polygon, circles: np.ndarray, strokes: List, limits: Limits) -> Tuple[List[Column], List[Line], List[Polygon]]:
    """An area with lines, like the wheel and the frame of a tractor."""
    bodies = unary_union([column.shape for column in build_columns(strokes, polygon)])
    core = unary_union([MultiPoint(circles[circles[:, 2] == radius][:, :2]).buffer(radius) for radius in np.unique(circles[:, 2])]) \
        if len(circles) < 30 else _circles(circles)
    rest = polygon.difference(bodies.buffer(0.02)).buffer(-0.4).buffer(0.4).intersection(polygon)
    areas = [part for part in polygons_of(rest, limits.min_detail) if part.intersects(core)]
    lines = [Line(stroke.points, stroke.closed, stroke.width) for stroke in strokes if stroke.width < limits.min_line]
    wide = [stroke for stroke in strokes if stroke.width >= limits.min_line]
    columns = build_columns(_not_too_thin(wide, limits), polygon, unary_union(areas) if areas else None)
    return columns, lines, areas


def _circles(circles: np.ndarray) -> BaseGeometry:
    step = max(1, len(circles) // 200)
    return unary_union([MultiPoint([(x, y)]).buffer(radius * 0.98) for x, y, radius in circles[::step]])


def _simple_areas(base: np.ndarray, above: np.ndarray, nothing: np.ndarray, owners: List[int], order: List[Tuple[Rank, int]],
                  pixels_per_mm: float) -> List[Tuple[Rank, int, List[Polygon]]]:
    """Finish the areas: let them go on below lines and below later areas, and make them simple."""
    if not owners:
        return []
    # small leftovers beside the lines belong to the closest area
    known = base != NOTHING
    loose = ~known & ~above & ~nothing
    base = np.where(loose, fill_from_neighbours(base, ~known, known | nothing), base)
    known = base != NOTHING
    outside = nothing & ~known
    hidden = ~known & ~outside
    # each hidden pixel belongs to what is closest: an area or the fabric
    numbers = np.where(known, base + 1, 0).astype(np.int32)
    owner = fill_from_neighbours(numbers, hidden)
    distance = cv2.distanceTransform(hidden.astype(np.uint8), cv2.DIST_L2, 5) / pixels_per_mm
    rank = np.zeros(len(owners) + 1, dtype=np.int32)
    for position, (_rank, index) in enumerate(order):
        rank[index + 1] = position + 1
    ranks = rank[numbers]
    small = np.zeros(len(owners) + 1, dtype=bool)
    small[1:] = np.bincount(numbers.ravel(), minlength=len(owners) + 1)[1:] < 12 * pixels_per_mm ** 2
    lap = disk(0.6 * pixels_per_mm)
    bridge = disk(SOLID_BELOW / 2 * pixels_per_mm)
    margin = round((SOLID_BELOW + 1) * pixels_per_mm)
    result = []
    for full_rank, index in order:
        own = numbers == index + 1
        if not own.any():
            continue
        window = _window(own, margin)
        own = own[window]
        mine = hidden[window] & (owner[window] == index + 1)
        later = known[window] & (ranks[window] > rank[index + 1])
        grown = own | (mine & (distance[window] <= UNDERLAP))
        padded = cv2.copyMakeBorder((own | mine & grown).astype(np.uint8), margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=0)
        closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, bridge)[margin:-margin, margin:-margin] > 0
        # not interrupted by lines and by small things which are stitched later
        grown |= closed & (mine | (later & small[numbers[window]]))
        grown |= (cv2.dilate(own.astype(np.uint8), lap) > 0) & later
        full = np.zeros(base.shape, dtype=np.uint8)
        full[window] = grown
        polygons = [part for polygon in trace(full, pixels_per_mm, 0.3, min_hole=2.0)
                    for part in polygons_of(polygon.buffer(-0.2).buffer(0.2, join_style="mitre", mitre_limit=2), 0.8)]
        result.append(((full_rank[0], owners[index]), index, polygons))
    return result


def _window(mask: np.ndarray, margin: int) -> Tuple[slice, slice]:
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return slice(max(rows[0] - margin, 0), rows[-1] + margin + 1), slice(max(columns[0] - margin, 0), columns[-1] + margin + 1)


def choose_angles(areas: List[Area]) -> None:
    """Rows of stitches follow long shapes, and neighbours get different directions so they can be told apart."""
    favourites = [45.0, 135.0, 20.0, 160.0, 70.0, 110.0, 0.0, 90.0]
    by_label: Dict[int, List[float]] = {}
    for index, area in enumerate(areas):
        long_axis = _long_axis(area.geometry)
        neighbours = [other.angle for other in areas[:index] if other.geometry.distance(area.geometry) < 1.0]
        options = [(0.0, long_axis)] if long_axis is not None else []
        options += [(15.0 + 3 * position, angle) for position, angle in enumerate(favourites)]
        used = by_label.get(area.label, [])

        def cost(option: Tuple[float, float]) -> float:
            penalty, angle = option
            clash = max((max(0.0, 35 - _between(angle, other)) for other in neighbours), default=0.0)
            familiar = 0.0 if not used else min(_between(angle, other) for other in used) * 0.15
            return penalty + 2 * clash + familiar
        area.angle = round(min(options, key=cost)[1]) % 180
        by_label.setdefault(area.label, []).append(area.angle)


def _between(angle1: float, angle2: float) -> float:
    return abs((angle1 - angle2 + 90) % 180 - 90)


def _long_axis(geometry: BaseGeometry) -> Optional[float]:
    """The direction of long shapes, counterclockwise as Ink/Stitch wants it.  None for compact shapes."""
    box = geometry.minimum_rotated_rectangle
    if not isinstance(box, Polygon):
        return None
    corners = np.array(box.exterior.coords)
    sides = corners[1] - corners[0], corners[2] - corners[1]
    lengths = [float(np.hypot(*side)) for side in sides]
    if max(lengths) < 1.7 * min(lengths):
        return None
    side = sides[int(np.argmax(lengths))]
    return float(-np.degrees(np.arctan2(side[1], side[0]))) % 180
