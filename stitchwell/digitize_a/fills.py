# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Areas of color: which one lies below which, how far they overlap, and in which direction they are stitched."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from ..artwork import ArtShape
from ..fabrics import Fabric
from .strokes import STEP, Stroke, path_data, satin_shape

# Colors below reach this far under the ones on top, because stitches pull the fabric together (mm)
UNDERLAP = 0.7
# Areas up to this size (mm²) are stitched on top of what is around them.  Below larger ones is a hole.
ON_TOP_AREA = 28.0
# Directions which look different next to each other
ANGLES = (30.0, 120.0, 75.0, 165.0, 0.0, 45.0, 135.0, 90.0)


@dataclass
class Area:
    label: int
    # what can be seen of it at the end
    visible: Polygon
    # what is stitched
    stitched: BaseGeometry
    angle: float = 0.0


def polygons(geometry: BaseGeometry, min_area: float = 0.0) -> List[Polygon]:
    return [part for part in getattr(geometry, "geoms", [geometry])
            if isinstance(part, Polygon) and not part.is_empty and part.area > min_area]


def layered(faces: Sequence[Tuple[int, Polygon]], order: Sequence[int], covered: BaseGeometry) -> List[Area]:
    """Put areas on top of each other so that no fabric can show between them, with two layers at most.

    order: labels from the first to the last one which is stitched, covered: where lines lie on top of the areas later
    """
    rank = {label: index for index, label in enumerate(order)}
    areas = [Area(label, polygon, polygon) for label, polygon in sorted(faces, key=lambda face: (rank[face[0]], -face[1].area))]
    if not areas:
        return []
    tree = STRtree([area.visible for area in areas])
    twice: List[BaseGeometry] = [covered] if not covered.is_empty else []
    for index, area in enumerate(areas):
        near = [int(other) for other in tree.query(area.visible, predicate="dwithin", distance=0.05) if other > index
                and areas[other].label != area.label]
        if not near:
            continue
        above = [areas[other] for other in near]
        extra = []
        reach = area.visible.buffer(UNDERLAP, quad_segs=3)
        # small areas inside of this one are stitched on top of it
        filled = Polygon(area.visible.exterior)
        for other in above:
            is_inside = other.visible.area < ON_TOP_AREA and filled.contains(other.visible.representative_point()) \
                and other.visible.area < 0.4 * area.visible.area
            extra.append(other.visible if is_inside else other.visible.intersection(reach))
        added = shapely.unary_union(extra)
        if twice:
            already = shapely.unary_union([geometry for geometry in twice if geometry.intersects(added)])
            added = added.difference(already.buffer(-0.02)) if not already.is_empty else added
        parts = [part for part in polygons(added.buffer(0)) if part.area > 0.05]
        if parts:
            added = MultiPolygon(parts)
            twice.append(added)
            joined = shapely.unary_union([area.visible, added.buffer(0.02)])
            pieces = polygons(joined)
            if pieces:
                area.stitched = max(pieces, key=lambda piece: piece.area)
    for area in areas:
        area.stitched = simple_outline(area.stitched)
    return [area for area in areas if not area.stitched.is_empty]


def simple_outline(geometry: BaseGeometry, tolerance: float = 0.03, thinnest: float = 0.5) -> BaseGeometry:
    """Few points, and without hairlines and tiny holes which can't be stitched."""
    opened = geometry.buffer(-thinnest / 2, quad_segs=6).buffer(thinnest / 2, quad_segs=6)
    parts = polygons(opened if not opened.is_empty else geometry)
    result = []
    for part in parts:
        holes = [ring for ring in part.interiors if Polygon(ring).area > 1.5]
        simple = Polygon(part.exterior, holes).simplify(tolerance)
        result += polygons(simple if simple.is_valid else simple.buffer(0), 0.3)
    if not result:
        return Polygon()
    return result[0] if len(result) == 1 else MultiPolygon(result)


def long_axis(geometry: BaseGeometry) -> Tuple[float, float]:
    """The direction (degrees, counterclockwise like in the stitch settings) in which a shape is longest, and how much longer it is."""
    rows, areas = [], []
    for part in polygons(geometry):
        triangles = shapely.constrained_delaunay_triangles(part)
        for triangle in triangles.geoms:
            corners = np.array(triangle.exterior.coords)[:3]
            rows.append(corners)
            areas.append(triangle.area)
    if not rows:
        return 0.0, 1.0
    corners, weights = np.array(rows), np.array(areas)
    centers = corners.mean(axis=1)
    middle = np.average(centers, axis=0, weights=weights)
    delta = corners - middle
    # second moments of triangles
    total = delta.sum(axis=1)
    moments = np.einsum("n,nki,nkj->ij", weights / 12, delta, delta) + np.einsum("n,ni,nj->ij", weights / 12, total, total)
    values, vectors = np.linalg.eigh(moments)
    direction = vectors[:, 1]
    return float(np.degrees(np.arctan2(-direction[1], direction[0])) % 180), float(np.sqrt(values[1] / max(values[0], 1e-9)))


def choose_angles(areas: List[Area]) -> None:
    """Stitches along the shape where it is long, and a different direction for each neighbor of the same kind."""
    axes = [long_axis(area.visible) for area in areas]
    tree = STRtree([area.visible for area in areas])
    neighbors: List[List[int]] = [[int(other) for other in tree.query(area.visible.buffer(1.5), predicate="intersects") if other != index]
                                  for index, area in enumerate(areas)]
    # one direction for each color, if its shapes have no clear direction
    base: Dict[int, float] = {}
    chosen: Dict[int, float] = {}
    for index in sorted(range(len(areas)), key=lambda i: -areas[i].visible.area):
        area = areas[index]
        axis, ratio = axes[index]
        near = [(chosen[other], min(areas[other].visible.area, area.visible.area)) for other in neighbors[index]
                if other in chosen and areas[other].label != area.label]
        options = [area.label in base and base[area.label], *ANGLES]
        if ratio > 1.9:
            # rows along a long shape need fewer turns, a bit across keeps the edges even
            options = [(axis + turn) % 180 for turn in (20, -20, 45, -45)]

        def quality(option: float) -> float:
            clash = sum(size * max(0.0, 1 - _between(option, angle) / 30) for angle, size in near)
            own = 0.7 * area.visible.area * (option != base.get(area.label, option))
            along = 0.1 * area.visible.area * _between(option, axis) / 90 * min(ratio - 1, 1)
            return clash + own + along

        values = [float(option) for option in options if option is not False]
        chosen[index] = area.angle = min(values, key=lambda option: (quality(option), values.index(option)))
        base.setdefault(area.label, area.angle)


def _between(one: float, other: float) -> float:
    difference = abs(one - other) % 180
    return min(difference, 180 - difference)


def area_shapes(area: Area, color: str, fabric: Fabric) -> List[ArtShape]:
    shapes = []
    for part in polygons(area.stitched):
        shape = small_satin(part, color, fabric)
        if shape is None:
            path = " ".join(path_data(np.array(ring.coords)[:-1], True) for ring in (part.exterior, *part.interiors))
            shape = ArtShape(color, path, "fill", part, params={"angle": f"{area.angle:.0f}"})
        shapes.append(shape)
    return shapes


def small_satin(polygon: Polygon, color: str, fabric: Fabric) -> Optional[ArtShape]:
    """Eyes, dots and small leaves shine if they are made of satin from side to side."""
    if polygon.interiors or polygon.area > 45 or polygon.area < 0.8:
        return None
    if polygon.area / polygon.convex_hull.area < 0.86:
        return None
    rectangle = polygon.minimum_rotated_rectangle
    if not isinstance(rectangle, Polygon):
        return None
    corners = np.array(rectangle.exterior.coords)
    one, two = corners[1] - corners[0], corners[2] - corners[1]
    if np.hypot(*one) < np.hypot(*two):
        one, two = two, one
    length, width = float(np.hypot(*one)), float(np.hypot(*two))
    if width > min(fabric.max_satin_width - 1, 6.0) or width < 0.7:
        return None
    along, across = one / length, two / width
    middle = corners[:4].mean(axis=0)
    grow = max(0.0, (fabric.min_satin_width - width) / 2)
    centers, widths = [], []
    count = max(6, int(round(length / STEP)))
    for at in np.linspace(-0.485, 0.485, count) * length:
        point = middle + along * at
        cut = polygon.intersection(LineString([point - across * width, point + across * width]))
        if cut.is_empty:
            continue
        ends = np.array([coordinate for part in getattr(cut, "geoms", [cut]) for coordinate in part.coords]) @ across
        low, high = float(ends.min()) - grow, float(ends.max()) + grow
        centers.append(along * (middle @ along + at) + across * (low + high) / 2)
        widths.append(high - low)
    if len(centers) < 6:
        return None
    # straight across: the center line has no influence on the direction of the stitches
    rails_ = Stroke(np.array(centers), np.array(widths), free=(False, False))
    return _straight_satin(rails_, across, color)


def _straight_satin(stroke: Stroke, across: np.ndarray, color: str) -> Optional[ArtShape]:
    half = across[None] * stroke.width[:, None] / 2
    left, right = stroke.points - half, stroke.points + half
    return satin_shape(stroke, color, edges=(left, right))
