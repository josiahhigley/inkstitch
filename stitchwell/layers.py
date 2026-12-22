# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""What lies on top of what, and how a picture needs fewer thread changes without looking different.

Fabric pulls together.  So where two areas meet, the lower one reaches a little below the upper one, otherwise a gap would show
between them.  Which one of them is the lower one can't be seen, but it can cost a thread change.
"""

from dataclasses import replace
from itertools import permutations
from typing import Dict, List, Optional, Sequence, Set, Tuple

import shapely
from lib.color_order import color_sorted_order, count_color_changes
from shapely import STRtree
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from .artwork import ArtShape

# Shapes closer together than this are treated as stitched on top of each other
OVERLAP_MM = 0.5
# How far an area reaches below the one on top of it
BELOW_MM = 0.6
# Smaller pieces of an area are left out
SPECK_MM2 = 0.3
# An area which would lose more than this keeps its place
MAX_LOSS = 0.5
THREAD_MM = 0.4
# Many exchanges are tried, so the search for the best order must not take long.  Most need less than 50 steps.
SEARCH_STATES = 500


def shapes_below(shapes: Sequence[BaseGeometry], distance: float = OVERLAP_MM) -> List[Set[int]]:
    """For each shape the ones before it which it lies on."""
    tree = STRtree(shapes)
    return [{int(other) for other in tree.query(shape, predicate='dwithin', distance=distance) if other < index}
            for index, shape in enumerate(shapes)]


def with_fewer_thread_changes(shapes: List[ArtShape], pull_compensation: float) -> List[ArtShape]:
    """The areas of two colors change places where they meet, if this saves a thread change.

    pull_compensation: how much longer than the area the rows of stitches are at each end (mm)
    """
    colors = [shape.color for shape in shapes]
    below = shapes_below([shape.geometry for shape in shapes])
    order = _best_order(colors, below)
    if order is None or _changes(colors, order) < len(set(colors)):
        return shapes
    for upper, lower in permutations(dict.fromkeys(colors), 2):
        pairs = [(above, other) for above, others in enumerate(below) for other in others if (colors[above], colors[other]) == (upper, lower)]
        # the edges of stripes and lines can't be moved
        if not pairs or any(shapes[index].role != "fill" for pair in pairs for index in pair):
            continue
        exchanged = [set(others) for others in below]
        for above, other in pairs:
            exchanged[above].remove(other)
            exchanged[other].add(above)
        new_order = _best_order(colors, exchanged)
        if new_order is not None and _changes(colors, new_order) < _changes(colors, order):
            # An area looks larger than it is: by half a thread, and by the pull compensation as long as the fabric doesn't pull.
            # So the edge which can be seen would move by both of them on both sides.  The compensation counts only once,
            # which is in the middle between the picture on the screen and the finished embroidery.
            pieces = _exchange(shapes, below, pairs, THREAD_MM + pull_compensation)
            if all(pieces):
                return [piece for index in new_order for piece in pieces[index]]
    return shapes


def _best_order(colors: Sequence[str], below: List[Set[int]]) -> Optional[List[int]]:
    """None: it isn't possible"""
    order = color_sorted_order([(color, color) for color in colors], below, max_states=SEARCH_STATES)
    position = {index: number for number, index in enumerate(order)}
    possible = all(position[other] < position[index] for index, others in enumerate(below) for other in others)
    return order if possible else None


def _changes(colors: Sequence[str], order: Sequence[int]) -> int:
    return count_color_changes([colors[index] for index in order])


def _exchange(shapes: List[ArtShape], below: List[Set[int]], pairs: Sequence[Tuple[int, int]], gap: float) -> List[List[ArtShape]]:
    """What becomes of each shape when the lower one of each pair gets on top.  Nothing: too little would be left of it.

    gap: how far the new upper one stays away from the other one, so that the edge between them doesn't seem to move
    """
    areas = [shapely.make_valid(shape.geometry) for shape in shapes]
    changed: Dict[int, BaseGeometry] = {}
    for lower in {lower for _upper, lower in pairs}:
        visible = areas[lower].difference(shapely.union_all([areas[index] for index, others in enumerate(below) if lower in others]))
        # it also takes over what reaches below a third area
        free = areas[lower].intersection(visible.buffer(BELOW_MM))
        for upper in [upper for upper, other in pairs if other == lower]:
            changed[upper] = changed.get(upper, areas[upper]).union(free.intersection(areas[upper].buffer(gap + BELOW_MM)))
            changed[lower] = changed.get(lower, areas[lower]).difference(areas[upper].buffer(gap))
        if changed[lower].area < (1 - MAX_LOSS) * visible.area or _loses_something_thin(visible, changed[lower], gap):
            changed[lower] = Polygon()
    return [_pieces(shape, changed[index]) if index in changed else [shape] for index, shape in enumerate(shapes)]


def _loses_something_thin(before: BaseGeometry, after: BaseGeometry, gap: float) -> bool:
    """Whether a part which could be seen, for example an eyelash, isn't wide enough for a thread any more."""
    seen = before.buffer(THREAD_MM / 2 - gap)
    stitched = shapely.union_all(_parts(after)).buffer(-THREAD_MM / 2)
    return bool(_parts(seen.difference(stitched.buffer(gap + THREAD_MM / 2))))


def _parts(area: BaseGeometry) -> List[Polygon]:
    return [part for part in getattr(area, "geoms", [area]) if isinstance(part, Polygon) and part.area > SPECK_MM2]


def _pieces(shape: ArtShape, area: BaseGeometry) -> List[ArtShape]:
    # what is not connected to the shape belongs to the other side of something thin in between
    polygons = [part for part in _parts(area) if part.intersects(shape.geometry)]
    return [replace(shape, geometry=polygon, d=" ".join(_path(ring) for ring in (polygon.exterior, *polygon.interiors))) for polygon in polygons]


def _path(ring: shapely.LinearRing) -> str:
    return "M " + " L ".join(f"{x:.3f},{y:.3f}" for x, y in ring.coords[:-1]) + " Z"
