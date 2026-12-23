# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Where on the fabric of a tag something has room.

A good place has fabric below all of it, and nothing else on it: neither the motif or the name which is there already, nor the lines of the tag
itself, for example the one inside of its edge.  All shapes are in pixels of the document.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import shapely
from lib.svg import PIXELS_PER_MM
from shapely.affinity import affine_transform
from shapely.geometry import Point, Polygon
from shapely.geometry.base import BaseGeometry

from .applique import is_tag
from .engine import Stitched, Unit, fabric_of
from .model import Item, text_settings

# The distance from the edge of the fabric and from the lines of the tag (mm).  Letters get their stitches anew when they get another size, so
# they are a little different.
INSIDE_MM = 0.5
# The distance from other things on the fabric, and a smaller one if there is no room for that (mm)
GAPS_MM = (1.0, 0.3)
# What has more than this share of itself on something else is meant to be there, like a name on a heart.  For a name on an initial which is so
# much larger it is less, because the name is often wider.
ON_IT, ON_INITIAL, MUCH_LARGER = 0.5, 0.25, 2
# Gaps between stitches which are smaller than this belong to a thing (mm).  A wreath is still open in the middle.
GAP_MM = 8.0
# Nothing has to get smaller than this share of its size only to stay off the lines of the tag
WORTH_IT = 0.75
# A motif is hard to recognize if more than this share of it is close to the lines of the tag, unless it is so much smaller than the tag.  This is
# a little stricter than the check about things on top of each other, because that one counts pixels.
ON_LINES, MUCH_SMALLER = 0.35, 0.095
# the size is found out so exactly, and corners which are closer to a straight line than this don't count (mm)
SIZE_STEP, FLAT_MM = 0.01, 0.05


@dataclass
class Spot:
    """A place where something fits."""
    # how much smaller it gets for that, or how much larger it is there
    factor: float
    # where its middle is then (mm)
    place: np.ndarray
    # what covers the fabric there
    shape: BaseGeometry


class TagRoom:
    """Knows for all tags of a project what lies on their fabric."""

    def __init__(self, stitched: Stitched):
        self.stitched = stitched
        self._numbers = {item.id: number for number, item in enumerate(stitched.project.items)}
        self._units: Dict[str, List[Unit]] = defaultdict(list)
        for unit in stitched.units:
            self._units[unit.item.id].append(unit)
        self._hulls: Dict[str, BaseGeometry] = {}
        self._faces: Dict[str, BaseGeometry] = {}

    def tag_below(self, item: Item) -> Optional[Item]:
        """The tag on which something has to fit.  Not if somebody has chosen to stitch it over the edge when everything else is finished."""
        place = self.stitched.on_applique.get(item.id)
        if place is None or place.over_edge and place.chosen and place.before_step is None:
            return None
        tag = self.stitched.project.items[self._numbers[place.applique]]
        return tag if is_tag(self.stitched.items[tag.id].pieces, self.stitched.project.fabric == "film") else None

    def group(self, item: Item) -> List[Item]:
        """An item and what is meant to lie on it"""
        return [item, *(other for other in self._others([item]) if self._is_above(other, item) and self._needed_by(other, item).is_empty)]

    def spot(self, item: Item, smallest: float, beside: Optional[Item] = None, taken: Sequence[BaseGeometry] = ()) -> Optional[Spot]:
        """The closest place where something fits together with what lies on it, in its size or in the largest one down to the smallest.

        beside: it has to get away from this, which can be the tag with its lines
        taken: what else gets a new place on the fabric"""
        spots = (self._spot(item, smallest, self._free(item, gap, taken, beside), beside is self.tag_below(item)) for gap in GAPS_MM)
        return next((spot for spot in spots if spot), None)

    def _spot(self, item: Item, smallest: float, free: BaseGeometry, is_off_lines: bool) -> Optional[Spot]:
        tag, center, shape = self.tag_below(item), _center(item), _around([self._hull(other) for other in self.group(item)])
        assert tag
        best = _largest_place(shape, center, free.difference(self._lines_beside(tag, shape, 1 if is_off_lines else ON_IT)), smallest)
        if not is_off_lines and (best is None or best[0] < WORTH_IT):
            across = _largest_place(shape, center, free, smallest)
            is_better = across is not None and (best is None or best[0] < WORTH_IT * across[0])
            if across and is_better and (item.type == "text" or not self._is_on_lines(tag, _scaled(self._outline(item), center, *across))):
                best = across
        return best and Spot(best[0], best[1] / PIXELS_PER_MM, _scaled(shape, center, *best))

    def larger(self, item: Item, factor: float, taken: Sequence[BaseGeometry] = ()) -> Optional[Spot]:
        """The closest place where something fits if it gets larger by this factor.  It doesn't get onto lines of the tag beside it."""
        group, center = self.group(item), _center(item)
        shape = _around([_scaled(self._hull(item), center, factor, center), *map(self._hull, group[1:])])
        tag = self.tag_below(item)
        assert tag
        lines = self._lines_beside(tag, self._hull(item), 0)
        places = (_closest_place(shape, center, self._free(item, gap, taken).difference(lines)) for gap in GAPS_MM)
        place = next((place for place in places if place is not None), None)
        return None if place is None else Spot(factor, place / PIXELS_PER_MM, _scaled(shape, center, 1, place))

    def fits_alone(self, item: Item, smallest: float) -> bool:
        """Whether something would have room on the fabric if nothing else was there"""
        return self._spot(item, smallest, self._fabric_below(item), False) is not None

    def neighbors(self, item: Item) -> List[Item]:
        """What else needs room on the fabric below an item"""
        fabric, group = self._fabric_below(item), self.group(item)
        return [other for other in self._others(group) if self._needed_by(other, item).intersects(fabric)]

    def is_on_fabric(self, item: Item) -> bool:
        """Not for what lies between the two tags of a file"""
        tag = self.tag_below(item)
        return tag is None or bool(fabric_of(self.stitched.items[tag.id], tag).intersects(self._hull(item)))

    def touches_lines(self, item: Item, tag: Item) -> bool:
        """Whether something lies on the stitches of its tag"""
        return bool(self._lines(tag).intersects(self._hull(item)))

    def _others(self, group: Sequence[Item]) -> List[Item]:
        """What has stitches, except the tag and the things in the group"""
        tag = self.tag_below(group[0])
        return [other for other in self.stitched.project.items if self._units.get(other.id) and other is not tag and other not in group]

    def _is_above(self, item: Item, other: Item) -> bool:
        """A piece of fabric is always below."""
        def level(one: Item) -> Tuple[bool, int]:
            return not self.stitched.items[one.id].pieces, self._numbers[one.id]
        return level(item) > level(other)

    def _hull(self, item: Item) -> BaseGeometry:
        """What an item covers together with its gaps and bays"""
        if item.id not in self._hulls:
            self._hulls[item.id] = _around([unit.geometry for unit in self._units[item.id]])
        return self._hulls[item.id]

    def _face(self, item: Item) -> BaseGeometry:
        """What an item covers without the large gaps and bays"""
        if item.id not in self._faces:
            gap = GAP_MM / 2 * PIXELS_PER_MM
            self._faces[item.id] = shapely.union_all([unit.geometry for unit in self._units[item.id]]).buffer(gap).buffer(-gap)
        return self._faces[item.id]

    def _outline(self, item: Item) -> BaseGeometry:
        """The whole face of a sketch, also where it has no stitches"""
        return shapely.union_all([Polygon(part.exterior) for part in shapely.get_parts(self._face(item))])

    def _lines(self, tag: Item) -> BaseGeometry:
        return shapely.union_all([unit.covered for unit in self._units[tag.id]])

    def _needed_by(self, other: Item, item: Item) -> BaseGeometry:
        """Where an item can't lie because of another one.  Nowhere, if one of them is meant to lie on the other one."""
        shape = self._hull(item)
        if not self._hull(other).intersects(shape):
            return self._hull(other)
        face = self._face(other)
        upper = shape if self._is_above(item, other) else face
        return Polygon() if face.intersection(shape).area > _meant_share(item, other) * upper.area else face

    def _fabric_below(self, item: Item) -> BaseGeometry:
        """The piece of fabric on which something lies: a file can have several tags"""
        tag, shape = self.tag_below(item), self._hull(item)
        assert tag
        pieces = shapely.get_parts(fabric_of(self.stitched.items[tag.id], tag))
        return max(pieces, key=lambda piece: (piece.intersection(shape).area, -piece.distance(shape))).buffer(-INSIDE_MM * PIXELS_PER_MM)

    def _free(self, item: Item, gap: float, taken: Sequence[BaseGeometry], beside: Optional[Item] = None) -> BaseGeometry:
        """The part of the fabric below an item on which nothing else lies"""
        fabric = self._fabric_below(item)
        near = [other for other in self._others(self.group(item)) if self._hull(other).intersects(fabric)]
        needed = [self._hull(other) if other is beside else self._needed_by(other, item) for other in near]
        return fabric.difference(shapely.union_all([*needed, *taken]).buffer(gap * PIXELS_PER_MM))

    def _lines_beside(self, tag: Item, shape: BaseGeometry, most: float) -> BaseGeometry:
        """The stitches of a tag on which a shape has at most this share of itself, and what is close to them"""
        lines = [line for line in shapely.get_parts(self._lines(tag)) if line.intersection(shape).area <= most * shape.area]
        return shapely.union_all(lines).buffer(INSIDE_MM * PIXELS_PER_MM)

    def _is_on_lines(self, tag: Item, shape: BaseGeometry) -> bool:
        """Then the check about things on top of each other would find it."""
        near = self._lines(tag).buffer(GAP_MM / 2 * PIXELS_PER_MM).intersection(shape)
        return bool(near.area > ON_LINES * shape.area > ON_LINES * MUCH_SMALLER * self._hull(tag).area)


def _meant_share(item: Item, other: Item) -> float:
    """What has more than this share of itself on the other one is meant to be there."""
    if item.type != "text" or other.type != "text":
        return ON_IT
    small, large = sorted((text_settings(item).height, text_settings(other).height))
    # nobody can read two names of about the same size on each other
    return ON_INITIAL if large >= MUCH_LARGER * small else 1


def _center(item: Item) -> np.ndarray:
    return np.array([item.x, item.y]) * PIXELS_PER_MM


def _around(shapes: Sequence[BaseGeometry]) -> BaseGeometry:
    return shapely.union_all(shapes).convex_hull.simplify(FLAT_MM * PIXELS_PER_MM)


def _scaled(shape: BaseGeometry, center: np.ndarray, factor: float, place: np.ndarray) -> BaseGeometry:
    return affine_transform(shape, [factor, 0, 0, factor, *(place - factor * center)])


def _largest_place(shape: BaseGeometry, center: np.ndarray, room: BaseGeometry, smallest: float) -> Optional[Tuple[float, np.ndarray]]:
    """The largest size in which something fits into the room, but not larger than it is, and the closest place for its center"""
    def place_for(factor: float) -> Optional[np.ndarray]:
        return _closest_place(_scaled(shape, center, factor, center), center, room)

    largest, place = 1.0, place_for(1.0)
    if place is not None:
        return largest, place
    best = place_for(smallest) if smallest < largest else None
    if best is None:
        return None
    while largest - smallest > SIZE_STEP:
        # what has room in one size also has it in each smaller one
        factor = (smallest + largest) / 2
        place = place_for(factor)
        if place is None:
            largest = factor
        else:
            smallest, best = factor, place
    return smallest, best


def _closest_place(shape: BaseGeometry, center: np.ndarray, room: BaseGeometry) -> Optional[np.ndarray]:
    """Where the center of a shape without bays can be so that all of it is in the room"""
    if room.contains(shape):
        return center
    parts = [part.simplify(FLAT_MM * PIXELS_PER_MM) for part in shapely.get_parts(room) if part.area > shape.area]
    if not parts:
        return None
    rings = [shapely.get_coordinates(ring) for ring in shapely.get_rings(parts)]
    edges = np.concatenate([np.stack([ring[:-1], ring[1:]], axis=1) for ring in rings])
    # with its center there the shape would lie across an edge of the room
    corners = shapely.get_coordinates(shape) - center
    across = shapely.convex_hull(shapely.multipoints((edges[:, :, None] - corners).reshape(len(edges), -1, 2)))
    free = shapely.union_all(parts).difference(shapely.union_all(across))
    return None if free.is_empty else shapely.get_coordinates(shapely.shortest_line(free, Point(center)))[0]
