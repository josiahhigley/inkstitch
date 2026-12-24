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
from typing import Callable, Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np
import shapely
from lib.svg import PIXELS_PER_MM
from shapely.affinity import affine_transform, translate
from shapely.geometry import Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient

from .applique import is_tag
from .engine import MAX_BELOW_EDGE, Stitched, Unit, fabric_of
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
# What gets larger may move so far for that (mm), if it still covers so much of its old place.  Nobody expects it anywhere else.
NEAR_MM, ON_OLD_PLACE = 10.5, 0.25
# the size is found out so exactly, and corners which are closer to a straight line than this don't count (mm)
SIZE_STEP, FLAT_MM = 0.01, 0.05


@dataclass
class Spot:
    """A place where something fits together with what goes along with it."""
    # the first one is the one which gets there
    items: List[Item]
    # how much smaller all of them get for that, or how much larger the first one is there
    factor: float
    # where the middle of the first one is then (mm)
    place: np.ndarray
    # what covers the fabric there
    shape: BaseGeometry


class TagRoom:
    """Knows for all tags of a project what lies on their fabric."""

    def __init__(self, stitched: Stitched, smallest: Callable[[Item], float]):
        """smallest: how much smaller something may get"""
        self.stitched = stitched
        self._smallest = smallest
        self._numbers = {item.id: number for number, item in enumerate(stitched.project.items)}
        self._units: Dict[str, List[Unit]] = defaultdict(list)
        for unit in stitched.units:
            self._units[unit.item.id].append(unit)
        self._hulls: Dict[str, BaseGeometry] = {}
        self._faces: Dict[str, BaseGeometry] = {}
        self._tag_lines: Dict[str, BaseGeometry] = {}
        self._found: Dict[Hashable, Tuple[List[Item], Optional[Spot]]] = {}

    def tag_below(self, item: Item) -> Optional[Item]:
        """The tag on which something has to fit.  Not if somebody has chosen to stitch it over the edge when everything else is finished."""
        place = self.stitched.on_applique.get(item.id)
        if place is None or place.over_edge and place.chosen and place.before_step is None:
            return None
        tag = self.stitched.project.items[self._numbers[place.applique]]
        return tag if is_tag(self.stitched.items[tag.id].pieces, self.stitched.project.fabric == "film") else None

    def group(self, item: Item, beside: Optional[Item] = None) -> List[Item]:
        """An item and what goes along with it, but not the thing beside which it needs a place"""
        return [item, *(other for other in self._others([item]) if other is not beside and self._goes_along(other, item))]

    def spot(self, item: Item, beside: Optional[Item] = None, taken: Sequence[BaseGeometry] = ()) -> Optional[Spot]:
        """The closest place where something fits together with what goes along, in its size or in the largest one which is possible.

        beside: it has to get away from this, which can be the tag with its lines
        taken: what else gets a new place on the fabric"""
        if beside is None:
            return self._as_on_copies(item, "spot", taken, lambda: self._find_spot(item, None, taken))
        return self._find_spot(item, beside, taken)

    def _find_spot(self, item: Item, beside: Optional[Item], taken: Sequence[BaseGeometry]) -> Optional[Spot]:
        tag = self.tag_below(item)
        frames = self._frames(item) if beside is None or beside is tag else []
        largest = max((frame for frame in frames if self.tag_below(frame) is tag), key=lambda frame: self._hull(frame).area, default=None)
        spot = None
        if largest is None or not self._has_to_move(largest, beside):
            group = self.group(item, beside)
            spots = (self._spot(group, self._free(group, gap, taken, beside), beside is tag) for gap in GAPS_MM)
            spot = next((spot for spot in spots if spot and self._is_still_in(spot, frames)), None)
        # what stands in a wreath doesn't leave it, so both of them move
        return spot or (largest and self._find_spot(largest, beside, taken))

    def _has_to_move(self, item: Item, beside: Optional[Item]) -> bool:
        """Whether something has the same problem as what lies on it"""
        if beside:
            return self.touches_lines(item, beside)
        return self.stitched.on_applique[item.id].over_edge or self.is_below_edge(item)

    def _spot(self, group: List[Item], free: BaseGeometry, is_off_lines: bool) -> Optional[Spot]:
        item, smallest = group[0], max(map(self._smallest, group))
        tag, center, shape = self.tag_below(item), _center(item), _around([self._hull(other) for other in group])
        assert tag
        best = _largest_place(shape, center, free.difference(self._lines_beside(tag, shape, 1 if is_off_lines else ON_IT)), smallest)
        if not is_off_lines and (best is None or best[0] < WORTH_IT):
            across = _largest_place(shape, center, free, smallest)
            is_better = across is not None and (best is None or best[0] < WORTH_IT * across[0])
            if across and is_better and (item.type == "text" or not self._is_on_lines(tag, _scaled(self._outline(item), center, *across))):
                best = across
        return best and Spot(group, best[0], best[1] / PIXELS_PER_MM, _scaled(shape, center, *best))

    def larger(self, item: Item, factor: float, taken: Sequence[BaseGeometry] = ()) -> Optional[Spot]:
        """The closest place where something fits if it gets larger by this factor.  It doesn't get onto lines of the tag beside it."""
        return self._as_on_copies(item, factor, taken, lambda: self._find_larger(item, factor, taken))

    def _find_larger(self, item: Item, factor: float, taken: Sequence[BaseGeometry]) -> Optional[Spot]:
        group, tag = self.group(item), self.tag_below(item)
        assert tag

        def place(most: float) -> Optional[Spot]:
            lines = self._lines_beside(tag, self._hull(item), most)
            spots = (self._larger_in(self._free(group, gap, taken).difference(lines), group, factor) for gap in GAPS_MM)
            return next((spot for spot in spots if spot), None)

        spot = place(0)
        if spot is None or item.type == "text":
            return spot
        # it may stay on a line which it touches now, but not if that is a new problem because it is larger or closer to the lines
        before, shape = self._outline(item), _scaled(self._outline(item), _center(item), factor, spot.place * PIXELS_PER_MM)
        is_problem = self._lines(tag).intersects(shape) and self._is_on_lines(tag, shape)
        is_old = self._is_on_lines(tag, before) and self._share_on_lines(tag, shape) <= self._share_on_lines(tag, before)
        return place(1) if is_problem and not is_old else spot

    def _larger_in(self, room: BaseGeometry, group: List[Item], factor: float) -> Optional[Spot]:
        """Only the first one of the group gets larger."""
        item, center, hull = group[0], _center(group[0]), self._hull(group[0])
        shape = _around([_scaled(hull, center, factor, center), *map(self._hull, group[1:])])
        place = _closest_place(shape, center, room)
        if place is None or np.hypot(*(place - center)) > NEAR_MM * PIXELS_PER_MM:
            return None
        spot = Spot(group, factor, place / PIXELS_PER_MM, _scaled(shape, center, 1, place))
        is_at_home = hull.intersection(_scaled(hull, center, factor, place)).area > ON_OLD_PLACE * hull.area
        return spot if is_at_home and self._is_still_in(spot, self._frames(item)) else None

    def fits_alone(self, item: Item) -> bool:
        """Whether something would have room on the fabric if nothing else was there, also nothing which goes along"""
        return self._as_on_copies(item, "alone", (), lambda: self._spot([item], self._fabric_below(item), False)) is not None

    def _as_on_copies(self, item: Item, about: Hashable, taken: Sequence[BaseGeometry], find: Callable[[], Optional[Spot]]) -> Optional[Spot]:
        """Most tags in a hoop are copies with the same things at the same places, so it is enough to look for the place on one of them."""
        tag = self.tag_below(item)
        assert tag
        near = self._hull(tag).union(self._hull(item))
        if any(shape.intersects(near) for shape in taken):
            return find()
        things = [item, *(other for other in self._others([item]) if self._hull(other).intersects(near))]
        looks = [(id(self.stitched.items[one.id]), len(self._units[one.id]), round(one.x - tag.x, 2), round(one.y - tag.y, 2),
                  self.tag_below(one) is tag, self._is_above(one, item)) for one in [tag, *things]]
        if (about, *looks) not in self._found:
            self._found[(about, *looks)] = things, find()
        first, spot = self._found[(about, *looks)]
        if spot is None or first is things:
            return spot
        twins, move = dict(zip((one.id for one in first), things)), np.array([item.x - first[0].x, item.y - first[0].y])
        return Spot([twins[one.id] for one in spot.items], spot.factor, spot.place + move, translate(spot.shape, *move * PIXELS_PER_MM))

    def neighbors(self, item: Item) -> List[Item]:
        """What else needs room on the fabric below an item.  What goes along can be in the way too: a purchased motif can't get much smaller."""
        fabric, group = self._fabric_below(item), self.group(item)
        return [*group[1:], *(other for other in self._others(group) if self._needed_by(other, item).intersects(fabric))]

    def is_on_fabric(self, item: Item) -> bool:
        """Not for what lies between the two tags of a file"""
        tag = self.tag_below(item)
        return tag is None or bool(fabric_of(self.stitched.items[tag.id], tag).intersects(self._hull(item)))

    def touches_lines(self, item: Item, tag: Item) -> bool:
        """Whether something lies on the stitches of its tag"""
        return bool(self._lines(tag).intersects(self._hull(item)))

    def is_below_edge(self, item: Item) -> bool:
        """Whether the edge of the fabric below something would hide a part of it if the edge was stitched later"""
        below = self.stitched.project.items[self._numbers[self.stitched.on_applique[item.id].applique]]
        area = shapely.union_all([unit.geometry for unit in self._units[item.id]])
        return area.difference(fabric_of(self.stitched.items[below.id], below)).area > MAX_BELOW_EDGE * area.area

    def _others(self, group: Sequence[Item]) -> List[Item]:
        """What has stitches, except the tag and the things in the group"""
        tag = self.tag_below(group[0])
        return [other for other in self.stitched.project.items if self._units.get(other.id) and other is not tag and other not in group]

    def _is_above(self, item: Item, other: Item) -> bool:
        """A piece of fabric is always below."""
        def level(one: Item) -> Tuple[bool, int]:
            return not self.stitched.items[one.id].pieces, self._numbers[one.id]
        return level(item) > level(other)

    def _goes_along(self, other: Item, item: Item) -> bool:
        """Whether another thing moves together with an item: because it lies on it, or because it is the smaller one of two things which belong
        together"""
        def size(one: Item) -> Tuple[float, int]:
            return self._hull(one).area, -self._numbers[one.id]
        is_smaller = size(other) < size(item)
        return self._belong_together(other, item) and (is_smaller or self._is_above(other, item) and self._lies_on(other, item))

    def _frames(self, item: Item) -> List[Item]:
        """Larger things on or in which an item stays when it moves, for example a wreath around it"""
        return [other for other in self._others(self.group(item)) if self._belong_together(other, item)]

    def _belong_together(self, item: Item, other: Item) -> bool:
        """Whether the smaller one is meant to stand on the larger one or in it, whichever was added first"""
        if any(self.stitched.items[one.id].pieces and self.tag_below(one) is None for one in (item, other)):
            # one of them is another tag
            return False
        small, large = sorted((self._hull(item), self._hull(other)), key=lambda hull: hull.area)
        is_accident = _have_one_size(item, other) and self._face(item).intersects(self._face(other))
        return bool(small.intersection(large).area > _meant_share(item, other) * small.area) and not is_accident

    def _lies_on(self, item: Item, other: Item) -> bool:
        """Whether an item is meant to be on the stitches of another one and not only between them"""
        shape = self._hull(item)
        return not _have_one_size(item, other) and self._face(other).intersection(shape).area > _meant_share(item, other) * shape.area

    def _is_still_in(self, spot: Spot, frames: Sequence[Item]) -> bool:
        item = spot.items[0]
        shape = _scaled(self._hull(item), _center(item), spot.factor, spot.place * PIXELS_PER_MM)
        return all(shape.intersection(self._hull(frame)).area > _meant_share(item, frame) * shape.area for frame in frames)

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
        if tag.id not in self._tag_lines:
            self._tag_lines[tag.id] = shapely.union_all([unit.covered for unit in self._units[tag.id]])
        return self._tag_lines[tag.id]

    def _needed_by(self, other: Item, item: Item) -> BaseGeometry:
        """Where an item can't lie because of another one.  Nowhere, if it is meant to lie on it."""
        if not self._hull(other).intersects(self._hull(item)):
            return self._hull(other)
        return Polygon() if self._lies_on(item, other) else self._face(other)

    def _fabric_below(self, item: Item) -> BaseGeometry:
        """The piece of fabric on which something lies: a file can have several tags"""
        tag, shape = self.tag_below(item), self._hull(item)
        assert tag
        pieces = shapely.get_parts(fabric_of(self.stitched.items[tag.id], tag))
        return max(pieces, key=lambda piece: (piece.intersection(shape).area, -piece.distance(shape))).buffer(-INSIDE_MM * PIXELS_PER_MM)

    def _free(self, group: Sequence[Item], gap: float, taken: Sequence[BaseGeometry], beside: Optional[Item] = None) -> BaseGeometry:
        """The part of the fabric below a group on which nothing else lies"""
        fabric = self._fabric_below(group[0])
        near = [other for other in self._others(group) if self._hull(other).intersects(fabric)]
        needed = [self._hull(other) if other is beside else self._needed_by(other, group[0]) for other in near]
        return fabric.difference(shapely.union_all([*needed, *taken]).buffer(gap * PIXELS_PER_MM))

    def _lines_beside(self, tag: Item, shape: BaseGeometry, most: float) -> BaseGeometry:
        """The stitches of a tag on which a shape has at most this share of itself, and what is close to them"""
        lines = [line for line in shapely.get_parts(self._lines(tag)) if line.intersection(shape).area <= most * shape.area]
        return shapely.union_all(lines).buffer(INSIDE_MM * PIXELS_PER_MM)

    def _is_on_lines(self, tag: Item, shape: BaseGeometry) -> bool:
        """Then the check about things on top of each other would find it."""
        return self._share_on_lines(tag, shape) > ON_LINES and shape.area > MUCH_SMALLER * self._hull(tag).area

    def _share_on_lines(self, tag: Item, shape: BaseGeometry) -> float:
        """How much of a shape is close to the lines of a tag"""
        return float(self._lines(tag).buffer(GAP_MM / 2 * PIXELS_PER_MM).intersection(shape).area / shape.area)


def _meant_share(item: Item, other: Item) -> float:
    """What has more than this share of itself on the other one is meant to be there."""
    return ON_INITIAL if item.type == other.type == "text" and not _have_one_size(item, other) else ON_IT


def _have_one_size(item: Item, other: Item) -> bool:
    """Nobody can read two names of about the same size on each other."""
    if item.type != "text" or other.type != "text":
        return False
    small, large = sorted((text_settings(item).height, text_settings(other).height))
    return large < MUCH_LARGER * small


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
    across = _along(edges, center - shapely.get_coordinates(orient(shape))[:-1])
    free = shapely.union_all(parts).difference(shapely.union_all(across))
    return None if free.is_empty else shapely.get_coordinates(shapely.shortest_line(free, Point(center)))[0]


def _along(edges: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """What a shape without bays covers when it moves along each edge.  Its corners are counterclockwise."""
    starts, ends = edges[:, None, 0], edges[:, None, 1]
    beside = (ends - starts)[:, 0, ::-1] * (1, -1) @ corners.T
    first, last = beside.argmax(axis=1)[:, None], beside.argmin(axis=1)[:, None]
    # one side of the shape is at the end of the edge and the other one at the start, the corners between the sides are at both
    count = (last - first) % len(corners)
    numbers = np.arange(len(corners) + 2)
    turned = corners[(first + numbers - (numbers > count)) % len(corners)]
    return np.asarray(shapely.polygons(turned + np.where((numbers > count)[..., None], starts, ends)))
