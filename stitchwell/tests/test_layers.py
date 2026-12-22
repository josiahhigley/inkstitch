# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from typing import Dict, List
from unittest import TestCase

import shapely
from shapely.geometry import Point, box
from shapely.geometry.base import BaseGeometry

from stitchwell.artwork import Artwork, ArtShape
from stitchwell.engine import Engine, count_thread_changes
from stitchwell.layers import BELOW_MM, shapes_below, with_fewer_thread_changes
from stitchwell.model import Item, Project

ORANGE, BLACK, WHITE = "#f18f26", "#272b2b", "#ffffff"

FACE = box(-30, -30, 30, 30)
EYES = [Point(x, -5).buffer(5) for x in (-12, 12)]
EDGE = FACE.buffer(2).difference(FACE.buffer(-2))


def shape(color: str, geometry: BaseGeometry, role: str = "fill") -> ArtShape:
    d = " ".join("M " + " L ".join(f"{x},{y}" for x, y in ring.coords) + " Z" for ring in shapely.get_rings(geometry))
    return ArtShape(color, d, role, geometry)


def fox(role: str = "fill") -> List[ArtShape]:
    """The black eyes reach a little below the face, and the black edge is on top of it."""
    face = FACE.difference(shapely.union_all(EYES))
    return [shape(BLACK, eye.buffer(BELOW_MM), role) for eye in EYES] + [shape(ORANGE, face), shape(BLACK, EDGE, "satin")]


def visible(shapes: List[ArtShape]) -> Dict[str, BaseGeometry]:
    seen: Dict[str, BaseGeometry] = {}
    for part in shapes:
        seen = {color: area.difference(part.geometry) for color, area in seen.items()}
        seen[part.color] = seen.get(part.color, Point()).union(part.geometry)
    return seen


class LayersTest(TestCase):
    def test_eyes_get_on_top_of_the_face(self) -> None:
        before = fox()
        after = with_fewer_thread_changes(before)
        self.assertEqual([part.color for part in after], [ORANGE, BLACK, BLACK, BLACK])
        # the face reaches below the eyes now
        self.assertAlmostEqual(after[0].geometry.intersection(EYES[0]).area, EYES[0].area - EYES[0].buffer(-BELOW_MM).area, delta=0.1)
        # and everything looks the same
        old, new = visible(before), visible(after)
        for color, area in old.items():
            self.assertLess(area.symmetric_difference(new[color]).area, 0.1)

    def test_nothing_changes_if_it_does_not_help(self) -> None:
        for name, shapes in (("no edge", fox()[:3]), ("nothing", []), ("stripes can't be cut", fox("satin"))):
            with self.subTest(name=name):
                self.assertIs(with_fewer_thread_changes(shapes), shapes)

    def test_small_picture_on_the_other_color(self) -> None:
        # a white spot in the eye stays on top of it, and the face doesn't grow below the spot
        spot = shape(WHITE, box(-13, -1.5, -11, 1))
        before = [*fox()[:2], spot, *fox()[2:]]
        after = with_fewer_thread_changes(before)
        self.assertLess(visible(before)[WHITE].symmetric_difference(visible(after)[WHITE]).area, 0.1)

    def test_below(self) -> None:
        self.assertEqual(shapes_below([box(0, 0, 10, 10), box(5, 5, 20, 20), box(20.3, 0, 30, 10), box(50, 0, 60, 10)]), [set(), {0}, {1}, set()])

    def test_stitching_order(self) -> None:
        engine = Engine(lambda file: file, lambda item, fabric: Artwork(64, 64, fox()))
        stitched = engine.stitch(Project(items=[Item(type="picture", file="fox.png", width=64)]))
        self.assertEqual(count_thread_changes(stitched.units), 1)
