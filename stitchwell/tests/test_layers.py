# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from typing import Dict, List, Sequence
from unittest import TestCase

import shapely
from shapely.geometry import MultiPolygon, Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from stitchwell.artwork import Artwork, ArtShape
from stitchwell.engine import Engine, count_thread_changes
from stitchwell.layers import BELOW_MM, THREAD_MM, shapes_below, with_fewer_thread_changes
from stitchwell.model import Item, Project

PULL = 0.2
ORANGE, BLACK, WHITE = "#f18f26", "#272b2b", "#ffffff"

FACE = box(-30, -30, 30, 30)
EYES = [Point(x, -5).buffer(5) for x in (-12, 12)]
EDGE = FACE.buffer(2).difference(FACE.buffer(-2))


def shape(color: str, geometry: BaseGeometry, role: str = "fill") -> ArtShape:
    d = " ".join("M " + " L ".join(f"{x},{y}" for x, y in ring.coords) + " Z" for ring in shapely.get_rings(geometry))
    return ArtShape(color, d, role, geometry)


def fox(role: str = "fill", eyes: Sequence[BaseGeometry] = EYES) -> List[ArtShape]:
    """The black eyes reach a little below the face, and the black edge is on top of it."""
    face = FACE.difference(shapely.union_all(eyes))
    return [shape(BLACK, eye.buffer(BELOW_MM), role) for eye in eyes] + [shape(ORANGE, face), shape(BLACK, EDGE, "satin")]


def lashes(width: float) -> List[Polygon]:
    return [eye.union(box(eye.centroid.x - width / 2, -20, eye.centroid.x + width / 2, -5)) for eye in EYES]


def visible(shapes: List[ArtShape]) -> Dict[str, BaseGeometry]:
    seen: Dict[str, BaseGeometry] = {}
    for part in shapes:
        seen = {color: area.difference(part.geometry) for color, area in seen.items()}
        seen[part.color] = seen.get(part.color, Point()).union(part.geometry)
    return seen


class LayersTest(TestCase):
    def test_eyes_get_on_top_of_the_face(self) -> None:
        before = fox()
        after = with_fewer_thread_changes(before, PULL)
        self.assertEqual([part.color for part in after], [ORANGE, BLACK, BLACK, BLACK])
        # The rows of the face end inside of the eyes, so the eyes looked smaller than they are.  They still do.
        gap = THREAD_MM + PULL
        self.assertAlmostEqual(after[1].geometry.area, EYES[0].buffer(-gap).area, delta=0.1)
        # the face reaches below the eyes now
        self.assertAlmostEqual(after[0].geometry.intersection(EYES[0]).area, EYES[0].area - EYES[0].buffer(-gap - BELOW_MM).area, delta=0.1)
        # everything else looks the same, and there is no hole
        old, new = visible(before), visible(after)
        rest = FACE.buffer(5).difference(shapely.union_all(EYES))
        for color, area in old.items():
            self.assertLess(area.symmetric_difference(new[color]).intersection(rest).area, 0.1)
        self.assertLess(shapely.union_all(list(old.values())).symmetric_difference(shapely.union_all(list(new.values()))).area, 0.1)

    def test_nothing_changes_if_it_does_not_help(self) -> None:
        for name, shapes in (("no edge", fox()[:3]), ("nothing", []), ("stripes can't be cut", fox("satin")),
                             ("too small", fox(eyes=[Point(0, 0).buffer(1)])), ("eyelashes get lost", fox(eyes=lashes(1.3))),
                             ("spots get lost", fox(eyes=[MultiPolygon([Point(0, 0).buffer(8), Point(12, 0).buffer(0.9)])]))):
            with self.subTest(name=name):
                self.assertIs(with_fewer_thread_changes(shapes, PULL), shapes)

    def test_thick_lashes_stay(self) -> None:
        after = with_fewer_thread_changes(fox(eyes=lashes(2)), PULL)
        self.assertEqual([part.color for part in after], [ORANGE, BLACK, BLACK, BLACK])
        for lash, eye in zip(lashes(2), after[1:]):
            self.assertAlmostEqual(eye.geometry.bounds[1], lash.bounds[1] + THREAD_MM + PULL, delta=0.01)

    def test_small_picture_on_the_other_color(self) -> None:
        # a white spot in the eye stays on top of it, and the face doesn't grow below the spot
        spot = shape(WHITE, box(-13, -1.5, -11, 1))
        before = [*fox()[:2], spot, *fox()[2:]]
        after = with_fewer_thread_changes(before, PULL)
        self.assertLess(visible(before)[WHITE].symmetric_difference(visible(after)[WHITE]).area, 0.1)

    def test_no_gap_beside_a_third_area(self) -> None:
        # a white cheek lies on the eye and on the face, and both reach a little below it
        eye, cheek = EYES[0], box(-20, -5, -4, 5)
        hidden = cheek.buffer(-BELOW_MM)
        before = [shape(BLACK, eye.buffer(BELOW_MM).difference(hidden)), shape(ORANGE, FACE.difference(eye).difference(hidden)),
                  shape(WHITE, cheek), shape(BLACK, EDGE, "satin")]
        after = with_fewer_thread_changes(before, PULL)
        self.assertEqual([part.color for part in after], [ORANGE, BLACK, BLACK, WHITE])
        # the fabric pulls every area together
        gaps = [FACE.difference(shapely.union_all([part.geometry.buffer(-0.25) for part in shapes])).buffer(-0.01).area for shapes in (before, after)]
        self.assertLess(gaps[1], gaps[0] + 0.02)

    def test_below(self) -> None:
        self.assertEqual(shapes_below([box(0, 0, 10, 10), box(5, 5, 20, 20), box(20.3, 0, 30, 10), box(50, 0, 60, 10)]), [set(), {0}, {1}, set()])

    def test_stitching_order(self) -> None:
        engine = Engine(lambda file: file, lambda item, fabric: Artwork(64, 64, fox()))
        stitched = engine.stitch(Project(items=[Item(type="picture", file="fox.png", width=64)]))
        self.assertEqual(count_thread_changes(stitched.units), 1)
