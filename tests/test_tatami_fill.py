# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from unittest import TestCase

import networkx
from shapely.geometry import MultiPoint, Polygon

from lib.stitch_plan.stitch import Stitch
from lib.stitches.tatami_fill import (nearest_node, project,
                                      tag_nodes_with_outline_and_projection,
                                      which_outline)
from lib.utils.clamp_path import clamp_path_to_polygon, prepare_polygon
from lib.utils.geometry import Point

SHAPE = Polygon([(0, 0), (100, 0), (100, 80), (0, 80)], [[(30, 20), (30, 60), (70, 60), (70, 20)]])


class TatamiFillTest(TestCase):
    def test_nodes_know_their_outline(self) -> None:
        nodes = [(0.0, 0.0), (10.0, 0.0), (100.0, 33.0), (30.0, 25.0), (50.0, 60.0), (15.0, 40.0)]
        graph: networkx.MultiGraph = networkx.MultiGraph()
        tag_nodes_with_outline_and_projection(graph, SHAPE, nodes)
        self.assertEqual(list(graph.nodes), nodes)
        for node, data in graph.nodes(data=True):
            outline = which_outline(SHAPE, node)
            self.assertEqual(data, {"outline": outline, "projection": project(SHAPE, node, outline)})
        tag_nodes_with_outline_and_projection(graph, SHAPE, [])

    def test_nearest_node(self) -> None:
        # the first one if there are several
        self.assertEqual(nearest_node([(9.0, 9.0), (2.0, 0.0), (0.0, 2.0)], (0, 0)), (2.0, 0.0))

    def test_path_goes_around_the_hole(self) -> None:
        path = [Point(10, 40), Point(90, 42)]
        clamped = clamp_path_to_polygon(path, SHAPE)
        self.assertGreater(len(clamped), 4)
        self.assertTrue(SHAPE.buffer(0.02).contains(MultiPoint([point.as_tuple() for point in clamped])))
        prepared = prepare_polygon(SHAPE)
        for _again in range(2):
            self.assertEqual(clamp_path_to_polygon(path, SHAPE, prepared_polygon=prepared), clamped)


class StitchTest(TestCase):
    def test_copy_of_a_stitch(self) -> None:
        stitch = Stitch(1, 2, color="red", trim=True, min_stitch_length=0.3, tags=["fill_row"])
        copy = Stitch(stitch, jump=True, color="blue", tags=("start",))
        self.assertEqual((copy.x, copy.y, copy.color, copy.min_stitch_length), (1, 2, "blue", 0.3))
        self.assertEqual((copy.jump, copy.trim, copy.stop), (True, True, False))
        self.assertEqual(copy.tags, {"fill_row", "start"})
        self.assertEqual(stitch.tags, {"fill_row"})
