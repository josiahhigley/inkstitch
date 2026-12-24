# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import time
from typing import List, Sequence, Tuple
from unittest import mock

import numpy as np
import pystitch
import shapely

from stitchwell.designs import Design, DesignError, StitchMap, load_design, readable_extensions

from .appliques import circle, satin_circle, steps_bytes
from .helpers import FolderTest, design_bytes


class DesignsTest(FolderTest):
    def load(self, name: str, content: bytes) -> Design:
        path = self.folder / name
        path.write_bytes(content)
        return load_design(str(path))

    def write(self, name: str, commands: Sequence[Tuple[int, float, float]], colors: List[str]) -> Design:
        pattern = pystitch.EmbPattern()
        for color in colors:
            pattern.add_thread({"color": color})
        for command, x, y in commands:
            pattern.add_stitch_absolute(command, x, y)
        pattern.end()
        pystitch.write(pattern, str(self.folder / name))
        return load_design(str(self.folder / name))

    def test_all_versions_of_pes(self) -> None:
        content = design_bytes(60, 40, ["#ed171f", "#0a55a3"])
        for version in ("0001", "0020", "0022", "0030", "0040", "0050", "0055", "0056", "0060", "0070", "0080", "0090", "0100", "0110", "0120"):
            with self.subTest(version=version):
                design = self.load(f"{version}.pes", content[:4] + version.encode() + content[8:])
                self.assertEqual((round(design.width), round(design.height), len(design.blocks)), (60, 40, 2))
                self.assertEqual(design.colors, ["#ed171f", "#0a55a3"])

    def test_pec_and_wrong_extension(self) -> None:
        pec = design_bytes(60, 40, ["#ed171f", "#0a55a3"], "pec")
        self.assertEqual(self.load("a.pec", pec).colors, ["#ed171f", "#0a55a3"])
        self.assertEqual(self.load("a.dst", design_bytes(60, 40)).colors, ["#ed171f"])

    def test_list_of_different_threads(self) -> None:
        # Brother's software writes every thread once, in any order
        content = design_bytes(60, 40, ["#000000", "#f64a8a", "#000000", "#66ba49"])
        chart = [((100, 190, 70), "Leaf"), ((0, 0, 0), ""), ((250, 80, 140), "")]
        with mock.patch("stitchwell.designs._pes_chart", return_value=chart):
            design = self.load("a.pes", content)
        self.assertEqual([block.color for block in design.blocks], ["#000000", "#fa508c", "#000000", "#64be46"])
        self.assertEqual(design.blocks[3].name, "Leaf")

    def test_list_of_exact_colors_for_each_step(self) -> None:
        content = design_bytes(60, 40, ["#ed171f", "#0a55a3", "#ed171f"])
        chart = [((220, 30, 40), ""), ((20, 80, 160), ""), ((200, 20, 30), "")]
        with mock.patch("stitchwell.designs._pes_chart", return_value=chart):
            self.assertEqual([block.color for block in self.load("a.pes", content).blocks], ["#dc1e28", "#1450a0", "#c8141e"])

    def test_list_which_is_nonsense(self) -> None:
        with mock.patch("stitchwell.designs._pes_chart", return_value=[((1, 2, 3), "")]):
            self.assertEqual(self.load("a.pes", design_bytes(60, 40, ["#ffff00", "#f0f0f0"])).colors, ["#ffff00", "#f0f0f0"])

    def test_two_blocks_of_a_color_are_a_stop(self) -> None:
        design = self.load("a.pes", design_bytes(60, 40, ["#ed171f", "#ed171f", "#0a55a3"]))
        self.assertEqual([block.stop for block in design.blocks], [True, False, False])

    def test_applique(self) -> None:
        heart = np.array([(16 * np.sin(t) ** 3, -13 * np.cos(t) + 5 * np.cos(2 * t) + 2 * np.cos(3 * t)) for t in np.linspace(0, 2 * np.pi, 80)]) * 2
        fill = np.array([(x if y % 2 else 20 - x, y * 0.4) for y in range(50) for x in range(0, 21, 4)], dtype=float) - 10
        square = np.array([(-10, -10), (10, -10), (10, 10), (-10, 10), (-10, -10)], dtype=float)
        leaves = [fill * 0.3 + center for center in circle(30, stitch=8)]
        for name, applique, *steps in (
                ("placement, tack-down, satin", True, [circle(35)], [circle(34)], [satin_circle(35, width=4)]),
                ("piece which is cut before", True, [circle(35)], [satin_circle(35, width=4)]),
                ("double line", True, [np.concatenate([heart, heart[::-1]])], [heart * 0.97]),
                ("seam at the end", True, [heart], [fill], [heart]),
                ("half a line", True, [heart[:40]], [heart[:40]]),
                ("area and outline", False, [fill], [square]),
                ("rings beside each other", False, [satin_circle(20)], [satin_circle(24)]),
                ("lines beside each other", False, [circle(20)], [circle(24)]),
                ("wreath", False, [circle(30)], leaves)):
            with self.subTest(name=name):
                content = steps_bytes([(color, runs) for color, runs in zip(("#000000", "#0a55a3", "#f64a8a"), steps)])
                self.assertEqual(self.load("a.pes", content).applique, applique)
        self.assertTrue(self.load("a.pes", design_bytes(60, 40, ["#ed171f", "#ed171f"])).applique)

    def test_applique_steps_of_brother(self) -> None:
        steps = [("#ff9900", [circle(35)]), ("#fff08d", [circle(35)]), ("#ffc8c8", [satin_circle(35)]), ("#000000", [satin_circle(3)])]
        design = self.load("a.pes", steps_bytes(steps, [62, 63, 64, 20]))
        self.assertEqual([block.applique for block in design.blocks], [62, 63, 64, 0])
        self.assertEqual([block.name for block in design.blocks[:3]], ["Applique material", "Applique position", "Applique"])
        # Other software uses these entries for normal colors.  This isn't an applique ...
        flower = [("#ff9900", [satin_circle(20)]), ("#ffc8c8", [satin_circle(5)])]
        self.assertEqual([block.applique for block in self.load("a.pes", steps_bytes(flower, [62, 64])).blocks], [0, 0])
        # ... and in this one orange is a normal color
        steps = [("#000000", [circle(35)]), ("#0a55a3", [circle(35)]), ("#ff9900", [satin_circle(35)])]
        self.assertEqual([block.applique for block in self.load("a.pes", steps_bytes(steps, [20, 2, 62])).blocks], [0, 0, 0])

    def test_many_stitches_on_top_of_each_other(self) -> None:
        # buffer() of shapely needs gigabytes for the first one with only 400 stitches
        count = 20000
        turn = np.linspace(0, 26 * np.pi, count)
        spiral = np.stack([turn * np.cos(turn), turn * np.sin(turn)], axis=1)
        nest = np.concatenate([np.stack([np.arange(count) % 2, np.zeros(count)], axis=1), [(20, 0)]])
        spot = np.concatenate([np.random.default_rng(1).normal(0, 0.1, (count, 2)), [(20, 0)]])
        for name, applique, *steps in (("nest", False, nest[-400:], nest[-400:] + (0, 5)), ("two nests", False, nest, nest),
                                       ("spot", False, spot, spot), ("spiral", True, spiral, spiral)):
            with self.subTest(name=name):
                content = steps_bytes([("#000000", [steps[0]]), ("#0a55a3", [steps[1]])])
                start = time.monotonic()
                design = self.load("a.pes", content)
                self.assertTrue(all(block.area.is_valid and block.area.area > 5 for block in design.blocks))
                self.assertLess(time.monotonic() - start, 3)
                self.assertEqual(design.applique, applique)

    def test_covered_area(self) -> None:
        square = np.array([(0, 0), (20, 0), (20, 10), (0, 10), (0, 0)], dtype=float)
        stitches = StitchMap([square, square[:2] + (0, 30)], 1.0)
        np.testing.assert_allclose(stitches.distances(np.array([(5, 0), (5, 0.6), (5, 30.7), (90, 90)])), [0, 0.6, 0.7, np.inf], atol=0.01)
        area = stitches.area(0.4)
        self.assertAlmostEqual(area.area, 60 * 0.8 + 20 * 0.8, delta=2)
        # the square has a hole
        self.assertEqual(sorted(shapely.get_num_interior_rings(shapely.get_parts(area)).tolist()), [0, 1])

    def test_no_colors(self) -> None:
        colors = [f"#{value:02x}0000" for value in range(10, 90)]
        design = self.load("a.dst", design_bytes(20, 10, colors, "dst"))
        self.assertFalse(design.has_colors)
        self.assertEqual(len(design.colors), 80)
        self.assertFalse(any(block.stop for block in design.blocks))

    def test_long_stitches_of_dst_files(self) -> None:
        # Machines for DST can only move 12.1 mm at once, so a stitch of 14 mm is a jump and a stitch
        stitches = [(pystitch.STITCH, x, y) for y in range(0, 100, 10) for x in ((0, 140) if y % 20 else (140, 0))]
        design = self.write("a.dst", stitches, ["#ed171f"])
        self.assertEqual(len(design.blocks[0].runs), 1)
        self.assertAlmostEqual(design.width, 14, delta=0.2)
        # but going to another place is not a stitch
        far = [(pystitch.STITCH, x, 0) for x in (0, 20, 40)] + [(pystitch.JUMP, 400, 0)] + [(pystitch.STITCH, x, 0) for x in (400, 420, 440)]
        self.assertEqual(len(self.write("b.dst", far, ["#ed171f"]).blocks[0].runs), 2)

    def test_no_stitches(self) -> None:
        content = bytearray(design_bytes(60, 40))
        pec = int.from_bytes(content[8:12], "little")
        content[pec + 48] = 255
        for name, data in (("a.pes", bytes(content)), ("b.pes", b"#PES0060"), ("c.pes", b"#PES0001" + bytes(3000)), ("d.dst", bytes(600)),
                           ("e.jef", bytes(50)), ("f.vp3", b"%vsm%" + bytes(100)), ("g.xyz", b"x")):
            with self.subTest(name=name):
                with self.assertRaises(DesignError) as raised:
                    self.load(name, data)
                self.assertRegex(str(raised.exception), r"^(This|There) .*\.$")

    def test_centered(self) -> None:
        design = self.load("a.pes", design_bytes(60, 40))
        points = np.concatenate([run.points for block in design.blocks for run in block.runs])
        self.assertLess(np.abs(points.min(axis=0) + points.max(axis=0)).max(), 1e-6)

    def test_extensions(self) -> None:
        extensions = readable_extensions()
        for extension in ("pes", "dst", "jef", "exp", "vp3", "hus", "xxx"):
            self.assertIn(extension, extensions)
        self.assertFalse({"csv", "json", "gcode", "plt"} & set(extensions))
