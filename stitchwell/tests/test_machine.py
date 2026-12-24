# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import os
import struct
from pathlib import Path
from typing import List, NamedTuple, Tuple

import numpy as np
import pystitch

from stitchwell.machine import (HOOP_MM, MAX_STITCH_UNITS, MachineBlock, MachineRun, assign_machine_threads, bounds, machine_threads, pes_bytes, rgb,
                                turned, write_pes)
from stitchwell.model import Item, Project
from stitchwell.service import Service

from .appliques import circle, satin_circle, steps_bytes
from .helpers import FolderTest, design_bytes


class Pec(NamedTuple):
    label: str
    colors: List[int]
    # "stitch", "jump", "trim" or "color" and the position in tenths of a millimeter
    commands: List[Tuple[str, int, int]]
    size: Tuple[int, int]
    icons: int


def read_pec(content: bytes) -> Pec:
    """What the machine reads, written after the description of the format and independent of pystitch."""
    start = struct.unpack_from("<I", content, 8)[0]
    assert content[start:start + 3] == b"LA:"
    label = content[start + 3:start + 19].decode().rstrip()
    count = content[start + 48] + 1
    colors = list(content[start + 49:start + 49 + count])
    section = start + 512
    length = int.from_bytes(content[section + 2:section + 5], "little")
    width, height = struct.unpack_from("<HH", content, section + 8)
    data = content[section + 16:section + length]
    assert data[-1] == 0xff
    commands = []
    position, x, y = 0, 0, 0
    while data[position] != 0xff:
        if data[position:position + 2] == b"\xfe\xb0":
            commands.append(("color", x, y))
            position += 3
            continue
        kind = "stitch"
        delta = []
        for _axis in range(2):
            value = data[position]
            if value & 0x80:
                kind = {0x10: "jump", 0x20: "trim"}.get(value & 0x30, kind)
                value = (value & 0x0f) << 8 | data[position + 1]
                delta.append(value - 0x1000 if value & 0x800 else value)
                position += 2
            else:
                delta.append(value - 0x80 if value & 0x40 else value)
                position += 1
        x, y = x + delta[0], y + delta[1]
        commands.append((kind, x, y))
    assert position == len(data) - 1
    return Pec(label, colors, commands, (width, height), len(content[section + length:]))


def block(color: str, *runs, stop: bool = False) -> MachineBlock:
    return MachineBlock(color, [MachineRun(np.array(run), [""] * len(run)) for run in runs], stop)


class FileTest(FolderTest):
    def test_commands_like_brothers_software(self) -> None:
        blocks = [block("#ed171f", [(0, 0), (20, 0), (40, 10)], [(200, 100), (210, 130)]), block("#0a55a3", [(-300, 5), (-200, 5)], stop=True),
                  block("#0a55a3", [(0, 0), (100, 100)])]
        pec = read_pec(pes_bytes(blocks, "Emma's bib"))
        self.assertEqual(pec.label, "Emmas-bib")
        self.assertEqual(pec.colors, [5, 2, 2])
        self.assertEqual([kind for kind, _x, _y in pec.commands],
                         ["jump", "stitch", "stitch", "stitch", "trim", "stitch", "stitch", "color", "jump", "stitch", "stitch",
                          "color", "jump", "stitch", "stitch"])
        # the origin is the top left corner of the design
        self.assertEqual([(x - 300, y) for kind, x, y in pec.commands if kind == "stitch"],
                         [(0, 0), (20, 0), (40, 10), (200, 100), (210, 130), (-300, 5), (-200, 5), (0, 0), (100, 100)])
        self.assertEqual(pec.size, (510, 130))
        # one small picture of everything and one for each step, 48 × 38 pixels
        self.assertGreaterEqual(pec.icons, 4 * 6 * 38)

    def test_all_distances(self) -> None:
        points = [(0, 0)]
        for distance in range(1, MAX_STITCH_UNITS + 1):
            points += [(distance, -distance // 2), (0, 0), (-distance, distance // 3), (0, 0)]
        commands = read_pec(pes_bytes([block("#000000", points, [(1200, 1700), (1210, 1700)])])).commands
        left, top, _right, _bottom = bounds([block("#000000", points)])
        self.assertEqual([(x + left, y + top) for kind, x, y in commands if kind == "stitch"], points + [(1200, 1700), (1210, 1700)])

    def test_hoop_and_exact_colors(self) -> None:
        content = pes_bytes([block("#ffc8c8", [(0, 0), (20, 0)]), block("#123456", [(0, 0), (20, 0)])], "Zoë")
        self.assertEqual(content[:8], b"#PES0060")
        name_length = content[16]
        self.assertEqual(struct.unpack_from("<HH", content, 12 + 4 + 1 + name_length + 4 + 4), HOOP_MM)
        path = self.folder / "a.pes"
        path.write_bytes(content)
        pattern = pystitch.read(str(path))
        self.assertEqual([thread.hex_color() for thread in pattern.threadlist], ["#ffc8c8", "#123456"])

    def test_steps_of_an_applique(self) -> None:
        line = [(0, 0), (20, 0)]
        blocks = [MachineBlock("#ff9900", block("", line).runs, applique=62), MachineBlock("#fff08d", block("", line).runs, applique=63),
                  block("#ff9900", line)]
        self.assertEqual(read_pec(pes_bytes(blocks)).colors, [62, 63, 52])
        self.assertEqual([result.applique for result in turned(blocks)], [62, 63, 0])

    def test_turned(self) -> None:
        [result] = turned([block("#000000", [(0, -10), (30, 0)])])
        self.assertEqual(result.runs[0].points.tolist(), [[10, 0], [0, 30]])

    def test_thread_lengths(self) -> None:
        # 1000 stitches of 3.5 mm: the tables of thread makers say 5 to 6 m and 2.3 m
        stitches = block("#ed171f", [(index * 35, 0) for index in range(1000)])
        top, bobbin = stitches.thread_lengths
        self.assertTrue(5 < top < 6, top)
        self.assertTrue(2.2 < bobbin < 2.5, bobbin)
        self.assertAlmostEqual(stitches.minutes(650), 1000 / 650 / 0.8)

    def test_nothing_to_write(self) -> None:
        with self.assertRaises(ValueError):
            write_pes(str(self.folder / "a.pes"), [])

    def test_every_thread_keeps_its_name(self) -> None:
        threads = machine_threads()
        self.assertEqual(len(threads), 61)
        self.assertEqual(len({thread.number for thread in threads}), 61)
        blocks = [block(thread.color, [(0, 0), (20, 0)]) for thread in threads]
        self.assertEqual(read_pec(pes_bytes(blocks)).colors, [thread.index for thread in threads])
        self.assertEqual({thread.name: thread.number for thread in threads}["Red"], "800")


class PlanTest(FolderTest):
    def setUp(self) -> None:
        super().setUp()
        self.service = Service(str(self.folder))

    def blocks(self, points: List[Tuple[float, float]], **values) -> List[MachineBlock]:
        pattern = pystitch.EmbPattern()
        pattern.add_thread({"color": "#ed171f"})
        for x, y in points:
            pattern.add_stitch_absolute(pystitch.STITCH, x * 10, y * 10)
        pattern.end()
        pystitch.write(pattern, str(self.folder / "a.pes"))
        return self.service.result(Project(items=[Item(id="a", type="design", file="a.pes", **values)])).blocks

    def test_long_stitches_are_split(self) -> None:
        [result] = self.blocks([(0, 0), (30, 0), (30, 5), (0, 5)])
        steps = np.hypot(*np.diff(np.concatenate([run.points for run in result.runs]), axis=0).T)
        self.assertLessEqual(steps.max(), MAX_STITCH_UNITS)

    def test_step_which_starts_where_the_last_one_ends(self) -> None:
        line = circle(30)
        (self.folder / "tag.pes").write_bytes(steps_bytes([("#ffffff", [line]), ("#ffffff", [line]), ("#ffffff", [satin_circle(30)])]))
        blocks = self.service.result(Project(items=[Item(type="design", file="tag.pes")])).blocks
        self.assertEqual([len(run.points) for block in blocks[:2] for run in block.runs], [len(line)] * 2)
        for block in blocks[:2]:
            np.testing.assert_allclose(block.runs[0].points[0], block.runs[0].points[-1], atol=1)

    def test_tiny_stitches_are_left_out(self) -> None:
        points = [(index * 2.0, 0.0) for index in range(12)] + [(24 + index * 0.1, 1.0) for index in range(20)]
        points += [(30 + index * 2.0, 0.0) for index in range(12)]
        [result] = self.blocks(points)
        steps = np.hypot(*np.diff(result.runs[0].points, axis=0).T)
        self.assertGreaterEqual(steps[8:-8].min(), 3)
        self.assertLess(result.stitches, len(points) + 10)

    def test_preview_and_file_are_the_same(self) -> None:
        (self.folder / "b.pes").write_bytes(design_bytes(60, 40, ["#ed171f", "#0a55a3"]))
        items = [Item(id="b", type="design", file="b.pes", x=10, y=-20, rotation=30),
                 Item(id="t", type="text", y=50, settings={"text": "Emma", "height": 12})]
        project = Project(items=items)
        preview = self.service.preview(project)
        path = os.path.join(self.folder, "out.pes")
        self.service.write(project, path)
        pec = read_pec(Path(path).read_bytes())
        left, top = preview["stats"]["bounds"][:2]
        written = [(x / 10 + left, y / 10 + top) for kind, x, y in pec.commands if kind == "stitch"]
        shown: List[Tuple[float, float]] = []
        for shown_block in preview["blocks"]:
            for run in shown_block["runs"]:
                points = list(zip(run["points"][::2], run["points"][1::2]))
                # a run which follows another one without a cut starts at its end
                shown += points[1:] if shown and np.hypot(*np.subtract(shown[-1], points[0])) < 1e-6 else points
        self.assertEqual(preview["stats"]["stitches"], len(written))
        self.assertLessEqual(abs(len(shown) - len(written)), 2)
        self.assertLess(np.abs(np.array(written[:500]) - np.array(shown[:500])).max(), 0.06)
        self.assertEqual(pec.colors, [assign_machine_threads([rgb(entry["color"]) for entry in preview["blocks"]])[rgb(entry["color"])].index
                                      for entry in preview["blocks"]])
