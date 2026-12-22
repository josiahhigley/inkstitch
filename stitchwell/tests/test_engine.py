import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from unittest import TestCase

import numpy as np
import pystitch
from shapely.geometry import box

from stitchwell.artwork import Artwork, ArtShape
from stitchwell.designs import _pec_colors
from stitchwell.engine import Engine
from stitchwell.machine import APPLIQUE_ENTRIES, assign_machine_threads, block_threads, file_name, machine_threads, rgb
from stitchwell.model import Item, Project
from stitchwell.service import Service

from .appliques import circle, satin_circle, steps_bytes


def write_design(path: str, blocks: List, size: int = 100, stop: bool = False) -> None:
    """Every block is (color, x) and becomes a small square."""
    pattern = pystitch.EmbPattern()
    for index, (color, x) in enumerate(blocks):
        if index:
            if stop and color == blocks[index - 1][0]:
                pattern.add_command(pystitch.STOP)
            else:
                pattern.color_change()
        if not (stop and index and color == blocks[index - 1][0]):
            pattern.add_thread({"color": color})
        for y in range(0, size + 1, 5):
            pattern.add_stitch_absolute(pystitch.STITCH, x + (size if y % 10 else 0), y)
    pattern.end()
    pystitch.write(pattern, path, {"version": 6})


class EngineTest(TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name
        self.service = Service(self.directory)

    def design(self, name: str, *args, **kwargs) -> Item:
        write_design(os.path.join(self.directory, name), *args, **kwargs)
        return Item(type="design", file=name, name=name)

    def applique(self, name: str, steps: List[Tuple[str, List[np.ndarray]]], indexes: Sequence[int] = ()) -> Item:
        Path(self.directory, name).write_bytes(steps_bytes(steps, indexes))
        return Item(type="design", file=name, name=name)

    def colors(self, project: Project) -> List[str]:
        return [block["color"] for block in self.service.preview(project)["blocks"]]

    def test_same_colors_of_designs_are_stitched_together(self) -> None:
        first = self.design("a.pes", [("#ff0000", 0), ("#00ff00", 200)])
        second = self.design("b.pes", [("#ff0000", 0), ("#00ff00", 200)])
        first.y, second.y = -40, 40
        self.assertEqual(self.colors(Project(items=[first, second])), ["#ff0000", "#00ff00"])
        self.assertEqual(self.colors(Project(items=[first, second], sort_colors=False)), ["#ff0000", "#00ff00"] * 2)

    def test_what_lies_on_top_stays_on_top(self) -> None:
        # red below green below red
        first = self.design("a.pes", [("#ff0000", 0), ("#00ff00", 50)])
        second = self.design("b.pes", [("#ff0000", 0)])
        self.assertEqual(self.colors(Project(items=[first, second])), ["#ff0000", "#00ff00", "#ff0000"])

    def test_no_thread_change_for_what_only_seems_to_be_below(self) -> None:
        # The second red is on top of green, but the first one doesn't touch green: start with green
        first = self.design("a.pes", [("#ff0000", 0), ("#00ff00", 200)])
        second = self.design("b.pes", [("#ff0000", 0)])
        second.x = 10
        self.assertEqual(self.colors(Project(items=[first, second])), ["#00ff00", "#ff0000"])

    def test_similar_reds_of_two_designs_share_a_thread(self) -> None:
        items = [self.design("a.pes", [("#ed171f", 0)]), self.design("b.pes", [("#e8181f", 0)])]
        items[0].x = 30
        self.assertEqual(len(self.colors(Project(items=items))), 1)
        self.assertEqual(len(self.colors(Project(items=items, share_threads="exact"))), 2)

    def test_applique_stops_stay(self) -> None:
        item = self.design("a.pes", [("#ff0000", 0), ("#ff0000", 0), ("#0000ff", 0)], stop=True)
        blocks = self.service.preview(Project(items=[item]))["blocks"]
        self.assertEqual([(block["color"], block["stop"]) for block in blocks], [("#ff0000", True), ("#ff0000", False), ("#0000ff", False)])

        path = os.path.join(self.directory, "out.pes")
        self.service.write(Project(items=[item]), path)
        pattern = pystitch.read(path)
        self.assertEqual(pattern.count_color_changes() + pattern.count_stitch_commands(pystitch.STOP), 2)

    def test_name_inside_of_an_applique_is_stitched_after_it(self) -> None:
        # The placement line only touches the edge.  A name inside of it must not end up below the piece of fabric.
        pattern = pystitch.EmbPattern()
        pattern.add_thread({"color": "#ff0000"})
        square = [(0, 0), (800, 0), (800, 800), (0, 800), (0, 0)]
        for step in range(2):
            if step:
                pattern.add_command(pystitch.STOP)
            for (x, y), (next_x, next_y) in zip(square, square[1:]):
                for part in range(20):
                    pattern.add_stitch_absolute(pystitch.STITCH, x + (next_x - x) * part / 20, y + (next_y - y) * part / 20)
        pattern.end()
        pystitch.write(pattern, os.path.join(self.directory, "applique.pes"), {"version": 6})
        applique = Item(type="design", file="applique.pes")
        # below the applique in blue, inside of it in blue too
        other = self.design("b.pes", [("#0000ff", 0)])
        other.y = -70
        name = self.design("c.pes", [("#0000ff", 0)])
        blocks = self.service.preview(Project(items=[other, applique, name]))["blocks"]
        order = [run["item"] for block in blocks for run in block["runs"]]
        self.assertGreater(order.index(name.id), max(index for index, item in enumerate(order) if item == applique.id))

    def test_applique_with_a_color_for_each_step(self) -> None:
        # The eyes have the thread of the placement line, but they belong on top of the piece of fabric
        bear = self.applique("bear.pes", [("#000000", [circle(35)]), ("#0a55a3", [circle(35)]), ("#f64a8a", [satin_circle(35)]),
                                          ("#000000", [satin_circle(3, -12, -8), satin_circle(3, 12, -8)])])
        self.assertEqual(self.colors(Project(items=[bear])), ["#000000", "#0a55a3", "#f64a8a", "#000000"])

        name = Item(type="text", settings={"text": "Leo", "font": "venezia", "height": 15})
        for items in ([bear, name], [name, bear]):
            for sort_colors in (True, False):
                with self.subTest(first=items[0].type, sort_colors=sort_colors):
                    blocks = self.service.preview(Project(items=items, sort_colors=sort_colors))["blocks"]
                    self.assertEqual([{run["item"] for run in block["runs"]} for block in blocks], [{bear.id}] * 3 + [{bear.id, name.id}])

    def test_steps_of_an_applique_with_the_same_thread(self) -> None:
        # The machine still has to stop, so the fabric can be laid down and cut
        steps = [("#000000", [circle(35)]), ("#0a55a3", [circle(35)]), ("#f64a8a", [satin_circle(35)])]
        bear = self.applique("bear.pes", steps)
        red: Dict[str, Optional[str]] = {color: "#ff0000" for color, _runs in steps}
        name = Item(type="text", settings={"text": "Leo", "font": "venezia", "height": 15}, y=60, colors={"#000000": "#ff0000"})
        for colors, stops in ((red, [True, True, False]), ({"#0a55a3": "#f64a8a"}, [False, True, False])):
            bear.colors = dict(colors)
            blocks = self.service.preview(Project(items=[bear]))["blocks"]
            self.assertEqual([block["stop"] for block in blocks], stops)
            path = os.path.join(self.directory, "out.pes")
            self.service.write(Project(items=[bear]), path)
            pattern = pystitch.read(path)
            self.assertEqual(pattern.count_color_changes() + pattern.count_stitch_commands(pystitch.STOP), 2)
        bear.colors = red
        self.assertEqual(len(self.service.preview(Project(items=[bear, name]))["blocks"]), 3)

    def test_no_stop_if_the_thread_changes_anyway(self) -> None:
        bear = self.applique("bear.pes", [("#000000", [circle(35)]), ("#0a55a3", [circle(35)])])
        name = Item(type="text", settings={"text": "Leo", "font": "venezia", "height": 15}, y=60)
        self.assertEqual(self.colors(Project(items=[bear, name])), ["#000000", "#0a55a3"])

    def test_steps_of_brothers_software_keep_their_names(self) -> None:
        bear = self.applique("bear.pes", [("#ff9900", [circle(35)]), ("#fff08d", [circle(35)]), ("#ffc8c8", [satin_circle(35)]),
                                          ("#000000", [satin_circle(3)])], [62, 63, 64, 20])
        # has the color of the first step
        flower = self.design("flower.pes", [("#ff9900", 0)])
        flower.y = 60
        project = Project(items=[flower, bear])
        path = os.path.join(self.directory, "out.pes")

        def written() -> List[int]:
            self.service.write(project, path)
            return list(_pec_colors(Path(path).read_bytes()) or [])
        blocks = self.service.result(project).blocks
        entries = [block.applique for block in blocks]
        self.assertEqual([entry for entry in entries if entry], [62, 63, 64])
        self.assertEqual([thread.name for thread in block_threads(blocks) if thread.index in APPLIQUE_ENTRIES], list(APPLIQUE_ENTRIES.values()))
        self.assertEqual([index for index in written() if index in APPLIQUE_ENTRIES], [62, 63, 64])
        self.assertEqual(len(written()), 5)
        # a thread which is chosen for a step is a normal thread
        bear.colors = {"#ff9900": "#ed171f"}
        self.assertEqual([index for index in written() if index in APPLIQUE_ENTRIES], [63, 64])

    def test_frame_has_the_thread_of_the_letters(self) -> None:
        item = Item(type="text", settings={"text": "ESM", "font": "venezia", "height": 20, "monogram": "classic", "frame": "circle"})
        project = Project(items=[item])
        for color in ("#000000", "#ff0000", "#00ff00"):
            item.colors = {"#000000": color}
            self.assertEqual(self.colors(project), [color])

    def test_file_has_the_size_and_colors_of_the_preview(self) -> None:
        item = self.design("a.pes", [("#ffc8c8", 0), ("#f3930a", 200)])
        item.x, item.y, item.rotation = 12, -7, 90
        text = Item(type="text", settings={"text": "Emma", "font": "geneva_simple", "height": 12}, y=40)
        project = Project(items=[item, text])
        preview = self.service.preview(project)
        path = os.path.join(self.directory, "out.pes")
        self.service.write(project, path)
        pattern = pystitch.read(path)
        left, top, right, bottom = pattern.bounds()
        self.assertAlmostEqual((right - left) / 10, preview["stats"]["width"], delta=0.3)
        self.assertAlmostEqual((bottom - top) / 10, preview["stats"]["height"], delta=0.3)
        self.assertEqual([thread.hex_color() for thread in pattern.threadlist], [block["color"] for block in preview["blocks"]])

    def test_moving_needs_no_new_stitches(self) -> None:
        calls = []

        def digitize(item, fabric):
            calls.append(item)
            area = box(-10, -10, 10, 10)
            return Artwork(20, 20, [ArtShape("#ff0000", "M -10,-10 H 10 V 10 H -10 Z", "fill", area)])

        engine = Engine(lambda file: file, digitize)
        item = Item(type="picture", file="a.png", width=20)
        first = engine.stitch(Project(items=[item]))
        item.x = 25
        item.colors = {"#ff0000": "#0000ff"}
        second = engine.stitch(Project(items=[item]))
        self.assertEqual(len(calls), 1)
        assert first.plan and second.plan
        self.assertAlmostEqual(second.plan.bounding_box[0] - first.plan.bounding_box[0], 25 * 96 / 25.4, places=3)
        self.assertEqual(second.plan.color_blocks[0].color.to_hex_str().lower(), "#0000ff")

    def test_a_shape_can_have_looser_rows(self) -> None:
        """Photos ask for them, so the fabric stays soft."""
        def stitches(params: Dict[str, str], angles: Dict[str, float]) -> List[Tuple[float, float]]:
            shape = ArtShape("#ff0000", "M -10,-10 H 10 V 10 H -10 Z", "fill", box(-10, -10, 10, 10), params=params)
            item = Item(type="picture", file="a.png", width=20, settings={"angles": angles})
            plan = Engine(lambda file: file, lambda item, fabric: Artwork(20, 20, [shape])).stitch(Project(items=[item])).plan
            assert plan
            return [(stitch.x, stitch.y) for block in plan.color_blocks for stitch in block]

        usual = stitches({"angle": "0"}, {})
        loose = stitches({"angle": "0", "row_spacing_mm": "0.4", "fill_underlay_row_spacing_mm": "4"}, {})
        self.assertLess(len(loose), 0.7 * len(usual))
        # the angle she has chosen still counts
        self.assertEqual(stitches({"angle": "0"}, {"#ff0000": 90}), stitches({"angle": "90"}, {}))

    def test_colors_which_are_switched_off_are_not_stitched(self) -> None:
        item = self.design("a.pes", [("#ff0000", 0), ("#00ff00", 200)])
        item.colors = {"#ff0000": None}
        self.assertEqual(self.colors(Project(items=[item])), ["#00ff00"])

    def test_broken_item_does_not_stop_the_others(self) -> None:
        with open(os.path.join(self.directory, "broken.pes"), "wb") as broken:
            broken.write(b"this is not a design")
        good = self.design("a.pes", [("#ff0000", 0)])
        result = self.service.preview(Project(items=[Item(type="design", file="broken.pes"), good]))
        self.assertEqual(len(result["blocks"]), 1)
        self.assertEqual(result["checks"][0]["level"], "error")

    def test_problems_come_with_a_fix(self) -> None:
        item = self.design("a.pes", [("#ff0000", 0)], size=1600)
        result = self.service.preview(Project(items=[item]))
        check = next(check for check in result["checks"] if check["id"] == "too-large")
        for change in check["fix"]["changes"]:
            setattr(item, change["key"], change["value"])
        result = self.service.preview(Project(items=[item]))
        self.assertFalse([check for check in result["checks"] if check["id"] in ("too-large", "outside")])


class MachineTest(TestCase):
    def test_every_machine_thread_is_its_own_match(self) -> None:
        for thread in machine_threads():
            self.assertEqual(assign_machine_threads([thread.rgb])[thread.rgb].index, thread.index, thread.name)

    def test_no_color_becomes_an_applique_step(self) -> None:
        colors = [(red, green, blue) for red in range(0, 256, 51) for green in range(0, 256, 51) for blue in range(0, 256, 51)]
        colors += [(243, 147, 10), (255, 200, 200), (255, 240, 141), (255, 153, 0)]
        for color in colors:
            self.assertNotIn(assign_machine_threads([color])[color].index, APPLIQUE_ENTRIES)

    def names(self, *colors: str) -> List[str]:
        threads = assign_machine_threads([rgb(color) for color in colors])
        return [threads[rgb(color)].name for color in colors]

    def test_different_colors_have_different_names(self) -> None:
        self.assertEqual(self.names("#ed171f", "#ff0000"), ["Red", "Vermilion"])
        self.assertEqual(self.names("#459846", "#41a53f"), ["Moss Green", "Leaf Green"])

    def test_no_color_has_a_wrong_name(self) -> None:
        # There is only one white, so both have its name.  Nobody would look for warm gray.
        self.assertEqual(self.names("#f0f0f0", "#ffffff", "#fdfdfd"), ["White"] * 3)
        self.assertEqual(self.names("#000000", "#010101", "#020202"), ["Black"] * 3)
        self.assertEqual(self.names("#ed171f", "#ff0000", "#cc0000"), ["Red", "Vermilion", "Red"])

    def test_file_names(self) -> None:
        for name, expected in {"Emma's gift #2": "Emmas-gift-2", "Zoë & Max": "Zoe-Max", "  ": "Design", "日本": "Design",
                               "a" * 60: "a" * 24}.items():
            self.assertEqual(file_name(name), expected)
