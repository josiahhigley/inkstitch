import os
import tempfile
from typing import List
from unittest import TestCase

import pystitch
from shapely.geometry import box

from stitchwell.artwork import Artwork, ArtShape
from stitchwell.engine import Engine
from stitchwell.machine import APPLIQUE_ENTRIES, assign_machine_threads, file_name, machine_threads
from stitchwell.model import Item, Project
from stitchwell.service import Service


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

    def test_different_colors_have_different_names(self) -> None:
        colors = [(0, 0, 0), (1, 1, 1), (2, 2, 2)]
        self.assertEqual(len({thread.index for thread in assign_machine_threads(colors).values()}), 3)

    def test_file_names(self) -> None:
        for name, expected in {"Emma's gift #2": "Emmas-gift-2", "Zoë & Max": "Zoe-Max", "  ": "Design", "日本": "Design",
                               "a" * 60: "a" * 24}.items():
            self.assertEqual(file_name(name), expected)
