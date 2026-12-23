import os
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest import TestCase

import numpy as np
import pystitch
from shapely.geometry import box

from stitchwell.applique import BACK
from stitchwell.artwork import Artwork, ArtShape
from stitchwell.designs import _pec_colors
from stitchwell.engine import Engine
from stitchwell.machine import APPLIQUE_ENTRIES, assign_machine_threads, block_threads, file_name, machine_threads, rgb
from stitchwell.model import Item, Project
from stitchwell.service import Service

from .appliques import TAG, TAG_WITH_BATTING, circle, oval, satin_circle, steps_bytes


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

    def order(self, *items: Item, **settings: object) -> List[str]:
        """The names of what is stitched between the stops, the steps of tags have numbers"""
        names = {item.id: item.name for item in items}
        done: Dict[str, int] = {}
        result = []
        for block in self.service.preview(Project(items=list(items), **settings))["blocks"]:  # type: ignore[arg-type]
            owners = sorted({run["item"] for run in block["runs"]}, key=lambda item_id: names[item_id])
            done.update({owner: done.get(owner, 0) + 1 for owner in owners})
            result.append(" ".join(f"{names[owner]}{done[owner]}" if names[owner].startswith("tag") else names[owner] for owner in owners))
        return result

    def tag(self, name: str = "tag", steps: Sequence[Tuple[str, List[np.ndarray]]] = TAG, **item: object) -> Item:
        return replace(self.applique(f"tag{len(steps)}.pes", list(steps)), name=name, **item)  # type: ignore[arg-type]

    def assert_back_is_last(self, *items: Item, **settings: object) -> List[str]:
        """The machine stops between everything on the front and the step which holds the back, and this is where the hint is."""
        order = self.order(*items, **settings)
        hints = [block["hint"] for block in self.service.preview(Project(items=list(items), **settings))["blocks"]]  # type: ignore[arg-type]
        held = next(index for index, names in enumerate(order) if any(name in ("tag4", "tagA4") for name in names.split()))
        self.assertTrue(all(name.startswith("tag") for name in order[held].split()), order)
        self.assertTrue(all("tag" in names for names in order[held:]), order)
        self.assertEqual([index for index, hint in enumerate(hints) if BACK in hint], [held - 1], hints)
        return order

    def motif(self, radius: float = 6, colors: Sequence[str] = ("#c8a030",), **item: object) -> Item:
        steps = [(color, [satin_circle(radius - 3 * number)]) for number, color in enumerate(colors)]
        return replace(self.applique(f"motif{radius}{len(colors)}.pes", steps), name="motif", **item)  # type: ignore[arg-type]

    def test_motif_on_a_tag_does_not_go_through_its_back(self) -> None:
        # the fourth step holds the back
        expected = ["tag1", "tag2", "tag3", "motif", "tag4", "tag5", "tag6"]
        for changes in ({}, {"x": 20.0, "y": -50.0, "rotation": 90.0}, {"width": 60.0}, {"mirrored": True}):
            for sort_colors in (True, False):
                with self.subTest(changes=changes, sort_colors=sort_colors):
                    tag = self.tag(**changes)
                    motif = self.motif(x=tag.x, y=tag.y)
                    self.assertEqual(self.order(tag, motif, sort_colors=sort_colors), expected)
                    self.assertEqual(self.order(motif, tag, sort_colors=sort_colors), expected)
        name = Item(type="text", name="name", settings={"text": "Leo", "font": "venezia", "height": 12})
        self.assertEqual(self.order(self.tag(), name), ["tag1", "tag2", "tag3", "name", "tag4", "tag5", "tag6"])
        self.assertEqual(self.order(self.tag(), self.motif(colors=("#c8a030", "#a08020"))), [*expected[:4], "motif", *expected[4:]])

    def test_machine_stops_before_the_back_is_attached(self) -> None:
        """Also if the last thing on the front has the same thread as the step which holds the back"""
        white: Dict[str, Optional[str]] = {color: "#f0f0f0" for color, _lines in TAG}
        gold_vine = {**white, TAG[2][0]: "#c8a030"}
        two = self.motif(colors=("#c8a030", "#f0f0f0"))
        name = Item(type="text", name="name", settings={"text": "A", "font": "venezia", "height": 12}, colors={"#000000": "#f0f0f0"})
        lines = [("#ec0000", [circle(8)]), ("#0e1f7c", [circle(8)]), ("#ffd911", [satin_circle(8)])]
        heart = replace(self.applique("heart.pes", lines), name="heart", colors={color: "#f0f0f0" for color, _lines in lines})
        for sort_colors in (True, False):
            self.assert_back_is_last(self.tag(colors=dict(white)), two, sort_colors=sort_colors)
            self.assert_back_is_last(self.tag(colors=dict(gold_vine)), name, sort_colors=sort_colors)
            self.assert_back_is_last(self.tag(colors=dict(white)), heart, sort_colors=sort_colors)
            # the letter lies on the heart, which lies on the tag
            order = self.assert_back_is_last(self.tag(colors=dict(white)), heart, name, sort_colors=sort_colors)
            self.assertGreaterEqual(order.index(next(names for names in order if "name" in names)), max(
                index for index, names in enumerate(order) if "heart" in names))
        copies = [self.tag(name, y=y, colors=dict(gold_vine)) for name, y in (("tagA", -40), ("tagB", 40))]
        motifs = [self.motif(y=y, colors=("#f0f0f0",)) for y in (-40, 40)]
        self.assertEqual(self.assert_back_is_last(*copies, *motifs),
                         ["tagA1 tagB1", "tagA2 tagB2", "tagA3 tagB3", "motif motif", "tagA4 tagB4", "tagA5 tagB5", "tagA6 tagB6"])
        # The fabric is held, and then somebody has to do something with it before it is stitched on
        tag = self.tag(colors={**white, TAG[2][0]: None})
        self.assertEqual(self.order(tag, self.motif(colors=("#f0f0f0",))), ["tag1", "tag2", "motif", "tag3", "tag4", "tag5"])

    def test_name_which_fills_a_tag(self) -> None:
        tag, name = self.tag(), Item(type="text", name="name", settings={"text": "Leonora", "font": "venezia", "height": 12})
        self.assertEqual(self.order(tag, name)[3], "name")
        # its ends are not on the fabric
        name.settings["height"] = 16
        self.assertEqual(self.order(tag, name)[-1], "name")

    def test_name_which_is_too_large_for_a_tag(self) -> None:
        def place(*items: Item) -> Any:
            return self.service.preview(Project(items=list(items), fabric="film"))["items"][name.id]["on_applique"]

        tag, name = self.tag(), Item(type="text", name="name", settings={"text": "Leonora", "font": "venezia", "height": 24})
        for items in ((tag, name), (name, tag)):
            # it is never hidden below the fabric
            self.assertEqual(self.order(*items, fabric="film")[-1], "name")
            self.assertEqual((place(*items)["applique"], place(*items)["before_step"], place(*items)["over_edge"]), (tag.id, None, True))
        # what somebody has chosen counts
        name.before_step = 3
        self.assertEqual(self.order(tag, name, fabric="film")[3], "name")
        # also if it was chosen when it was on the tag, but now it is beside it
        name.y = 45
        self.assertIsNone(place(tag, name))

    def test_what_looks_out_behind_a_tag_stays_there(self) -> None:
        bow = self.motif(radius=12, x=40)
        self.assertEqual(self.order(bow, self.tag(), fabric="film")[0], "motif")
        self.assertEqual(self.order(self.tag(), bow, fabric="film")[-1], "motif")

    def test_name_on_a_normal_applique_is_on_top(self) -> None:
        """There is no back, and nothing of the design should cover it"""
        bear = [("#000000", [circle(35)]), ("#0a55a3", [circle(35)]), ("#c8a030", [satin_circle(3)]), ("#f64a8a", [satin_circle(35)]),
                ("#ec0000", [satin_circle(3, x=22)])]
        bear_item, name = self.applique("bear.pes", bear), Item(type="text", name="name", settings={"text": "Emma", "font": "venezia", "height": 11})
        self.assertEqual(self.order(replace(bear_item, name="bear"), name)[-1], "name")

    def test_appliques_which_lie_on_each_other_stay_in_order(self) -> None:
        def steps(size: float) -> List[Tuple[str, List[np.ndarray]]]:
            return [(color, [line]) for color, line in (("#000000", circle(size)), ("#0a55a3", circle(size)), ("#f64a8a", satin_circle(size)))]

        for x in (0, 8, 9, 10, 15, 30):
            small, big = replace(self.applique("small.pes", steps(10)), name="small", x=x), replace(self.applique("big.pes", steps(20)), name="big")
            service = self.service.stitch(Project(items=[small, big]))
            for item in (small, big):
                with self.subTest(x=x, name=item.name):
                    self.assertEqual([unit.step for unit in service.units if unit.item.id == item.id], [0, 1, 2])
        # the parts of something else stay together, too
        motif = self.motif(radius=8, colors=("#c8a030", "#a08020"), x=30)
        order = self.order(motif, self.tag())
        self.assertEqual(abs(order.index("motif") - (len(order) - 1 - order[::-1].index("motif"))), 1)

    def test_steps_with_the_same_color_in_the_file(self) -> None:
        """Each of them can get a thread of its own.  Older projects have one thread for all of them."""
        tag = self.tag(steps=[("#f0f0f0", lines) for _color, lines in TAG])
        steps = self.service.preview(Project(items=[tag]))["items"][tag.id]["steps"]
        self.assertEqual([step["color"] for step in steps], [f"#f0f0f0/{number}" for number in range(6)])
        tag.colors = {"#f0f0f0/1": "#ed171f", "#f0f0f0/4": None}
        self.assertEqual(self.colors(Project(items=[tag])), ["#f0f0f0", "#ed171f", "#f0f0f0", "#f0f0f0", "#f0f0f0"])
        tag.colors = {"#f0f0f0": "#c8a030", "#f0f0f0/1": "#ed171f"}
        self.assertEqual(self.colors(Project(items=[tag])), ["#c8a030", "#ed171f", *["#c8a030"] * 4])

    def test_motif_which_has_to_be_on_top_of_the_tag(self) -> None:
        last = ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6", "motif"]
        # It would disappear below the edge, or it is not only on the fabric
        self.assertEqual(self.order(self.tag(), self.motif(x=30)), last)
        self.assertEqual(self.order(self.tag(), self.motif(x=38)), last)
        # only its edge touches the line inside of the lace
        self.assertEqual(self.order(self.tag(), self.motif(radius=8, x=22.5))[3], "motif")
        # below the motif there is something else which can't be stitched so early
        band = replace(self.applique("band.pes", [("#ed171f", [oval(120, 8, 1.0)])]), name="band")
        self.assertEqual(self.order(self.tag(), band, self.motif()), [*last[:6], "band", "motif"])
        # a second piece of fabric comes on top of the place of the motif
        patch = [("#237f3a", [circle(12)]), ("#f64a8a", [circle(12)]), ("#ed171f", [satin_circle(12)])]
        self.assertEqual(self.order(self.tag(steps=[*TAG, *patch]), self.motif())[-1], "motif")

    def test_nobody_knows_whether_a_tag_without_decoration_has_a_back(self) -> None:
        blank = [step for number, step in enumerate(TAG) if number != 2]
        tag, motif = self.tag(steps=blank), self.motif()
        self.assertEqual(self.order(tag, motif)[-1], "motif")
        place = self.service.preview(Project(items=[tag, motif]))["items"][motif.id]["on_applique"]
        self.assertEqual(place, {"applique": tag.id, "before_step": None, "chosen": False, "first_step": 2, "back_step": 2, "is_unclear": False,
                                 "over_edge": False})
        # satin around the edge is for shirts, but not if there is only film in the hoop
        blank[-2:] = [("#ffd911", [satin_circle(35) * [1, 23 / 35]])]
        tag = self.tag(steps=blank)
        for fabric, back_step in (("cotton", None), ("film", 2)):
            place = self.service.preview(Project(items=[tag, motif], fabric=fabric))["items"][motif.id]["on_applique"]
            self.assertEqual((place["before_step"], place["back_step"]), (None, back_step))

    def test_tag_with_batting(self) -> None:
        """The second step which holds something could be for the fabric on top of the batting.  A motif before it would disappear."""
        tag, motif = self.tag(steps=TAG_WITH_BATTING), self.motif()
        for fabric in ("cotton", "film"):
            place = self.service.preview(Project(items=[tag, motif], fabric=fabric))["items"][motif.id]["on_applique"]
            self.assertEqual((place["before_step"], place["back_step"], place["is_unclear"]), (None, None, True))
        motif.before_step = 3
        self.assertEqual(self.order(tag, motif).index("motif"), 3)

    def test_fronts_of_tags_without_decoration(self) -> None:
        """Somebody has chosen that the motifs come before the back.  Then this is also true for the back of the other tag."""
        blank = [step for number, step in enumerate(TAG) if number != 2]
        white: Dict[str, Optional[str]] = {color: "#f0f0f0" for color, _lines in blank}
        first, second = self.tag("tagA", blank, x=-32, width=60), self.tag("tagB", blank, x=32, width=60)
        first.colors, second.colors = dict(white), {**white, TAG[4][0]: "#f64a8a"}
        for color in ("#ed171f", "#f64a8a"):
            motifs = [self.motif(x=-32, before_step=2), self.motif(x=32, before_step=2, colors=(color,))]
            order = self.order(first, second, *motifs)
            last = max(index for index, names in enumerate(order) if "motif" in names)
            self.assertTrue(all("tagA3" not in names and "tagB3" not in names for names in order[:last + 1]), order)
            hints = [block["hint"] for block in self.service.preview(Project(items=[first, second, *motifs]))["blocks"]]
            self.assertEqual([index for index, hint in enumerate(hints) if BACK in hint][0], last, hints)

    def test_no_stop_which_nobody_needs(self) -> None:
        """A motif and the decoration of the tag are both on the front."""
        flower = [(color, [satin_circle(5, x=-12)] if number == 2 else lines) for number, (color, lines) in enumerate(TAG)]
        white: Dict[str, Optional[str]] = {color: "#f0f0f0" for color, _lines in TAG}
        for x in (-12, 12):
            order = self.assert_back_is_last(self.tag("tag", [*flower], colors=dict(white)), self.motif(5, ("#f0f0f0",), x=x and 12))
            self.assertEqual(order, ["tag1", "tag2", "motif tag3", "tag4", "tag5", "tag6"])

    def test_when_a_motif_is_stitched_can_be_chosen(self) -> None:
        tag, motif = self.tag(), self.motif()
        for step in range(1, 6):
            motif.before_step = step
            for sort_colors in (True, False):
                self.assertEqual(self.order(tag, motif, sort_colors=sort_colors).index("motif"), step)
        motif.before_step = 6
        self.assertEqual(self.order(tag, motif)[-1], "motif")
        self.assertTrue(self.service.preview(Project(items=[tag, motif]))["items"][motif.id]["on_applique"]["chosen"])
        # the step is not stitched, and the choice means nothing beside of the tag
        motif.before_step = 3
        tag.colors = {TAG[3][0]: None}
        self.assertEqual(self.order(tag, motif), ["tag1", "tag2", "tag3", "motif", "tag4", "tag5"])
        motif.y = 70
        self.assertIsNone(self.service.preview(Project(items=[tag, motif]))["items"][motif.id]["on_applique"])

    def test_copies_of_a_tag_are_made_at_the_same_time(self) -> None:
        white: Dict[str, Optional[str]] = {color: "#f0f0f0" for color, _lines in TAG}
        gold: Dict[str, Optional[str]] = {"#c8a030": "#c8a030"}
        together = [f"tagA{number} tagB{number}" for number in range(1, 7)]
        for colors in ({}, white):
            first, second = (self.tag(name, y=y, colors=dict(colors)) for name, y in (("tagA", -40), ("tagB", 40)))
            self.assertEqual(self.order(first, second), together)
            motifs = [self.motif(y=item.y, colors=("#c8a030",)) for item in (first, second)]
            for motif in motifs:
                motif.colors = dict(gold)
            self.assertEqual(self.order(first, second, *motifs), [*together[:3], "motif motif", *together[3:]])
            self.assertEqual(self.order(first, motifs[0], second, motifs[1]), [*together[:3], "motif motif", *together[3:]])
        # the machine stops for each step and only once for both tags
        path = os.path.join(self.directory, "out.pes")
        self.service.write(Project(items=[first, second]), path)
        pattern = pystitch.read(path)
        self.assertEqual(pattern.count_color_changes() + pattern.count_stitch_commands(pystitch.STOP), 5)
        # the second one gets other threads for its edge
        second.colors = {**white, TAG[4][0]: "#ed171f"}
        self.assertEqual(self.order(first, second)[:4], together[:4])
        self.assertEqual(self.order(first, second, sort_colors=False)[0], "tagA1")

    def test_a_full_hoop_has_as_many_stops_as_one_tag(self) -> None:
        """Like copies.js puts them there: all are turned, and each has its own motif and name, which can be different."""
        def tag_at(x: float, y: float, text: str) -> List[Item]:
            place: Dict[str, Any] = {"x": x, "y": y, "rotation": 90.0}
            name = Item(type="text", name="name", settings={"text": text, "font": "venezia", "height": 12}, **{**place, "x": x - 10})
            return [self.tag(**place), self.motif(**{**place, "x": x + 10}), name]

        one = self.service.preview(Project(items=tag_at(0, 0, "Leo"), fabric="film"))
        width, height = one["stats"]["width"] + 4, one["stats"]["height"] + 4
        places = [(across * width / 2, down * height / 2) for down in (-1, 1) for across in (-1, 1)]
        items = [item for place, text in zip(places, ("Leo", "Emma", "Leo", "Leo")) for item in tag_at(*place, text)]
        full = self.service.preview(Project(items=items, fabric="film"))
        self.assertEqual(full["stats"]["thread_changes"], one["stats"]["thread_changes"])
        self.assertEqual([block["hint"] for block in full["blocks"]], [block["hint"] for block in one["blocks"]])
        self.assertEqual(full["checks"], one["checks"])

    def test_copies_which_can_not_be_made_at_the_same_time(self) -> None:
        white: Dict[str, Optional[str]] = {color: "#f0f0f0" for color, _lines in TAG}
        first, second = (self.tag(name, y=y, colors=dict(white)) for name, y in (("tagA", -10), ("tagB", 10)))
        order = self.order(first, second)
        self.assertLess(*(order.index(next(names for names in order if step in names)) for step in ("tagA6", "tagB2")))
        # something lies on the first and below the second one
        first.y, second.y = -40, 40
        band = replace(self.applique("band.pes", [("#ed171f", [np.stack([np.zeros(40), np.linspace(-30, 30, 40)], axis=1)])]), name="band")
        order = self.order(first, band, second)
        self.assertGreater(order.index("band"), order.index("tagA6"))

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
