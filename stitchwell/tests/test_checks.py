# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import hashlib
from dataclasses import replace
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import numpy as np
from shapely import union_all
from shapely.geometry import box

from stitchwell import machine
from stitchwell import service as service_module
from stitchwell.artwork import ArtShape, Artwork
from stitchwell.checks import NO_COLORS, TINY_MOVE_MM, Check, Verdict, stiffness, verdict
from stitchwell.digitize.grade import PALE_LINES
from stitchwell.fabrics import get_fabric
from stitchwell.machine import MachineBlock, MachineRun, bounds
from stitchwell.model import HOOPS, Hoop, Item, Project
from stitchwell.service import Service
from stitchwell.tag_room import _closest_place

from .appliques import TAG, TAG_WITH_BATTING, circle, oval, satin_circle, steps_bytes
from .helpers import FolderTest, design_bytes, picture_bytes


def rows(width: float, height: float, spacing: float, layers: int = 1) -> MachineBlock:
    ys = np.arange(0, height, spacing)
    xs = np.linspace(0, width, max(2, round(width / 3)))
    points = np.concatenate([np.stack([xs if index % 2 else xs[::-1], np.full(len(xs), y)], axis=1) for index, y in enumerate(ys)])
    return MachineBlock("#000000", [MachineRun((points * 10).astype(int), [""] * len(points)) for _layer in range(layers)])


class ChecksTest(FolderTest):
    def setUp(self) -> None:
        super().setUp()
        self.service = Service(str(self.folder))

    def design(self, *args: Any, name: str = "Rose", item: Dict[str, Any] = {}, **kwargs: Any) -> Item:
        content = design_bytes(*args, **kwargs)
        # like uploads.py, the same name is always the same file
        file = f"{hashlib.sha256(content).hexdigest()[:32]}.{kwargs.get('extension', 'pes')}"
        (self.folder / file).write_bytes(content)
        return Item(type="design", name=name, file=file, **item)

    def checks(self, *items: Item, **project: Any) -> List[Dict[str, Any]]:
        return self.service.preview(Project(items=list(items), **project))["checks"]

    def ids(self, *items: Item, **project: Any) -> List[str]:
        return [check["id"] for check in self.checks(*items, **project)]

    def check(self, check_id: str, *items: Item, **project: Any) -> Dict[str, Any]:
        return next(check for check in self.checks(*items, **project) if check["id"] == check_id)

    def fixed(self, check_id: str, *items: Item, **project: Any) -> List[str]:
        """What is left after using the fix."""
        check = self.check(check_id, *items, **project)
        self.assertTrue(check["fix"]["label"])
        self.use(check, *items)
        return self.ids(*items, **project)

    def use(self, check: Dict[str, Any], *items: Item) -> None:
        by_id = {item.id: item for item in items}
        for change in check["fix"]["changes"]:
            item = by_id[change["item"]]
            if change["key"].startswith("settings."):
                item.settings[change["key"][9:]] = change["value"]
            else:
                setattr(item, change["key"], change["value"])

    def use_all_fixes(self, *items: Item, **project: Any) -> List[str]:
        """What is left when there is no fix any more."""
        for _click in range(5):
            checks = self.checks(*items, **project)
            check = next((check for check in checks if check["fix"]), None)
            if not check:
                return [check["id"] for check in checks]
            self.use(check, *items)
        self.fail("The fixes of two messages undo each other.")

    def test_normal_design_has_no_message(self) -> None:
        self.assertEqual(self.ids(self.design(60, 60, ["#ed171f", "#0a55a3"], spacing=0.4)), [])
        self.assertEqual(self.ids(Item(type="text", settings={"text": "Emma", "height": 20})), [])

    def test_empty_hoop(self) -> None:
        self.assertEqual(self.ids(), [])
        self.assertEqual(self.ids(Item(type="text", settings={"text": ""})), [])

    def test_too_large(self) -> None:
        self.assertEqual(self.fixed("too-large", self.design(150, 200, item={"x": 20})), ["resized"])
        self.assertEqual(self.checks(self.design(110, 90), hoop=HOOPS[1])[0]["id"], "too-large")

    def test_only_what_is_too_big_gets_smaller(self) -> None:
        big, small = self.design(150, 210), self.design(20, 20, name="Bee", item={"x": 40})
        check = self.check("too-large", big, small)
        self.assertEqual(check["fix"]["label"], "Make “Rose” fit")
        self.assertEqual({change["item"] for change in check["fix"]["changes"]}, {big.id})
        self.assertNotIn("too-large", self.fixed("too-large", big, small))
        # both have room, but not where they are
        left, right = self.design(40, 40, item={"x": -90}), self.design(40, 40, name="Bee", item={"x": 90})
        self.assertEqual(self.check("too-large", left, right)["fix"]["label"], "Move everything into the hoop")
        self.assertFalse({"too-large", "outside"} & set(self.fixed("too-large", left, right)))
        self.assertEqual((left.width, right.width), (0, 0))

    def tags_with_names(self, *places: Tuple[float, float], size: float = 0.6) -> List[Item]:
        file = f"tag{size}.pes"
        (self.folder / file).write_bytes(steps_bytes([(color, [line * size for line in lines]) for color, lines in TAG]))
        return [item for number, (x, y) in enumerate(places) for item in
                (Item(type="design", file=file, name="Tag", x=x, y=y),
                 Item(type="text", name=f"Leo {number}", settings={"text": "Leo", "font": "venezia", "height": 7}, x=x + 2, y=y - 1))]

    def test_a_tag_moves_into_the_hoop_with_what_is_on_it(self) -> None:
        items = [*self.tags_with_names((-38, -70), (38, 70)), Item(type="text", settings={"text": "Emma"}, hidden=True, x=38, y=70)]
        self.assertNotIn("too-large", self.fixed("too-large", *items, hoop=HOOPS[1], fabric="film"))
        upper, first, lower, second, hidden = items
        self.assertNotEqual((upper.x, upper.y), (-38, -70))
        for tag, name in ((upper, first), (lower, second)):
            self.assertAlmostEqual(name.x - tag.x, 2, delta=0.02)
            self.assertAlmostEqual(name.y - tag.y, -1, delta=0.02)
        self.assertEqual((hidden.x, hidden.y), (lower.x, lower.y))
        # a tag which is too large itself takes its name along
        tag, name = self.tags_with_names((0, 0), size=1.3)
        self.assertEqual(self.check("too-large", tag, name, hoop=HOOPS[1])["fix"]["label"], "Make “Tag” fit")
        self.assertNotIn("too-large", self.fixed("too-large", tag, name, hoop=HOOPS[1]))
        self.assertLess(name.settings["height"], 7)

    def test_what_is_hidden_on_a_tag_gets_smaller_with_it(self) -> None:
        for has_name in (True, False):
            with self.subTest(has_name=has_name):
                tag, name = self.tags_with_names((0, 0), size=1.3)
                original = 104
                # it has the size of its file, so the project doesn't know how large it is
                motif = self.design(20, 10, item={"x": 10, "y": -5, "hidden": True})
                missing = Item(type="design", file="missing.pes", x=-10, hidden=True)
                items = [tag, *([name] if has_name else []), motif, missing]
                self.assertNotIn("too-large", self.fixed("too-large", *items, hoop=HOOPS[1], fabric="film"))
                factor = tag.width / original
                self.assertLess(factor, 1)
                self.assertAlmostEqual(motif.width, 20 * factor, delta=0.2)
                self.assertAlmostEqual(motif.x - tag.x, 10 * factor, delta=0.1)
                self.assertAlmostEqual(motif.y - tag.y, -5 * factor, delta=0.1)
                self.assertAlmostEqual(missing.x - tag.x, -10 * factor, delta=0.1)
                self.assertEqual(missing.width, 0)

    def test_nothing_is_moved_on_top_of_something_else(self) -> None:
        # rows which are too close to the middle: the inner ones have to move, too
        places = [(0.0, y) for y in (-75, -14, 14, 75)]
        items = self.tags_with_names(*places, size=0.35)
        self.assertFalse({"too-large", "outside", "touching", "covered"} & set(self.fixed("too-large", *items, hoop=HOOPS[1], fabric="film")))
        ys = sorted(item.y for item in items[::2])
        self.assertTrue(all(lower - upper > 20 for upper, lower in zip(ys, ys[1:])) or len({item.x for item in items[::2]}) > 1, ys)
        # really no room
        check = self.check("too-large", *self.tags_with_names(*places, size=0.8), hoop=HOOPS[1], fabric="film")
        self.assertIsNone(check["fix"])
        self.assertIn("There is no room for all of it side by side: take something out, or choose a larger hoop.", check["detail"])

    def test_tags_which_touched_before_get_a_gap(self) -> None:
        def distance(one: Item, other: Item) -> Tuple[float, float]:
            return abs(one.x - other.x), abs(one.y - other.y)

        # each of them is 80 x 56 mm
        upper, touching, lower = (item for item in self.tags_with_names((0, -55), (77, -55), (0, 55), size=1) if item.type == "design")
        self.assertFalse({"too-large", "touching", "covered"} & set(self.fixed("too-large", upper, touching, lower, fabric="film")))
        for one, other in combinations((upper, touching, lower), 2):
            across, down = distance(one, other)
            self.assertTrue(across >= 83.9 or down >= 59.9, (across, down))
        # if both move the same way they can stay as they are
        left, right = (item for item in self.tags_with_names((-10, -95), (36, -95)) if item.type == "design")
        self.fixed("outside", left, right, fabric="film")
        self.assertEqual([round(value, 1) for value in distance(left, right)], [46, 0])

    def test_what_helps_against_too_many_stitches(self) -> None:
        # a bought design has as many stitches in every size, so smaller and less detail would be bad advice
        rose, bee = self.design(40, 40, spacing=0.5), self.design(20, 20, name="Bee", item={"x": 40})
        with patch.object(machine, "MAX_STITCHES", 500):
            for items, words in (((rose,), "Look for a smaller version of it, or stitch it in two parts."), ((rose, bee), "Stitch it in two parts.")):
                detail = self.check("too-many-stitches", *items)["detail"]
                self.assertTrue(detail.endswith(f"may refuse the file. {words}"), detail)

    def test_covered(self) -> None:
        flower, bee = self.design(60, 60), self.design(40, 40, name="Bee")
        check = self.check("covered", flower, bee)
        self.assertEqual((check["level"], check["title"], check["item"], check["fix"]), ("warning", "“Bee” lies on top of “Rose”", bee.id, None))
        bee.x = 52
        self.assertNotIn("covered", self.ids(flower, bee))
        # a name on a big picture is meant like that
        name = Item(type="text", settings={"text": "Emma", "height": 12})
        self.assertNotIn("covered", self.ids(self.design(100, 100), name))

    def test_covered_sketch(self) -> None:
        # only a few lines, but whatever lies on them hides an eye or the mouth
        sketch, star = self.design(80, 80, spacing=6), self.design(35, 35, name="Star")
        self.assertEqual(self.check("covered", sketch, star)["item"], star.id)
        self.assertIn("covered", self.ids(star, sketch))
        star.x, star.y = 45, 45
        self.assertNotIn("covered", self.ids(sketch, star))
        # something small below it can't be recognized between the lines
        self.assertIn("covered", self.ids(self.design(20, 20), sketch))
        # a bow in the hair, and a star on something filled
        self.assertNotIn("covered", self.ids(sketch, self.design(20, 20)))
        self.assertNotIn("covered", self.ids(self.design(80, 80), self.design(35, 35)))

    def test_wreath_around_something(self) -> None:
        wreath = Item(type="design", name="Wreath", file="wreath.pes")
        (self.folder / wreath.file).write_bytes(steps_bytes([("#66ba49", [satin_circle(43, width=6)])]))
        rose, sketch = self.design(50, 50), self.design(50, 50, spacing=6)
        for items in ((wreath, rose), (rose, wreath), (wreath, sketch), (sketch, wreath)):
            self.assertNotIn("covered", self.ids(*items))

    def test_thread_with_the_color_of_the_fabric(self) -> None:
        name = Item(type="text", settings={"text": "Emma", "height": 25})
        self.assertNotIn("hard-to-see", self.ids(name))
        # only the fabric has changed, not the stitches
        check = self.check("hard-to-see", name, fabric_color="#101010")
        self.assertEqual((check["level"], check["item"]), ("warning", name.id))
        self.assertIn("much lighter", check["detail"])
        self.assertNotIn("hard-to-see", self.fixed("hard-to-see", name, fabric_color="#101010"))
        # a dark outline around something bright
        self.assertNotIn("hard-to-see", self.ids(self.design(40, 40, ["#ed171f", "#0a55a3", "#101010"]), fabric_color="#101010"))

    def test_thin_lines_on_a_towel(self) -> None:
        line = np.array([[np.cos(angle) * 30, np.sin(angle) * 30] for angle in np.linspace(0, 6.2, 90)])
        (self.folder / "ring.pes").write_bytes(steps_bytes([("#101010", [line])]))
        ring = Item(type="design", name="Ring", file="ring.pes")
        self.assertEqual(self.check("thin-lines", ring, fabric="towel")["level"], "warning")
        self.assertNotIn("thin-lines", self.ids(ring, fabric="cotton"))
        self.assertNotIn("thin-lines", self.ids(self.design(40, 40, spacing=0.4), fabric="towel"))

    def test_film_only_if_it_is_needed(self) -> None:
        def topping(height: float, fabric: str) -> str:
            text = Item(type="text", settings={"text": "Emma", "height": height})
            return self.service.preview(Project(items=[text], fabric=fabric))["stats"]["topping"]
        self.assertEqual([topping(12, "tshirt"), topping(40, "tshirt"), topping(40, "towel"), topping(12, "cotton")],
                         ["Water-soluble film", "", "Water-soluble film", ""])

    def test_make_it_fit_also_turns_it(self) -> None:
        for width, height, item, rotation in ((200, 140, {"x": 20, "y": -5}, 90), (140, 260, {"rotation": 270}, 0), (140, 200, {}, 0),
                                              # only a little larger if it lies on its side
                                              (188, 185, {}, 0)):
            with self.subTest(size=(width, height)):
                design = self.design(width, height, item=item)
                before = self.service.preview(Project(items=[design]))["stats"]
                self.assertNotIn("turned", self.fixed("too-large", design))
                self.assertEqual(design.rotation, rotation)
                after = self.service.preview(Project(items=[design]))["stats"]
                turned = rotation != item.get("rotation", 0)
                self.assertEqual(after["width"] < after["height"], (before["width"] < before["height"]) != turned)
                self.assertGreater(max(after["width"] / 130, after["height"] / 180), 0.96)
                self.assertLess(max(abs(after["bounds"][0] + after["bounds"][2]), abs(after["bounds"][1] + after["bounds"][3])), 0.4)
        name = Item(type="text", settings={"text": "Alexander", "font": "venezia", "height": 60})
        self.assertNotIn("turned", self.fixed("too-large", name))
        self.assertEqual(name.rotation, 90)
        # a square hoop has no better side
        design = self.design(150, 110)
        self.fixed("too-large", design, hoop=HOOPS[1])
        self.assertEqual(design.rotation, 0)

    def test_a_little_too_large(self) -> None:
        # not "It is 130 × 185 mm, the hoop has 130 × 180 mm"
        self.assertIn("It is 130.4 × 170 mm", self.check("too-large", self.design(130.4, 170), hoop=Hoop(height=130))["detail"])

    def test_what_is_made_to_fit_is_in_the_middle(self) -> None:
        # most of the stitches are on the left, so the stitches of the turned item have another middle than the item
        corner = np.array([[0, 0], [130, 0], [0, 140], [0, 0]], dtype=float)
        content = steps_bytes([("#ed171f", [corner])])
        (self.folder / "corner.pes").write_bytes(content)
        item = Item(type="design", name="Rose", file="corner.pes", x=8, y=-3, rotation=40)
        self.assertNotIn("outside", self.fixed("too-large", item))
        left, top, right, bottom = self.service.preview(Project(items=[item]))["stats"]["bounds"]
        self.assertLess(max(abs(left + right), abs(top + bottom)), 0.4)

    def test_fixes_do_not_undo_each_other(self) -> None:
        for name, height, fabric in (("chopin", 26, "towel"), ("montecarlo", 24, "towel"), ("alchemy", 40, "towel"), ("venezia", 20, "cap")):
            text = Item(type="text", settings={"text": "Alexander Rose", "font": name, "height": height})
            with self.subTest(font=name):
                self.assertLessEqual(set(self.use_all_fixes(text, fabric=fabric)), {"small-text"})
        for width, height, project in ((200, 200, {}), (150, 250, {}), (98, 130, {"hoop": HOOPS[1]}), (90, 90, {"fabric": "cap"})):
            with self.subTest(size=(width, height)):
                design = self.design(width, height)
                self.assertLessEqual(set(self.use_all_fixes(design, **project)), {"resized", "stabilizer"})
                self.assertIn("look for a smaller version", self.check("resized", design, **project)["detail"])

    def test_no_room_for_bigger_letters(self) -> None:
        text = Item(type="text", settings={"text": "Emma Rose", "font": "chopin", "height": 20})
        check = self.check("small-text", text, fabric="towel")
        self.assertIsNone(check["fix"])
        self.assertIn("Write it in two lines", check["detail"])
        text.settings["text"] = "Emma\nRose"
        self.assertEqual(self.check("small-text", text, fabric="towel")["fix"]["label"], "Make it 30 mm")
        # something else in the hoop needs the room
        text.y = -60
        self.assertIsNone(self.check("small-text", text, self.design(60, 100, item={"y": 40}), fabric="towel")["fix"])

    def test_copies_are_checked_once(self) -> None:
        names = [Item(type="text", y=y, settings={"text": "Leo", "font": "chopin", "height": 20}) for y in (-60, 0, 60)]
        self.assertEqual(self.ids(*names, fabric="towel").count("small-text"), 1)
        check = self.check("small-text", *names, fabric="towel")
        self.assertEqual(check["item"], names[0].id)
        self.assertEqual([change["item"] for change in check["fix"]["changes"]], [item.id for item in names])
        self.assertNotIn("small-text", self.fixed("small-text", *names, fabric="towel"))
        # something else is wrong with this one
        names[1].settings.update(text="Emma", height=18)
        names[0].settings["height"] = names[2].settings["height"] = 19
        self.assertEqual(self.ids(*names, fabric="towel").count("small-text"), 2)

    def test_copies_do_not_grow_into_each_other(self) -> None:
        def side_by_side(gap: float) -> List[Item]:
            return [self.design(60, 40, item={"width": 45, "x": side * (45 + gap) / 2}) for side in (-1, 1)]

        # like copies.js puts them there
        check = self.check("resized", *side_by_side(4))
        self.assertIsNone(check["fix"])
        self.assertIn("There is no room for a better size", check["detail"])
        self.assertEqual(self.fixed("resized", *side_by_side(12)), [])
        # what is on top of each other has to be moved anyway
        self.assertIsNotNone(self.check("resized", *side_by_side(-20))["fix"])
        names = [Item(type="text", y=y, settings={"text": "Leo", "font": "chopin", "height": height}) for y, height in ((-16, 20), (16, 22))]
        check = self.check("small-text", *names, fabric="towel")
        self.assertIsNone(check["fix"])
        self.assertIn("There is no room for that", check["detail"])
        # another name has a check of its own, and so has the same one in a font with another size
        names[1].settings["text"] = "Emma"
        self.assertIsNotNone(self.check("small-text", *names, fabric="towel")["fix"])
        roses = [Item(type="text", y=y, settings={"text": "Rose", "font": font, "height": 16})
                 for y, font in ((0, "montecarlo"), (28, "auberge_marif"))]
        self.assertEqual(self.ids(*roses, fabric="towel").count("small-text"), 2)
        self.assertEqual([change["item"] for change in self.check("small-text", *roses, fabric="towel")["fix"]["changes"]], [roses[0].id])

    def test_position(self) -> None:
        check = self.check("off-center", self.design(30, 20, item={"x": -20, "y": -75}))
        self.assertEqual((check["level"], check["fix"]["label"]), ("warning", "Center it"))
        self.assertIn("20 mm left of and 75 mm above the middle", check["detail"])
        # rounded like in the page and on the sheet
        self.assertIn("it is 13 mm right of the middle", self.check("off-center", self.design(30, 20, item={"x": 12.5, "y": 1}))["detail"])
        self.assertEqual(self.check("off-center", self.design(30, 20, item={"y": 7}))["level"], "tip")
        self.assertEqual(self.ids(self.design(30, 20, item={"y": 3})), [])
        items = [self.design(30, 20, item={"x": -30}), self.design(20, 20, name="b", item={"x": 10, "y": 40})]
        self.assertEqual(self.fixed("off-center", *items), [])
        self.assertAlmostEqual(items[1].x - items[0].x, 40)

    def test_same_place_on_the_machine(self) -> None:
        def offset(width: float, height: float, x: float, y: float) -> Optional[List[float]]:
            project = Project(items=[self.design(width, height, item={"x": x, "y": y})])
            stats = self.service.preview(project)["stats"]
            if stats["offset"] and any(stats["offset"]):
                # Move what is really in the file: it has to be at the same place, seen from the top of the design
                left, top, right, bottom = bounds(self.service.blocks_for_machine(project))
                middle = [(left + right) / 20, (top + bottom) / 20]
                for value, expected in zip(stats["offset"], middle):
                    self.assertAlmostEqual(value, expected, delta=0.1 if value else TINY_MOVE_MM)
            return stats["offset"]

        self.assertEqual(offset(30, 20, -10, -30), [-10, -30])
        self.assertEqual(offset(30, 20, 4, -5), [0, 0])
        self.assertEqual(offset(30, 20, 0, 5.4), [0, 5.4])
        # nobody has to move it by 0.0 in
        self.assertEqual(offset(30, 20, 1.2, 20), [0, 20])
        # It is written turned to the right: what is further to the right here is further down there, and what is higher is on the right
        self.assertEqual(offset(140, 60, 0, -20), [20, 0])
        self.assertEqual(offset(140, 60, 15, 0), [0, 15])
        self.assertEqual(offset(140, 60, 3, -4), [0, 0])
        # there it is only 180 mm long
        self.assertIsNone(offset(170, 60, 20, 0))

    def test_turned(self) -> None:
        for item in ({}, {"x": 5, "y": -3}, {"mirrored": True}):
            check = self.checks(self.design(170, 100, item=item))[0]
            self.assertEqual((check["id"], check["level"]), ("turned", "tip"))
            self.assertEqual(self.fixed("turned", self.design(170, 100, item=item)), [])

    def test_everything_is_turned_together(self) -> None:
        left, right = self.design(60, 40, item={"x": -50}), self.design(60, 90, item={"x": 45, "y": 4, "rotation": 10}, name="b")
        before = self.service.preview(Project(items=[left, right]))["stats"]
        self.assertEqual(self.fixed("turned", left, right), [])
        after = self.service.preview(Project(items=[left, right]))["stats"]
        self.assertAlmostEqual(before["width"], after["height"], delta=0.2)
        self.assertAlmostEqual(before["height"], after["width"], delta=0.2)
        self.assertAlmostEqual(after["bounds"][0], -after["bounds"][2], delta=0.2)

    def test_outside(self) -> None:
        items = [self.design(50, 50, item={"x": 60}), self.design(20, 20, name="b", item={"x": 10, "y": -20})]
        self.assertEqual(self.fixed("outside", *items), [])
        self.assertAlmostEqual(items[0].x - items[1].x, 50)

    def test_resized(self) -> None:
        levels = {}
        for percent in (75, 85, 92, 100, 108, 115, 130):
            checks = self.checks(self.design(60, 60, item={"width": 60 * percent / 100}))
            levels[percent] = next((check["level"] for check in checks if check["id"] == "resized"), "")
        self.assertEqual(levels, {75: "warning", 85: "tip", 92: "", 100: "", 108: "", 115: "tip", 130: "warning"})
        self.assertEqual(self.fixed("resized", self.design(60, 60, item={"width": 90})), [])
        # the width is rounded, but not to a size with the same button again
        for size, width in ((7.8, 6), (7.8, 10), (12.3, 9)):
            self.assertNotIn("resized", self.fixed("resized", self.design(size, size, item={"width": width})), (size, width))

    def test_small_text(self) -> None:
        text = Item(type="text", settings={"text": "Emma", "height": 5})
        self.assertEqual(self.fixed("small-text", text, fabric="towel"), [])
        self.assertEqual(text.settings["height"], 20)

    def test_cap(self) -> None:
        self.assertIn("cap-height", self.ids(self.design(60, 60), fabric="cap"))
        self.assertNotIn("cap-height", self.ids(self.design(60, 44), fabric="cap"))
        self.assertNotIn("cap-height", self.fixed("cap-height", self.design(60, 48), fabric="cap"))

    def test_name_on_a_cap(self) -> None:
        # wide names lie on their side in the hoop: their height is what counts, before and after they are turned
        name = Item(type="text", settings={"text": "Alexander", "font": "venezia", "height": 20})
        self.assertEqual(self.ids(name, fabric="cap"), ["turned"])
        self.assertEqual(self.fixed("turned", name, fabric="cap"), [])
        wide = self.design(150, 48)
        self.assertEqual(self.ids(wide, fabric="cap"), ["cap-height", "turned"])
        self.assertIn("48 mm high", self.check("cap-height", wide, fabric="cap")["detail"])
        self.assertEqual(self.fixed("turned", wide, fabric="cap"), ["cap-height"])
        self.assertEqual(self.fixed("cap-height", wide, fabric="cap"), [])

    def test_stabilizer(self) -> None:
        item = self.design(90, 90, spacing=0.2)
        self.assertEqual(self.ids(item, fabric="cotton"), [])
        check = next(check for check in self.checks(item, fabric="baby") if check["id"] == "stabilizer")
        self.assertEqual(check["level"], "tip")
        self.assertIn("layers of iron-on mesh", check["detail"])

    def test_same_stabilizer_everywhere(self) -> None:
        few, many = self.design(30, 30), self.design(90, 90, spacing=0.2)
        for fabric, item, name, layers in (("cotton", few, "Tear-away, medium", ""), ("towel", few, "Tear-away, medium, two layers", ""),
                                           ("baby", many, "Iron-on mesh cut-away, two layers", "two layers"),
                                           ("tshirt", many, "Cut-away, medium", ""), ("silk", many, "Tear-away, light, three layers", "three layers"),
                                           ("performance", many, "Mesh cut-away, three layers", "three layers")):
            with self.subTest(fabric=fabric, item=item.file):
                preview = self.service.preview(Project(items=[item], fabric=fabric))
                self.assertEqual(preview["stats"]["stabilizer"], name)
                titles = [check["title"] for check in preview["checks"] if check["id"] == "stabilizer"]
                self.assertEqual(titles, [f"Use {layers} of stabilizer"] if layers else [])
        self.assertEqual(self.service.preview(Project(fabric="linen"))["stats"]["stabilizer"], "Tear-away, two layers")

    def test_no_colors(self) -> None:
        item = self.design(60, 60, ["#ed171f", "#0a55a3"], extension="dst")
        [check] = self.checks(item)
        self.assertEqual((check["id"], check["level"], check["detail"]), ("item-note", "tip", NO_COLORS))
        item.colors = {"#ed171f": "#00ff00"}
        self.assertEqual(self.ids(item), [])

    def test_threads_which_look_the_same(self) -> None:
        item = self.design(60, 60, ["#ed171f", "#e8181f", "#0a55a3"])
        check = self.checks(item)[0]
        self.assertEqual((check["id"], check["level"]), ("similar-colors", "tip"))
        self.assertIn("one red for both", check["detail"])
        self.assertEqual(self.fixed("similar-colors", item), [])
        self.assertEqual(len(self.service.preview(Project(items=[item]))["blocks"]), 2)
        # both are chosen by hand
        item.colors = {"#ed171f": "#ed171f", "#e8181f": "#e8181f"}
        self.assertEqual(self.ids(item), [])
        self.assertEqual(self.ids(self.design(60, 60, ["#f64a8a", "#ed171f"])), [])

    def test_similar_threads_have_the_names_from_the_list(self) -> None:
        # the closest thread for both of them alone is Magenta, but two threads need two names
        (self.folder / "plum.pes").write_bytes(steps_bytes([("#9a0f89", [satin_circle(25)]), ("#a0128d", [satin_circle(10)])]))
        preview = self.service.preview(Project(items=[Item(type="design", name="Plum", file="plum.pes")]))
        self.assertEqual([block["machine_name"] for block in preview["blocks"]], ["Royal Purple", "Magenta"])
        self.assertIn("Use one royal purple for both", preview["checks"][0]["detail"])

    def test_name_of_another_color(self) -> None:
        item = self.design(40, 40, ["#8d5a4a", "#ed171f"])
        [check] = self.checks(item)
        self.assertEqual((check["id"], check["level"]), ("thread-names", "tip"))
        self.assertIn("The brown thread is “Amber Red” there.", check["detail"])
        # who has chosen a thread knows it
        item.colors = {"#8d5a4a": "#8d5a4a"}
        self.assertEqual(self.ids(item), [])

    def test_words_for_one_thread_instead_of_two(self) -> None:
        # nobody should take something red for two browns
        (self.folder / "bear.pes").write_bytes(steps_bytes([("#8d5a4a", [satin_circle(25)]), ("#8f5d4d", [satin_circle(10)])]))
        check = self.check("similar-colors", Item(type="design", name="Bear", file="bear.pes"))
        self.assertIn("Use one brown for both", check["detail"])

    def test_one_thread_saves_as_much_as_promised(self) -> None:
        # The second green of the flower shares the thread of the leaf, but it can't as soon as the first one does
        leaf = self.design(20, 20, ["#3a9e3d"], item={"x": -40})
        flower = self.design(20, 20, ["#459846", "#41a53f", "#f4191d"], name="Flower", item={"x": 40})

        def thread_changes() -> int:
            return self.service.preview(Project(items=[leaf, flower]))["stats"]["thread_changes"]
        self.assertEqual(thread_changes(), 2)
        self.assertIn("save a thread change", self.check("similar-colors", leaf, flower)["detail"])
        self.assertEqual(self.fixed("similar-colors", leaf, flower), [])
        self.assertEqual(thread_changes(), 1)
        # The greens are above and below of red, so one thread for both saves nothing
        flower = self.design(20, 20, ["#459846", "#f4191d", "#41a53f"], name="Flower", item={"x": 40})
        self.assertEqual(self.ids(leaf, flower), [])

    def test_tag_needs_film_in_the_hoop(self) -> None:
        def item(steps: List[Any]) -> Item:
            content = steps_bytes(steps)
            (self.folder / f"{len(steps)}.pes").write_bytes(content)
            return Item(type="design", file=f"{len(steps)}.pes", name="Tag", colors={color: "#f0f0f0" for color, _lines in steps})

        tag = item(TAG)
        fix = self.check("film", tag)["fix"]
        self.assertEqual({change["key"]: change["value"] for change in fix["changes"]}, {"fabric": "film", "fabric_color": get_fabric("film").color})
        self.assertNotIn("fabric_color", [change["key"] for change in self.check("film", tag, fabric_color="#123456")["fix"]["changes"]])
        # white lace is on the film, not on fabric of this color, also before somebody has answered the question
        self.assertEqual(self.ids(tag), ["film"])
        # a name beside it is on this fabric, and one on the tag isn't
        name = Item(type="text", name="Leo", settings={"text": "Leo", "font": "venezia", "height": 12}, y=60)
        self.assertIn("hard-to-see", self.ids(tag, name, fabric_color="#000000"))
        name.y = 0
        self.assertNotIn("hard-to-see", self.ids(tag, name, fabric_color="#000000"))
        self.assertEqual(self.ids(tag, fabric="film", fabric_color="#ffffff"), [])
        # appliques on a shirt, the second one has eyes which are stitched before its edge
        line = ("#0a55a3", [circle(29)])
        self.assertNotIn("film", self.ids(item([line, line, ("#f64a8a", [satin_circle(29)])])))
        self.assertNotIn("film", self.ids(item([line, line, ("#111111", [satin_circle(3)]), ("#f64a8a", [satin_circle(29)])])))

    def test_letters_which_only_have_film_below(self) -> None:
        name = Item(type="text", name="Leo", settings={"text": "Leo", "font": "venezia", "height": 12})
        self.assertIn("loose-letters", self.ids(name, fabric="film"))
        self.assertNotIn("loose-letters", self.ids(name))
        (self.folder / "tag.pes").write_bytes(steps_bytes(TAG))
        self.assertEqual(self.ids(Item(type="design", file="tag.pes", name="Tag"), name, fabric="film"), [])
        # lace holds letters, but only those which lie on it
        lines = [np.stack([np.full(21, at), np.linspace(-25, 25, 21)], axis=1) for at in np.arange(-25.0, 26.0, 2.5)]
        mesh = [*lines, *[line[:, ::-1] for line in lines], satin_circle(35)]
        (self.folder / "lace.pes").write_bytes(steps_bytes([("#ffffff", mesh)]))
        lace = Item(type="design", file="lace.pes", name="Lace")
        self.assertNotIn("loose-letters", self.ids(lace, name, fabric="film"))
        name.x = 38
        self.assertIn("loose-letters", self.ids(lace, name, fabric="film"))
        # nothing is inside of a ring
        (self.folder / "ring.pes").write_bytes(steps_bytes([("#ffffff", [satin_circle(35)])]))
        name.x = 0
        self.assertIn("loose-letters", self.ids(Item(type="design", file="ring.pes", name="Ring"), name, fabric="film"))

    def test_what_would_go_through_a_back(self) -> None:
        (self.folder / "tag.pes").write_bytes(steps_bytes([step for number, step in enumerate(TAG) if number != 2]))
        tag = Item(type="design", file="tag.pes", name="Tag")
        name = Item(type="text", name="Leo", settings={"text": "Leo", "font": "venezia", "height": 12})
        check = self.check("through-back", tag, name)
        self.assertEqual((check["title"], check["item"]), ("“Leo” would go through a back", name.id))
        self.assertNotIn("through-back", self.fixed("through-back", tag, name))
        self.assertEqual(name.before_step, 2)
        # somebody who wants this has a tag
        self.assertIn("film", self.ids(tag, name))
        # it was chosen for another tag, whose back comes later
        name.before_step = 3
        self.assertIn("nearly finished", self.check("through-back", tag, name)["detail"])
        # it was decided that there is none
        name.before_step = 9
        self.assertNotIn("through-back", self.ids(tag, name))
        self.assertNotIn("film", self.ids(tag, name))

    def test_nobody_knows_which_step_holds_the_back(self) -> None:
        (self.folder / "tag.pes").write_bytes(steps_bytes(TAG_WITH_BATTING))
        tag = Item(type="design", file="tag.pes", name="Tag")
        name = Item(type="text", name="Leo", settings={"text": "Leo", "font": "venezia", "height": 12})
        check = self.check("through-back", tag, name, fabric="film")
        self.assertIsNone(check["fix"])
        self.assertIn("The instructions of “Tag” say which step holds the back", check["detail"])
        name.before_step = 3
        self.assertNotIn("through-back", self.ids(tag, name, fabric="film"))

    def test_what_is_too_large_for_a_tag(self) -> None:
        (self.folder / "tag.pes").write_bytes(steps_bytes(TAG))
        tag = Item(type="design", file="tag.pes", name="Tag")

        def name(text: str = "Leonora", height: float = 24, **item: Any) -> Item:
            return Item(type="text", name=text, settings={"text": text, "font": "venezia", "height": height}, **item)

        for settings in ({"fabric": "film"}, {}):
            large = name()
            check = self.check("over-edge", tag, large, **settings)
            self.assertEqual((check["level"], check["title"], check["item"]), ("warning", "“Leonora” reaches over the edge of “Tag”", large.id))
            self.assertIn("through the back", check["detail"])
            self.assertEqual(set(self.fixed("over-edge", tag, large, **settings)) - {"film"}, set())
            self.assertTrue(9 < large.settings["height"] < 16)
        # it is also seen if the tag came later, and the tag doesn't hide it: it is stitched on top
        self.assertEqual(self.ids(name(), tag, fabric="film"), ["over-edge"])
        self.assertEqual(self.ids(name(height=12), tag, fabric="film"), [])
        # copies have one check, and its button is for all of them
        both = [replace(tag, id="upper", y=-45), replace(tag, id="lower", y=45), name(y=-45), name(y=45)]
        self.assertEqual(self.fixed("over-edge", *both, fabric="film"), [])
        # letters have to be readable
        check = self.check("over-edge", tag, name("Leonora Alexandra"), fabric="film")
        self.assertIsNone(check["fix"])
        self.assertIn("too small to read", check["detail"])
        # somebody has decided that it is stitched over everything
        self.assertNotIn("over-edge", self.ids(tag, name(before_step=9), fabric="film"))

    def test_nothing_gets_too_large_for_its_tag(self) -> None:
        (self.folder / "tag.pes").write_bytes(steps_bytes(TAG))
        tag = Item(type="design", file="tag.pes", name="Tag")

        def name(text: str, y: float = 0) -> Item:
            return Item(type="text", name=text, settings={"text": text, "font": "chopin", "height": 16}, y=y)

        # with a button these letters would be larger than the tag, and then nothing helps
        check = self.check("small-text", tag, name("Leonora"), fabric="film")
        self.assertIsNone(check["fix"])
        self.assertIn("There is no room for that", check["detail"])
        self.assertIsNotNone(self.check("small-text", name("Leonora"), fabric="film")["fix"])
        self.assertEqual(self.fixed("small-text", tag, name("Leo"), fabric="film"), [])
        # there is only room for them closer to the middle of the tag, so they move there
        low = name("Leo", y=15)
        self.assertEqual(self.fixed("small-text", tag, low, fabric="film"), [])
        self.assertEqual(low.settings["height"], 20)
        self.assertTrue(0 <= low.y < 10, low.y)
        # the same for a bought design which is much smaller than the original
        self.assertIsNone(self.check("resized", tag, self.design(60, 60, item={"width": 30}), fabric="film")["fix"])
        self.assertIsNotNone(self.check("resized", tag, self.design(20, 20, item={"width": 14}), fabric="film")["fix"])

    def test_a_motif_goes_back_onto_its_tag(self) -> None:
        (self.folder / "tag.pes").write_bytes(steps_bytes(TAG))
        tag = Item(type="design", file="tag.pes", name="Tag")
        motif = self.design(16, 16, item={"x": 32, "y": 4})
        name = Item(type="text", name="Leo", settings={"text": "Leo", "font": "venezia", "height": 10}, x=-1)
        self.assertEqual(self.fixed("over-edge", tag, motif, fabric="film"), [])
        # it keeps its size, and moves only as far as it has to: also the line of the decoration needs its place
        self.assertEqual(motif.width, 0)
        self.assertTrue(12 < motif.x < 20, motif.x)
        # it gets a little smaller if there is something else in the middle, but not too small for its stitches
        motif = self.design(18, 18, item={"x": 34})
        self.assertEqual(self.fixed("over-edge", tag, name, motif, fabric="film"), [])
        self.assertTrue(0.9 * 18 - 0.1 <= motif.width < 18, motif.width)
        check = self.check("over-edge", tag, self.design(70, 40), fabric="film")
        self.assertIsNone(check["fix"])
        self.assertIn("smaller version", check["detail"])

    def share_on(self, upper: Item, lower: Item, *items: Item) -> float:
        """How much of the upper one lies on the stitches of the lower one"""
        units = self.service.result(Project(items=[*items], fabric="film")).stitched.units
        above, below = (union_all([unit.geometry for unit in units if unit.item.id == item.id]) for item in (upper, lower))
        return float(above.intersection(below).area / above.area)

    def test_a_name_does_not_move_onto_the_motif(self) -> None:
        (self.folder / "tag.pes").write_bytes(steps_bytes(TAG))
        (self.folder / "ring.pes").write_bytes(steps_bytes([("#c8a030", [satin_circle(7, width=2)])]))
        tag, motif = Item(type="design", file="tag.pes", name="Tag"), Item(type="design", file="ring.pes", name="Motif")

        def name(text: str, font: str, height: float, x: float, y: float) -> Item:
            return Item(type="text", name=text, settings={"text": text, "font": font, "height": height}, x=x, y=y)

        for text in (name("Emma", "venezia", 9, -14, -14), name("Rose", "sacramarif", 12, 32, -12)):
            height = text.settings["height"]
            self.assertEqual(self.fixed("over-edge", tag, motif, text, fabric="film"), [])
            self.assertEqual(self.share_on(text, motif, tag, motif, text), 0)
            # there is room for it in full size
            self.assertEqual(text.settings["height"], height)
        # there is no room for this one, and it isn't because of the tag
        large = name("Emma", "venezia", 9, 28, 0)
        (self.folder / "large.pes").write_bytes(steps_bytes([("#c8a030", [satin_circle(16, width=4)])]))
        check = self.check("over-edge", tag, replace(motif, file="large.pes"), large, fabric="film")
        self.assertIsNone(check["fix"])
        self.assertIn("There is no free place for it beside “Motif”", check["detail"])
        # these letters are so large that they lie on the motif too.  They could get smaller, but the motif can't.
        check = self.check("over-edge", tag, motif, name("elr", "sacramarif", 60, 0, 0), fabric="film")
        self.assertIsNone(check["fix"])
        self.assertIn("There is no free place for it beside “Motif”", check["detail"])

    def test_a_name_stays_on_a_large_initial(self) -> None:
        (self.folder / "tag.pes").write_bytes(steps_bytes(TAG))
        tag = Item(type="design", file="tag.pes", name="Tag")
        for text, height, is_meant in (("E", 26, True), ("Leo", 9, False)):
            initial = Item(type="text", name="E", settings={"text": text, "font": "venezia", "height": height}, x=-14)
            name = Item(type="text", name="Emma", settings={"text": "Emma", "font": "venezia", "height": 8}, x=-26)
            self.assertNotIn("over-edge", self.fixed("over-edge", tag, initial, name, fabric="film"))
            self.assertEqual(self.share_on(name, initial, tag, initial, name) > 0, is_meant, text)
            self.assertEqual((name.settings["height"], abs(name.y) < 1), (8, is_meant))

    def wreath(self, radius: float = 12, **item: Any) -> Item:
        (self.folder / f"wreath{radius}.pes").write_bytes(steps_bytes([("#c8a030", [satin_circle(radius, width=2)])]))
        return Item(type="design", file=f"wreath{radius}.pes", name="Wreath", **item)

    def tag_with_name(self, height: float, text: str = "Leo", **item: Any) -> List[Item]:
        # without a decoration there is no line in the way
        (self.folder / "tag.pes").write_bytes(steps_bytes([step for number, step in enumerate(TAG) if number != 2]))
        settings = {"text": text, "font": "venezia", "height": height}
        return [Item(type="design", file="tag.pes", name="Tag"), Item(type="text", name=text, settings=settings, **item)]

    def test_a_name_stays_in_its_wreath(self) -> None:
        # there is no room for a larger name in this wreath, only beside it
        tag, name = self.tag_with_name(7.5, x=16)
        wreath = self.wreath(9, x=16)
        for items in ((tag, wreath, name), (tag, name, wreath)):
            check = self.check("small-text", *items, fabric="film")
            self.assertIsNone(check["fix"])
            self.assertIn("There is no room for that", check["detail"])
        # and here it only has to move a little for it
        for is_name_first in (False, True):
            tag, name = self.tag_with_name(7.5, "E", x=14)
            wreath = self.wreath(9, x=8)
            items = (tag, name, wreath) if is_name_first else (tag, wreath, name)
            self.assertNotIn("small-text", self.fixed("small-text", *items, fabric="film"))
            self.assertEqual((name.settings["height"], wreath.x), (9, 8))
            self.assertLess(abs(name.x - wreath.x), 6)

    def test_a_wreath_takes_its_name_along(self) -> None:
        for check_id, x, width in (("over-edge", 30, 0), ("resized", 10, 20), ("resized", 21, 20)):
            for is_name_first in (False, True):
                tag, name = self.tag_with_name(9, x=x)
                wreath = self.wreath(x=x, width=width)
                items = (tag, name, wreath) if is_name_first else (tag, wreath, name)
                self.assertNotIn(check_id, self.fixed(check_id, *items, fabric="film"))
                self.assertEqual((name.x, name.y), (wreath.x, wreath.y))
                self.assertNotIn("covered", self.ids(*items, fabric="film"))

    def test_a_wreath_does_not_hide_its_name(self) -> None:
        tag, name = self.tag_with_name(10.8)
        for fabric in ("film", "cotton"):
            self.assertNotIn("covered", self.ids(name, self.wreath(9), fabric=fabric))
        self.assertNotIn("covered", self.ids(tag, name, self.wreath(9), fabric="film"))
        # but it is hidden below something filled
        self.assertIn("covered", self.ids(name, self.design(40, 40), fabric="cotton"))

    def test_a_wide_name_takes_its_small_motif_along(self) -> None:
        (self.folder / "tag.pes").write_bytes(steps_bytes(TAG))
        tag = Item(type="design", file="tag.pes", name="Tag")
        for is_name_first in (False, True):
            motif = self.design(12, 12, item={"x": -22})
            name = Item(type="text", name="Emma", settings={"text": "Emma", "font": "venezia", "height": 9}, x=-26)
            items = [tag, name, motif] if is_name_first else [tag, motif, name]
            self.assertNotIn("over-edge", self.fixed("over-edge", *items, fabric="film"))
            self.assertAlmostEqual(motif.x - name.x, 4)
            self.assertGreater(name.x, -20)

    def test_what_gets_larger_stays_near(self) -> None:
        (self.folder / "tag.pes").write_bytes(steps_bytes(TAG))
        tag = Item(type="design", file="tag.pes", name="Tag")
        large = self.design(24, 24, name="Star", item={"x": -8})
        name = Item(type="text", name="Leo", settings={"text": "Leo", "font": "venezia", "height": 7}, x=12)
        self.assertEqual(self.fixed("small-text", tag, large, name, fabric="film"), [])
        self.assertTrue(12 < name.x < 20, name.x)
        # the only free place for letters of this size is on the other side of the star
        large.x, name.x, name.settings["height"] = 8, 25, 7
        self.assertIsNone(self.check("small-text", tag, large, name, fabric="film")["fix"])

    def test_copies_get_the_same_place(self) -> None:
        (self.folder / "tag.pes").write_bytes(steps_bytes(TAG))
        items = []
        for y in (-60, 0, 60):
            name = Item(type="text", name="Emma", settings={"text": "Emma", "font": "venezia", "height": 12}, x=22, y=y + 3)
            items += [Item(type="design", file="tag.pes", name="Tag", y=y), self.wreath(5, x=-12, y=y), name]
        with patch("stitchwell.tag_room._closest_place", wraps=_closest_place) as closest_place:
            self.check("over-edge", *items[:3], fabric="film")
            once = closest_place.call_count
            self.check("over-edge", *items, fabric="film")
        # it takes a while, so it is looked for only once
        self.assertEqual(closest_place.call_count, 2 * once)
        self.assertEqual(self.fixed("over-edge", *items, fabric="film"), [])
        self.assertEqual(len({(name.x, round(name.y - tag.y, 2)) for tag, name in zip(items[::3], items[2::3])}), 1)

    def test_in_the_notch_of_a_heart_is_only_film(self) -> None:
        angles = np.linspace(0, 2 * np.pi, 90)
        heights = 5 * np.cos(2 * angles) + 2 * np.cos(3 * angles) + np.cos(4 * angles) - 13 * np.cos(angles)
        heart = np.stack([16 * np.sin(angles) ** 3, heights], axis=1)
        # its edge is narrow at the notch
        steps = [("#0a55a3", [heart * 2]), ("#0e1f7c", [heart * 1.95]), ("#00673e", [heart * 2] * 2),
                 ("#ffd911", [np.concatenate([heart * size for size in np.arange(2, 2.2, 0.05)])])]
        for file, some_steps in (("back.pes", steps), ("front.pes", steps[:2] + steps[3:])):
            (self.folder / file).write_bytes(steps_bytes(some_steps))
            tag = Item(type="design", file=file, name="Heart")
            motif = self.design(14, 14, item={"y": -19})
            self.assertEqual(self.check("over-edge", tag, motif, fabric="film")["title"], "“Rose” reaches over the edge of “Heart”")
            self.assertNotIn("over-edge", self.fixed("over-edge", tag, motif, fabric="film"))
            # there it lies on the fabric beside the notch
            self.assertGreater(abs(motif.x), 8)
            self.assertNotIn("a part of it", str(self.checks(tag, motif, fabric="film")))

    def test_the_edge_does_not_hide_a_motif(self) -> None:
        (self.folder / "tag.pes").write_bytes(steps_bytes(TAG))
        tag = Item(type="design", file="tag.pes", name="Tag")
        motif = self.design(12, 12, item={"x": 33})
        check = self.check("through-back", tag, motif, fabric="film")
        self.assertEqual(check["fix"]["label"], "Make it fit")
        self.assertIn("the edge would cover a part of it", check["detail"])
        self.assertEqual(self.fixed("through-back", tag, motif, fabric="film"), [])
        self.assertLess(motif.x, 26)
        # a pattern can be meant like that, but this is nothing for a button
        lines = np.concatenate([oval(76 * size, 52 * size, 3) for size in np.arange(0.1, 1.01, 0.08)])
        (self.folder / "dots.pes").write_bytes(steps_bytes([("#c8a030", [lines])]))
        pattern = Item(type="design", file="dots.pes", name="Dots")
        check = self.check("through-back", tag, pattern, fabric="film")
        self.assertIsNone(check["fix"])
        self.assertIn("select “Dots” and click “Stitched after the design below it”", check["detail"])
        # on cotton this could be an applique on a shirt, so there is no button, but its edge hides the name as well
        check = self.check("through-back", *self.tag_with_name(9, x=30), fabric="cotton")
        self.assertIsNone(check["fix"])
        self.assertIn("Move it onto the fabric first", check["detail"])

    def test_a_file_with_two_tags(self) -> None:
        steps = [(color, [line * 0.8 + [0, y] for y in (-32, 32) for line in lines]) for color, lines in TAG]
        (self.folder / "tags.pes").write_bytes(steps_bytes(steps))
        tags = Item(type="design", file="tags.pes", name="Tags")

        def name(x: float, y: float) -> Item:
            return Item(type="text", name="Leo", settings={"text": "Leo", "font": "venezia", "height": 12}, x=x, y=y)

        # it moves to the middle of its own tag, not to the gap between them
        right = name(24, -32)
        self.assertEqual(self.fixed("over-edge", tags, right, fabric="film"), [])
        self.assertEqual(right.settings["height"], 12)
        self.assertTrue(0 < right.x < 20 and -42 < right.y < -22, (right.x, right.y))
        # the gap is film, even if there is a tag on both sides of it
        self.assertIn("over-edge", self.ids(tags, name(0, -14), fabric="film"))
        self.assertIn("loose-letters", self.ids(tags, name(0, 0), fabric="film"))

    def test_what_is_stitched_before_the_back_can_still_be_too_large(self) -> None:
        (self.folder / "tag.pes").write_bytes(steps_bytes(TAG))
        tag = Item(type="design", file="tag.pes", name="Tag")
        # somebody has chosen the step, so the edge may hide a little of it
        step = 3
        name = Item(type="text", name="Emma", settings={"text": "Emma", "font": "venezia", "height": 12}, y=14, before_step=step)
        self.assertEqual(self.ids(tag, name, fabric="film"), [])
        for height, x in ((16, 0), (24, 0), (12, 22)):
            large = replace(name, id="large", x=x, settings={**name.settings, "height": height})
            check = self.check("over-edge", tag, large, fabric="film")
            self.assertNotIn("at the end", check["detail"])
            self.assertEqual(self.fixed("over-edge", tag, large, fabric="film"), [])
            self.assertEqual(large.before_step, step)

        # the button for the size doesn't lead there
        small = replace(name, settings={"text": "Emma", "font": "sacramarif", "height": 7}, x=20, y=8)
        self.assertEqual(self.fixed("small-text", tag, small, fabric="film"), [])
        self.assertEqual(small.settings["height"], 12)
        self.assertLess(small.x, 20)

    def test_a_motif_stays_off_the_lines_of_its_tag(self) -> None:
        (self.folder / "tag.pes").write_bytes(steps_bytes(TAG))
        tag = Item(type="design", file="tag.pes", name="Tag")
        # a sixth of the tag, inside of its decoration
        motif = self.design(32, 22, item={"width": 24, "x": -10, "y": -4})
        self.assertEqual(self.fixed("resized", tag, motif, fabric="film"), [])
        self.assertAlmostEqual(motif.width, 28.8)
        # it lies on the decoration, the line and the lace, and its free place is on the tag, not beside it
        motif = self.design(26, 26, item={"x": -20})
        check = self.check("covered", tag, motif, fabric="film")
        self.assertEqual(check["fix"]["label"], "Find a free place")
        self.assertEqual(self.fixed("covered", tag, motif, fabric="film"), [])
        self.assertEqual(motif.width, 0)
        self.assertTrue(-20 < motif.x < 0, motif.x)
        # this one is on the lines wherever it lies, so there is no button which changes nothing
        self.assertIsNone(self.check("covered", tag, self.design(42, 38), fabric="film")["fix"])
        check = self.check("over-edge", tag, self.design(42, 38, item={"x": 24}), fabric="film")
        self.assertIsNone(check["fix"])
        self.assertIn("It is too large for the fabric", check["detail"])

    def test_what_is_beside_or_around_a_tag_is_fine(self) -> None:
        (self.folder / "tag.pes").write_bytes(steps_bytes([(color, [line * 0.8 for line in lines]) for color, lines in TAG]))
        tag, other = (Item(type="design", file="tag.pes", name="Tag", y=y) for y in (0, 48))
        (self.folder / "frame.pes").write_bytes(steps_bytes([("#ed171f", [satin_circle(45)])]))
        frame = Item(type="design", file="frame.pes", name="Frame")
        for items in ((tag, self.design(20, 20, item={"x": 43})), (tag, frame), (frame, tag), (self.design(100, 100), tag),
                      (tag, other, self.design(20, 40, item={"y": 24})), (tag, replace(other, y=40)), (tag, replace(other, y=6))):
            self.assertNotIn("over-edge", self.ids(*items, fabric="film"))

    def test_tags_need_a_gap(self) -> None:
        content = steps_bytes([(color, [line * 0.8 for line in lines]) for color, lines in TAG])
        (self.folder / "tag.pes").write_bytes(content)

        def tags(distance: float, *names: str) -> List[Item]:
            return [Item(type="design", file="tag.pes", name=name, y=y) for name, y in zip(names, (-distance / 2, distance / 2))]

        for distance in (40, 44.8):
            check = self.check("touching", *tags(distance, "Tag", "Tag"), fabric="film")
            self.assertEqual((check["level"], check["title"]), ("warning", "Two “Tag” touch each other"))
            # if they only touch, they are still made at the same time
            self.assertEqual("fewer stops" in check["detail"], distance == 40)
        self.assertEqual(self.check("touching", *tags(40, "Star", "Moon"))["title"], "“Star” and “Moon” touch each other")
        self.assertNotIn("touching", self.ids(*tags(48, "Tag", "Tag"), fabric="film"))
        # one warning is enough
        self.assertEqual(len({"touching", "covered"} & set(self.ids(*tags(6, "Tag", "Tag"), fabric="film"))), 1)
        # appliques on a shirt can lie on each other, and small ones on a tag
        steps = [(color, [line]) for color, line in (("#0a55a3", circle(8)), ("#0e1f7c", circle(8)), ("#f64a8a", satin_circle(8)))]
        (self.folder / "heart.pes").write_bytes(steps_bytes(steps))
        hearts = [Item(type="design", file="heart.pes", name="Heart", x=x) for x in (0, 14)]
        self.assertNotIn("touching", self.ids(*hearts))
        self.assertNotIn("touching", self.ids(tags(0, "Tag", "Tag")[0], hearts[0], fabric="film"))
        # also on top of each other
        (self.folder / "patch.pes").write_bytes(steps_bytes([(color, [line * 1.5 for line in lines]) for color, lines in steps]))
        patch = Item(type="design", file="patch.pes", name="Patch")
        self.assertNotIn("touching", self.ids(tags(0, "Tag", "Tag")[0], patch, hearts[0], fabric="film"))
        # lace without fabric is joined like this
        (self.folder / "lace.pes").write_bytes(steps_bytes([("#0a55a3", [circle(20)]), ("#f64a8a", [satin_circle(20)])]))
        self.assertNotIn("touching", self.ids(*[Item(type="design", file="lace.pes", name="Lace", x=x) for x in (-20, 20)], fabric="film"))

    def test_similar_colors_of_an_applique_make_the_machine_stop(self) -> None:
        steps = [("#f64a8a", [circle(35)]), ("#f0508c", [circle(35)]), ("#f64a8a", [satin_circle(35)])]
        (self.folder / "bear.pes").write_bytes(steps_bytes(steps))
        self.assertEqual(self.ids(Item(type="design", name="Bear", file="bear.pes")), [])

    def test_many_stitches_in_one_place(self) -> None:
        # 10 layers of 4 × 4 mm, and a thread which goes back and forth
        eye = np.concatenate([rows(4, 4, 0.25).runs[0].points / 10] * 10)
        nest = np.array([[index % 2, 0] for index in range(400)] + [[20, 0]], dtype=float)
        for name, points in (("eye.pes", eye), ("nest.pes", nest)):
            (self.folder / name).write_bytes(steps_bytes([("#ed171f", [points])]))
            self.assertIn("density", self.ids(Item(type="design", name="Rex", file=name)))

    def test_density(self) -> None:
        self.assertEqual(self.ids(self.design(40, 40, ["#ed171f"], spacing=0.2)), [])
        self.assertIn("density", self.ids(self.design(40, 40, ["#ed171f", "#000000", "#ffff00", "#0a55a3"], spacing=0.2)))

    def test_advice_is_only_said_once(self) -> None:
        (self.folder / "rex.png").write_bytes(picture_bytes())
        shapes = [ArtShape("#ed171f", "M -30,-15 h 60 v 30 h -60 Z", "fill", box(-30, -15, 30, 15))]
        artwork = Artwork(60, 30, shapes, notes=["Crop it.", "Dots were left out."], grade="poor", advice="Crop it.")
        with patch.object(service_module.digitize, "digitize", lambda *_: artwork):
            checks = self.checks(Item(type="picture", name="Rex", file="rex.png", width=60))
        self.assertEqual([check["detail"] for check in checks if check["item"]], ["Crop it.", "Dots were left out."])

    def test_missing_file(self) -> None:
        [check] = self.checks(Item(type="design", name="Rose", file="gone.pes"))
        self.assertEqual((check["id"], check["level"], check["title"]), ("item-error", "error", "“Rose” has a problem"))
        self.assertEqual(check["detail"], "Its file is missing. Drop it in again and delete this one.")

    def test_problems_are_explained_without_words_of_programmers(self) -> None:
        def broken(*_args: Any) -> None:
            raise ValueError("operands could not be broadcast together with shapes (3,) (4,)")

        self.service.engine.digitize = broken  # type: ignore[assignment]
        with self.assertLogs("stitchwell.service"):
            [check] = self.checks(Item(type="picture", name="Rex", file="a.png"))
        self.assertIn("could not be turned into stitches", check["detail"])
        self.assertNotIn("broadcast", check["detail"])


class VerdictTest(FolderTest):
    """What the page says about a picture before it is used."""

    def verdict(self, grade: str = "good", advice: str = "", others: Sequence[Item] = (), found: Sequence[str] = (),
                colors: Optional[Dict[str, Optional[str]]] = None, **changes: Any) -> Optional[Verdict]:
        item = Item(type="picture", file="rex.png", width=60, colors=colors or {})
        shapes = [ArtShape("#ed171f", "M -30,-15 h 60 v 30 h -60 Z", "fill", box(-30, -15, 30, 15))]
        (self.folder / "rex.png").write_bytes(picture_bytes())
        with patch.object(service_module.digitize, "digitize", lambda *_: Artwork(60, 30, shapes, grade=grade, advice=advice)):
            result = Service(str(self.folder)).result(Project(items=[item, *others]))
        checks = [Check(name, "warning", f"About {name}", "Do this.") for name in found]
        return verdict(result.stitched, replace(result.stats, **changes), checks)

    def test_nothing_to_say(self) -> None:
        self.assertEqual(self.verdict(), Verdict("good", ""))
        self.assertEqual(self.verdict("fair", "Crop it."), Verdict("fair", "Crop it."))

    def test_most_important_first(self) -> None:
        worst: Dict[str, Any] = {"found": ["density"], "minutes": 105, "trims": 200}
        self.assertEqual(self.verdict("poor", "Crop it.", **worst), Verdict("poor", "Crop it."))
        self.assertEqual(self.verdict(**worst), Verdict("poor", "About density. Do this."))
        slow = Verdict("fair", "About 1 hour 45 minutes at the machine.", slow=True)
        self.assertEqual(self.verdict(minutes=105, trims=200), slow)
        self.assertEqual(self.verdict("fair", "Crop it.", minutes=105), slow)
        # an hour is normal for a big design, but it isn't more important than how it looks
        self.assertEqual(self.verdict("fair", "Crop it.", minutes=70), Verdict("fair", "Crop it."))

    def test_many_trims(self) -> None:
        for grade, advice in (("good", ""), ("fair", "Crop it.")):
            result = self.verdict(grade, advice, trims=200)
            assert result
            self.assertEqual(result.grade, "fair")
            self.assertTrue(result.advice.startswith(advice))
            self.assertIn("200 times", result.advice)

    def test_lines_with_another_thread_are_not_pale(self) -> None:
        self.assertEqual(self.verdict("fair", PALE_LINES), Verdict("fair", PALE_LINES))
        self.assertEqual(self.verdict("fair", PALE_LINES, colors={"#ed171f": "#0e1f7c"}), Verdict("good", ""))

    def test_nobody_can_see_it(self) -> None:
        result = self.verdict(found=["hard-to-see"], minutes=105)
        assert result
        self.assertEqual((result.grade, result.slow), ("fair", False))
        self.assertIn("next step", result.advice)
        self.assertEqual(self.verdict("poor", "Crop it.", found=["hard-to-see"]), Verdict("poor", "Crop it."))

    def test_other_checks_say_nothing_about_the_picture(self) -> None:
        self.assertEqual(self.verdict(found=["position", "too-large"]), Verdict("good", ""))

    def test_only_about_a_single_picture(self) -> None:
        (self.folder / "rose.pes").write_bytes(design_bytes(30, 30))
        rose = Item(type="design", file="rose.pes")
        self.assertIsNone(self.verdict(others=[rose]))
        self.assertEqual(self.verdict(others=[replace(rose, hidden=True)]), Verdict("good", ""))


class StiffnessTest(FolderTest):
    def test_more_thread_is_stiffer(self) -> None:
        cotton, baby = get_fabric("cotton"), get_fabric("baby")
        self.assertEqual(stiffness([rows(30, 30, 1.5)], cotton), "soft")
        self.assertEqual(stiffness([rows(60, 60, 0.2)], cotton), "medium")
        self.assertEqual(stiffness([rows(90, 90, 0.2, layers=2)], cotton), "stiff")
        order = ["soft", "medium", "stiff"]
        for spacing in (0.2, 0.3, 0.5, 1.0):
            self.assertLessEqual(order.index(stiffness([rows(80, 80, spacing)], cotton)), order.index(stiffness([rows(80, 80, spacing)], baby)))
