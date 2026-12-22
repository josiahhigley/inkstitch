# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import hashlib
from typing import Any, Dict, List

import numpy as np

from stitchwell.checks import NO_COLORS, stiffness
from stitchwell.fabrics import get_fabric
from stitchwell.machine import MachineBlock, MachineRun
from stitchwell.model import HOOPS, Item, Project
from stitchwell.service import Service

from .helpers import FolderTest, design_bytes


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

    def fixed(self, check_id: str, *items: Item, **project: Any) -> List[str]:
        """What is left after using the fix."""
        check = next(check for check in self.checks(*items, **project) if check["id"] == check_id)
        self.assertTrue(check["fix"]["label"])
        by_id = {item.id: item for item in items}
        for change in check["fix"]["changes"]:
            item = by_id[change["item"]]
            if change["key"].startswith("settings."):
                item.settings[change["key"][9:]] = change["value"]
            else:
                setattr(item, change["key"], change["value"])
        return self.ids(*items, **project)

    def test_normal_design_has_no_message(self) -> None:
        self.assertEqual(self.ids(self.design(60, 60, ["#ed171f", "#0a55a3"], spacing=0.4)), [])
        self.assertEqual(self.ids(Item(type="text", settings={"text": "Emma", "height": 20})), [])

    def test_empty_hoop(self) -> None:
        self.assertEqual(self.ids(), [])
        self.assertEqual(self.ids(Item(type="text", settings={"text": ""})), [])

    def test_too_large(self) -> None:
        self.assertEqual(self.fixed("too-large", self.design(150, 200, item={"x": 20})), ["resized"])
        # not for several things: they would change without being asked for
        check = self.checks(self.design(150, 200), self.design(20, 20, name="b"))[0]
        self.assertEqual((check["id"], check["fix"]), ("too-large", None))
        self.assertEqual(self.checks(self.design(110, 90), hoop=HOOPS[1])[0]["id"], "too-large")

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

    def test_small_text(self) -> None:
        text = Item(type="text", settings={"text": "Emma", "height": 5})
        self.assertEqual(self.fixed("small-text", text, fabric="towel"), [])
        self.assertEqual(text.settings["height"], 10)

    def test_cap(self) -> None:
        self.assertIn("cap-height", self.ids(self.design(60, 60), fabric="cap"))
        self.assertNotIn("cap-height", self.ids(self.design(60, 44), fabric="cap"))
        self.assertNotIn("cap-height", self.fixed("cap-height", self.design(60, 48), fabric="cap"))

    def test_stabilizer(self) -> None:
        item = self.design(90, 90, spacing=0.2)
        self.assertEqual(self.ids(item, fabric="cotton"), [])
        check = next(check for check in self.checks(item, fabric="baby") if check["id"] == "stabilizer")
        self.assertEqual(check["level"], "tip")
        self.assertIn("layers of iron-on mesh", check["detail"])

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

    def test_density(self) -> None:
        self.assertEqual(self.ids(self.design(40, 40, ["#ed171f"], spacing=0.2)), [])
        self.assertIn("density", self.ids(self.design(40, 40, ["#ed171f", "#000000", "#ffff00", "#0a55a3"], spacing=0.2)))

    def test_missing_file(self) -> None:
        [check] = self.checks(Item(type="design", name="Rose", file="gone.pes"))
        self.assertEqual((check["id"], check["level"], check["title"]), ("item-error", "error", "“Rose” has a problem"))
        self.assertEqual(check["detail"], "The original file is missing.")

    def test_problems_are_explained_without_words_of_programmers(self) -> None:
        def broken(*_args: Any) -> None:
            raise ValueError("operands could not be broadcast together with shapes (3,) (4,)")

        self.service.engine.digitize = broken  # type: ignore[assignment]
        with self.assertLogs("stitchwell.service"):
            [check] = self.checks(Item(type="picture", name="Rex", file="a.png"))
        self.assertIn("could not be turned into stitches", check["detail"])
        self.assertNotIn("broadcast", check["detail"])


class StiffnessTest(FolderTest):
    def test_more_thread_is_stiffer(self) -> None:
        cotton, baby = get_fabric("cotton"), get_fabric("baby")
        self.assertEqual(stiffness([rows(30, 30, 1.5)], cotton), "soft")
        self.assertEqual(stiffness([rows(60, 60, 0.2)], cotton), "medium")
        self.assertEqual(stiffness([rows(90, 90, 0.2, layers=2)], cotton), "stiff")
        order = ["soft", "medium", "stiff"]
        for spacing in (0.2, 0.3, 0.5, 1.0):
            self.assertLessEqual(order.index(stiffness([rows(80, 80, spacing)], cotton)), order.index(stiffness([rows(80, 80, spacing)], baby)))
