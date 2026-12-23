# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from threading import enumerate as enumerate_threads
from typing import Any, Callable, Dict, List, Tuple
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from lib.utils.threading import ExitThread
from stitchwell import service as service_module
from stitchwell.digitize.picture import HIGHEST
from stitchwell.model import Item, Project
from stitchwell.service import Service, StillWorking
from stitchwell.uploads import Uploads

from .helpers import FolderTest, SlowDigitizer, design_bytes, picture_bytes

# Only a problem takes so long, even on a busy computer
SLOW = 30


class ServiceTest(FolderTest):
    """The service with a converter which only needs time."""
    seconds = 0.0

    def setUp(self) -> None:
        super().setUp()
        self.service = Service(str(self.folder))
        self.digitizer = SlowDigitizer(self.seconds)
        self.use(patch.object(service_module, "digitize", self.digitizer))
        for name in ("rex", "tom"):
            (self.folder / f"{name}.png").write_bytes(picture_bytes((300 + len(name), 200 if name == "rex" else 210)))
        (self.folder / "rose.pes").write_bytes(design_bytes(30, 30))
        self.threads = ThreadPoolExecutor(8)
        self.addCleanup(self.threads.shutdown)

    def use(self, patcher: Any) -> None:
        patcher.start()
        self.addCleanup(patcher.stop)

    def project(self, name: str = "rex", width: float = 40, project_id: str = "a", **changes: Any) -> Project:
        return Project(id=project_id, items=[Item(id=f"{name}-item", type="picture", name=name.title(), file=f"{name}.png", width=width, **changes)])

    def ask(self, project: Project, **options: Any) -> "Future[Dict[str, Any]]":
        return self.threads.submit(self.service.preview_newest, project, **options)

    def wait_for(self, condition: Callable[[], Any], seconds: float = SLOW) -> None:
        end = time.monotonic() + seconds
        while not condition():
            self.assertLess(time.monotonic(), end, "nothing happened")
            time.sleep(0.005)


class OddFilesTest(FolderTest):
    """What people have on their computers, with the real converter: there is a result or one friendly sentence, never an exception."""

    def art(self, mode: str = "RGB", size: Tuple[int, int] = (240, 180), ground: object = "white") -> Image.Image:
        width, height = size
        image = Image.new("RGBA", size, ground)  # type: ignore[arg-type]
        draw = ImageDraw.Draw(image)
        draw.ellipse((0.2 * width, 0.2 * height, 0.8 * width, 0.8 * height), fill=(220, 40, 60, 255))
        draw.rectangle((0.4 * width, 0.4 * height, 0.6 * width, 0.6 * height), fill=(40, 90, 200, 255))
        return image.convert(mode)

    def saved(self, image: Image.Image, image_format: str = "PNG", **options: Any) -> bytes:
        buffer = BytesIO()
        image.save(buffer, image_format, **options)
        return buffer.getvalue()

    def convert(self, name: str, content: bytes, width: float = 40) -> Dict[str, Any]:
        """The only item of the preview, with the number of stitches."""
        received = Uploads(self.folder).receive([(name, content)])
        self.assertEqual([], received.errors, name)
        item = Item(id="a", type="picture", name="Rex", file=received.files[0].id, width=width, settings={"style": "filled"})
        preview = Service(str(self.folder)).preview(Project(id=name, items=[item]))
        self.assertEqual([], preview["items"]["a"]["errors"], name)
        return {**preview["items"]["a"], "stitches": preview["stats"]["stitches"]}

    def test_with_stitches(self) -> None:
        clear = (0, 0, 0, 0)
        turned = Image.Exif()
        turned[0x0112] = 6
        sixteen = np.array(self.art("L")).astype(np.uint16) * 257
        files = {
            "phone.heic": self.saved(self.art(), "HEIF", quality=60), "turned.jpg": self.saved(self.art(), "JPEG", exif=turned),
            "print.jpg": self.saved(self.art("CMYK"), "JPEG"), "scan.png": self.saved(Image.fromarray(sixteen)),
            "gray.png": self.saved(self.art("LA", ground=clear)), "palette.png": self.saved(self.art("RGBA", ground=clear).quantize(16)),
            "moving.gif": self.saved(self.art(), "GIF", save_all=True, append_images=[self.art(ground="yellow")]),
            "web.webp": self.saved(self.art("RGBA", ground=clear), "WEBP"), "print.tif": self.saved(self.art("CMYK"), "TIFF"),
            "old.bmp": self.saved(self.art(), "BMP"), "icon.png": self.saved(self.art(size=(20, 20))),
        }
        for name, content in files.items():
            with self.subTest(name=name):
                item = self.convert(name, content)
                self.assertGreater(item["stitches"], 500)
                self.assertAlmostEqual(item["width"], 40, delta=1)
                self.assertEqual(name == "turned.jpg", item["height"] > 41)

    def test_extreme_sizes(self) -> None:
        for name, size, width in (("wide.png", (5000, 100), 100), ("high.png", (100, 5000), 4), ("big.jpg", (8000, 6000), 30)):
            with self.subTest(name=name):
                item = self.convert(name, self.saved(self.art(size=size), "PNG" if name.endswith("png") else "JPEG"), width)
                self.assertGreater(item["stitches"], 100)
                self.assertLess(item["height"], HIGHEST)

    def test_nothing_in_it(self) -> None:
        for color in ("white", "black", (0, 0, 0, 0)):
            with self.subTest(color=color):
                item = self.convert("empty.png", self.saved(Image.new("RGBA", (200, 150), color)))
                self.assertEqual((0, "poor"), (item["stitches"], item["grade"]))
                self.assertIn("nothing to stitch", item["advice"])

    def test_sentence(self) -> None:
        photo = self.saved(self.art(size=(800, 600)), "JPEG")
        dot = self.saved(self.art(size=(1, 1)))
        for name, content, words in (("doc.pdf", self.saved(self.art(), "PDF"), "PDF files can't be used"), ("dot.png", dot, "too small"),
                                     ("half.jpg", photo[:len(photo) // 2], "damaged"), ("diary.png", b"Dear diary, no picture. " * 20, "damaged"),
                                     ("nothing.png", b"", "empty")):
            with self.subTest(name=name):
                received = Uploads(self.folder).receive([(name, content)])
                self.assertEqual([], received.files)
                self.assertIn(words, received.errors[0]["error"])


class ResultTest(ServiceTest):
    def test_picture(self) -> None:
        preview = self.service.preview(self.project())
        self.assertEqual([block["color"] for block in preview["blocks"]], ["#ed171f", "#0a55a3"])
        item = preview["items"]["rex-item"]
        self.assertEqual((item["width"], item["height"], item["colors"], item["errors"]), (40, 20, ["#ed171f", "#0a55a3"], []))
        self.assertEqual({run["item"] for block in preview["blocks"] for run in block["runs"]}, {"rex-item"})
        self.assertAlmostEqual(preview["stats"]["width"], 40, delta=1)

    def test_only_what_changes_the_shapes_needs_a_conversion(self) -> None:
        self.service.preview(self.project())
        for changes in ({"x": 5.0}, {"rotation": 90.0}, {"colors": {"#ed171f": None}}, {"settings": {"angles": {"#ed171f": 20}}}):
            self.service.preview(self.project(**changes))
        self.assertEqual(len(self.digitizer.calls), 1)
        self.service.preview(self.project(settings={"color_count": 3}))
        self.assertEqual(len(self.digitizer.calls), 2)

    def test_problem_of_one_item_does_not_hide_the_others(self) -> None:
        project = Project(items=[Item(id="lost", type="design", file="lost.pes"), Item(id="rose", type="design", file="rose.pes")])
        with self.assertLogs("stitchwell"):
            items = self.service.preview(project)["items"]
        self.assertEqual(items["lost"]["errors"], ["Its file is missing. Drop it in again and delete this one."])
        self.assertEqual(items["rose"]["errors"], [])

    def test_same_stitches_for_another_project(self) -> None:
        first = self.service.result(self.project())
        project = self.project(project_id="b")
        project.name, project.fabric_color = "Copy", "#1f2a44"
        second = self.service.result(project)
        self.assertIs(second.blocks, first.blocks)
        self.assertEqual((first.stitched.project.name, second.stitched.project), ("Untitled", project))

    def test_notes_change_nothing_about_the_stitches(self) -> None:
        first = self.service.result(self.project())
        project = self.project()
        project.items[0].notes = {"#ed171f": "Rose's red"}
        second = self.service.result(project)
        self.assertIs(second.blocks, first.blocks)
        self.assertEqual(second.stitched.project.items[0].notes, {"#ed171f": "Rose's red"})

    def test_notes_are_not_in_the_file_for_the_machine(self) -> None:
        def written(notes: Dict[str, str]) -> bytes:
            path = self.folder / "written.pes"
            self.service.write(Project(name="Rose", items=[Item(id="rose", type="design", file="rose.pes", notes=notes)]), str(path))
            return path.read_bytes()

        self.assertEqual(written({"#ed171f": "Rose's red", "#0a55a3": "gingham"}), written({}))

    def test_what_things_are_called_in_notes(self) -> None:
        def called(*places: Tuple[str, float, float]) -> List[str]:
            items = [Item(id=f"item{number}", type="design", file="rose.pes", name=name, x=x, y=y) for number, (name, x, y) in enumerate(places)]
            previews = self.service.preview(Project(items=items))["items"].values()
            self.assertEqual([item["called_together"] for item in previews], [f"“{name}”" for name, _x, _y in places])
            return [item["called"] for item in previews]

        self.assertEqual(called(("Tag", 0, 40), ("Scissors", 0, 40), ("Tag", 0, -40)), ["the lower “Tag”", "“Scissors”", "the upper “Tag”"])
        # it is wider than the hoop and gets turned, so left is above
        self.assertEqual(called(("Tag", -70, 0), ("Tag", 70, 0)), ["the upper “Tag” in the hoop", "the lower “Tag” in the hoop"])
        self.assertEqual(called(("Tag", 0, -40), ("Tag", 0, 0), ("Tag", 0, 40)), ["one “Tag”"] * 3)

    def test_which_thread_each_color_has(self) -> None:
        rose = Item(id="rose", type="design", file="rose.pes")
        [color, *others] = self.service.preview(Project(items=[rose]))["items"]["rose"]["threads"].items()
        other = replace(rose, id="other", colors={color[0]: "#008777", **{source: None for source, _thread in others}})
        self.assertEqual(self.service.preview(Project(items=[other]))["items"]["other"]["threads"], {color[0]: "#008777"})

    def test_impossible_sizes(self) -> None:
        text = Item(id="emma", type="text", settings={"text": "Emma", "height": 1300.0})
        for item, words in ((self.project(width=5317).items[0], "too big"), (self.project(width=0.5).items[0], "too small"),
                            (text, "too big"), (replace(text, settings={"text": "Emma", "height": 0.98}), "too small"),
                            (Item(id="bud", type="design", file="rose.pes", width=5000), "too big")):
            with self.subTest(item.type, words=words), self.assertLogs("stitchwell"):
                preview = self.service.preview(Project(items=[item, Item(id="rose", type="design", file="rose.pes")]))
                self.assertIn(words, preview["items"][item.id]["errors"][0])
                self.assertIn(words, preview["checks"][0]["detail"])
                # nothing else is harmed
                self.assertEqual({run["item"] for block in preview["blocks"] for run in block["runs"]}, {"rose"})
        self.assertEqual(self.digitizer.calls, [])


class OriginalTest(FolderTest):
    def test_what_the_design_covers_of_the_picture(self) -> None:
        """The page lays the original exactly under the stitches."""
        (self.folder / "logo.png").write_bytes(picture_bytes())
        (self.folder / "rose.pes").write_bytes(design_bytes(30, 30))
        items = [Item(type="picture", file="logo.png", width=80, settings={"style": "filled"}), Item(type="design", file="rose.pes")]
        preview = Service(str(self.folder)).preview(Project(items=items))
        # the red and the blue shape in picture_bytes
        for found, wanted in zip(preview["items"][items[0].id]["part"], (0.1, 0.1, 0.9, 0.9)):
            self.assertAlmostEqual(wanted, found, delta=0.012)
        self.assertIsNone(preview["items"][items[1].id]["part"])


class NewestRequestTest(ServiceTest):
    seconds = 0.4

    def test_newer_request_stops_the_older_one(self) -> None:
        older = self.ask(self.project(width=40))
        self.wait_for(lambda: self.digitizer.calls)
        newer = self.ask(self.project(width=50))
        self.assertIsInstance(older.exception(SLOW), ExitThread)
        self.assertAlmostEqual(newer.result(SLOW)["stats"]["width"], 50, delta=1)
        # nobody needs the first conversion, so it doesn't keep the computer busy
        self.assertEqual((len(self.digitizer.calls), self.digitizer.finished), (2, 1))

    def test_shared_work_goes_on(self) -> None:
        older = self.ask(self.project())
        self.wait_for(lambda: self.digitizer.calls)
        newer = self.ask(self.project(x=7.0))
        self.assertIsInstance(older.exception(SLOW), ExitThread)
        self.assertAlmostEqual(newer.result(SLOW)["stats"]["bounds"][0], -13, delta=0.6)
        self.assertEqual((len(self.digitizer.calls), self.digitizer.finished), (1, 1))

    def test_many_changes_one_after_another(self) -> None:
        requests: List["Future[Dict[str, Any]]"] = []
        for width in range(40, 56, 2):
            requests.append(self.ask(self.project(width=width)))
            self.wait_for(lambda: len(self.digitizer.calls) == len(requests))
        self.assertAlmostEqual(requests[-1].result(SLOW)["stats"]["width"], 54, delta=1)
        self.assertTrue(all(isinstance(request.exception(SLOW), ExitThread) for request in requests[:-1]))
        self.assertEqual(self.digitizer.finished, 1)
        self.assertEqual(self.service.engine._jobs, {})

    def test_other_projects_go_on(self) -> None:
        requests = [self.ask(self.project(project_id=project_id)) for project_id in ("a", "b", "c")]
        self.assertEqual(len({str(request.result(SLOW)["blocks"]) for request in requests}), 1)
        # and the same picture is converted only once
        self.assertEqual(len(self.digitizer.calls), 1)

    def ask_for_style(self, project: Project, **options: Any) -> "Future[bytes]":
        return self.threads.submit(self.service.style_picture, project, **options)

    def test_picture_of_a_style(self) -> None:
        picture = self.ask_for_style(self.project(settings={"style": "outline"}, colors={"#ed171f": "#ffffff"})).result(SLOW)
        with Image.open(BytesIO(picture)) as image:
            self.assertEqual(image.size, (240, 120))
            self.assertEqual([image.convert("RGB").getpixel((x, 60)) for x in (60, 180)], [(255, 255, 255), (10, 85, 163)])
        # choosing this style next takes no time
        self.service.preview(self.project(settings={"style": "outline"}))
        self.assertEqual(len(self.digitizer.calls), 1)

    def test_pictures_of_styles_never_keep_somebody_waiting(self) -> None:
        style = self.ask_for_style(self.project(settings={"style": "outline"}))
        self.wait_for(lambda: self.digitizer.calls)
        newer = self.ask(self.project(width=50))
        self.assertIsInstance(style.exception(SLOW), ExitThread)
        self.assertTrue(newer.result(SLOW)["blocks"])
        self.assertEqual((len(self.digitizer.calls), self.digitizer.finished), (2, 1))
        # and it ends without delay when the page doesn't want it any more
        style = self.ask_for_style(self.project("tom"), is_gone=lambda: len(self.digitizer.calls) > 2)
        self.assertIsInstance(style.exception(SLOW), ExitThread)
        self.assertEqual((len(self.digitizer.calls), self.digitizer.finished), (3, 1))

    def test_progress(self) -> None:
        project = self.project()
        project.items += self.project("tom").items
        self.assertFalse(self.service.progress("a")["running"])
        request = self.ask(project)
        seen: List[Dict[str, Any]] = []
        while not request.done():
            seen.append(self.service.progress("a"))
            time.sleep(0.01)
        request.result()
        running = [progress for progress in seen if progress["running"]]
        texts = list(dict.fromkeys(progress["text"] for progress in running))
        self.assertIn("Finding the colors of “Rex”", texts)
        self.assertLess(texts.index("Finding the colors of “Rex”"), texts.index("Finding the colors of “Tom”"))
        fractions = [progress["fraction"] for progress in running]
        self.assertEqual(fractions, sorted(fractions))
        first_picture = [progress["fraction"] for progress in running if "Rex" in progress["text"]]
        self.assertLessEqual(max(first_picture), 0.5)
        self.assertGreater(max(fractions), 0.5)
        self.assertEqual(self.service.progress("a")["fraction"], 1)

    def test_page_is_gone(self) -> None:
        with patch.object(service_module, "SECONDS_AFTER_PAGE_LEFT", 0.05):
            request = self.ask(self.project(), is_gone=lambda: True)
            self.assertIsInstance(request.exception(SLOW), ExitThread)
        time.sleep(self.seconds)
        self.assertEqual(self.digitizer.finished, 0)
        self.assertEqual(self.service.engine._jobs, {})

    def test_converter_which_goes_on_after_errors(self) -> None:
        rounds = []

        def digitize(*_: Any) -> None:
            end = time.monotonic() + SLOW
            while time.monotonic() < end:
                try:
                    time.sleep(0.005)
                    rounds.append(1)
                except Exception:
                    # a strange element of an SVG file
                    pass

        with patch.object(self.digitizer, "digitize", digitize), patch.object(service_module, "SECONDS_AFTER_PAGE_LEFT", 0.05):
            job = self.ask(self.project(), is_gone=lambda: len(rounds) > 5)
            self.assertIsInstance(job.exception(SLOW), ExitThread)
            self.wait_for(lambda: not [thread for thread in enumerate_threads() if isinstance(thread, service_module.ItemJob)], 5)

    def test_page_which_only_seems_to_be_gone(self) -> None:
        answers = iter([True, True, False])
        self.assertTrue(self.ask(self.project(), is_gone=lambda: next(answers, False)).result(SLOW)["blocks"])

    def test_page_asks_again_if_it_takes_too_long(self) -> None:
        with patch.object(service_module, "MAX_SECONDS_FOR_ANSWER", 0.1):
            self.assertIsInstance(self.ask(self.project()).exception(SLOW), StillWorking)
        again = self.ask(self.project())
        self.wait_for(lambda: self.service.progress("a")["seconds"] >= 0.1)
        self.assertTrue(again.result(SLOW)["blocks"])
        self.assertEqual((len(self.digitizer.calls), self.digitizer.finished), (1, 1))

    def test_nobody_asks_again(self) -> None:
        with patch.object(service_module, "MAX_SECONDS_FOR_ANSWER", 0.05), patch.object(service_module, "SECONDS_TO_ASK_AGAIN", 0.05):
            self.assertIsInstance(self.ask(self.project()).exception(SLOW), StillWorking)
            self.wait_for(lambda: not self.service.engine._jobs)
        self.assertEqual(self.digitizer.finished, 0)
