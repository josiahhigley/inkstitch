# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import errno
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import Mock, patch

import pystitch
from PIL import Image
from stitchwell import library as library_module
from stitchwell import native
from stitchwell.designs import load_design
from stitchwell.fonts import FONTS
from stitchwell.library import Export, InTrash, Library, LibraryError, NotFound, export, read_project
from stitchwell.model import Item, Project
from stitchwell.service import Service

from .helpers import FolderTest, design_bytes


class LibraryTest(FolderTest):
    def setUp(self) -> None:
        super().setUp()
        self.library = Library(self.folder / "library")
        self.service = Service(str(self.library.uploads.directory))

    def rose(self, width: float = 60, height: float = 80, colors: List[str] = ["#ed171f", "#0a55a3"], name: str = "Rose.pes") -> Item:
        file = self.library.uploads.receive([(name, design_bytes(width, height, colors))]).files[0]
        return Item(type="design", id=name, name="Rose", file=file.id)

    def file_of(self, project_id: str, extension: str = "json") -> Path:
        return self.library.projects / f"{project_id}.{extension}"


class ProjectsTest(LibraryTest):
    def save(self, project_id: str, name: str = "Bib", **changes: Any) -> Dict[str, str]:
        return self.library.save(project_id, {"name": name, "items": [], **changes})

    def names(self, trash: bool = False) -> List[str]:
        return [project["name"] for project in self.library.list_projects(trash)]

    def test_save_and_load(self) -> None:
        data = Project(name="Emma’s bib", items=[self.rose()]).to_dict()
        saved = self.library.save("p1", data)
        self.assertEqual(saved["id"], "p1")
        self.assertRegex(saved["changed"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$")
        self.assertEqual(self.library.load("p1"), {**data, "id": "p1"})
        self.assertEqual(self.library.list_projects(),
                         [{"id": "p1", "name": "Emma’s bib", "changed": saved["changed"], "width": 0.0, "height": 0.0}])

    def test_what_a_newer_version_has_added_stays(self) -> None:
        self.save("p1", sparkles=[1, 2], items=[{"id": "a", "type": "text", "glitter": True}])
        self.assertEqual(self.library.load("p1")["sparkles"], [1, 2])
        self.assertTrue(self.library.load("p1")["items"][0]["glitter"])

    def test_last_change_comes_first(self) -> None:
        for number, project_id in enumerate(("a", "b", "c")):
            self.save(project_id, name=project_id)
            os.utime(self.file_of(project_id), (1e9 + number, 1e9 + number))
        self.assertEqual(self.names(), ["c", "b", "a"])
        self.save("a", name="a, changed")
        self.assertEqual(self.names(), ["a, changed", "c", "b"])
        # saving the same again is no change
        self.save("b", name="b")
        self.assertEqual(self.names(), ["a, changed", "c", "b"])

    def test_nonsense_is_not_saved(self) -> None:
        item = {"id": "a", "type": "text"}
        nonsense: List[Any] = [
            None, [], "x", {"name": 5, "items": []}, {"name": "No items"}, {"hoop": {"width": 0}, "items": []},
            {"fabric_color": "red", "items": []}, {"items": None}, {"items": 3}, {"items": [3]}, {"items": [item, item]},
            {"items": [{**item, "id": str(number)} for number in range(301)]}]
        nonsense += [{"items": [{**item, **changes}]} for changes in (
            {"type": "virus"}, {"type": 5}, {"x": float("nan")}, {"width": -1}, {"colors": {"red": "blue"}}, {"settings": {"height": 1e9}},
            {"settings": {"crop": [1, 0, 0, 1]}})]
        for data in nonsense:
            with self.subTest(str(data)[:60]), self.assertRaises(LibraryError):
                self.library.save("p1", data)
        self.assertEqual(self.names(), [])

    def test_sizes_nobody_can_stitch_are_saved(self) -> None:
        for item in ({"type": "picture", "width": 5000}, {"type": "text", "settings": {"text": "Emma", "height": 1300}},
                     {"type": "text", "settings": {"text": "Emma", "height": 0.98}}):
            with self.subTest(str(item)):
                self.save("p1", items=[{"id": "a", **item}])
                self.assertLessEqual(item.items(), self.library.load("p1")["items"][0].items())

    def test_too_many_items(self) -> None:
        with self.assertRaisesRegex(LibraryError, "More than 300 things"):
            self.save("p1", items=[{"id": str(number), "type": "text"} for number in range(301)])

    def test_project_of_a_newer_version(self) -> None:
        content = json.dumps({"id": "p1", "name": "Later", "items": [{"id": "a", "type": "applique"}]})
        self.file_of("p1").write_text(content)
        with self.assertRaisesRegex(LibraryError, "newer Stitchwell"):
            self.library.load("p1")
        # it is still there for the newer version
        self.assertEqual((self.names(), self.file_of("p1").read_text()), (["Later"], content))

    def test_font_of_a_newer_version(self) -> None:
        """Somebody goes back to the version before.  The letters must not be stitched in another font without a word."""
        self.save("p1", items=[{"id": "a", "type": "text", "settings": {"text": "Leo", "font": "nick_ainley"}}])
        self.library.save_settings({"last_project": "p1"})
        with patch.object(library_module, "KNOWN_FONTS", library_module.KNOWN_FONTS - {"nick_ainley"}):
            content = self.file_of("p1").read_text()
            with self.assertRaisesRegex(LibraryError, "newer Stitchwell"):
                self.library.load("p1")
            with self.assertRaisesRegex(LibraryError, "newer Stitchwell"):
                read_project(json.loads(content))
            # everything else works as if it were not there
            self.save("p2", name="Emma’s bib")
            self.assertEqual(sorted(self.names()), ["Bib", "Emma’s bib"])
            self.library.draw_pictures()
            self.library.delete("p1")
            self.library.restore("p1")
            self.assertEqual(self.file_of("p1").read_text(), content)
        self.assertEqual(self.library.load("p1")["items"][0]["settings"]["font"], "nick_ainley")

    def test_every_font_can_be_opened(self) -> None:
        for font in ("", *(font.id for font in FONTS)):
            self.save("p1", items=[{"id": "a", "type": "text", "settings": {"text": "Leo", "font": font}}])
            self.assertEqual(self.library.load("p1")["items"][0]["settings"]["font"], font)
        # nobody has chosen a font for a picture
        self.save("p1", items=[{"id": "a", "type": "picture", "file": f"{'0' * 32}.png", "settings": {"font": "later"}}])
        self.assertEqual(len(self.library.load("p1")["items"]), 1)

    def test_what_can_not_be_saved_again_is_not_opened(self) -> None:
        for content in ('{"name": "Bib", "items": null}', '{"name": "Bib"}'):
            with self.subTest(content):
                self.file_of("p1").write_text(content)
                with self.assertRaisesRegex(LibraryError, "damaged"):
                    self.library.load("p1")
                self.assertEqual(self.file_of("p1").read_text(), content)

    def test_steps_of_an_applique(self) -> None:
        """Which thread a step has, and before which one something is stitched"""
        values = {"colors": {"#ffffff": "#c8a030", "#ffffff/2": None, "#ffffff/12": "#ed171f"}, "before_step": 3}
        self.save("p1", items=[{"id": "a", "type": "design", "file": f"{'0' * 32}.pes", **values}])
        [item] = self.library.load("p1")["items"]
        self.assertEqual({key: item[key] for key in values}, values)
        for wrong in ({"before_step": "3"}, {"before_step": True}, {"colors": {"#ffffff/": None}}, {"colors": {"#ffffff/x": 1}}):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(LibraryError, "damaged"):
                self.save("p2", items=[{"id": "a", "type": "design", "file": f"{'0' * 32}.pes", **wrong}])

    def test_notes(self) -> None:
        values = {"id": "a", "type": "design", "file": f"{'0' * 32}.pes"}
        notes = {"#ffffff": "gingham, not the cream", "#ffffff/2": "Rose’s <red> & “gold”"}
        self.save("p1", items=[{**values, "notes": notes}])
        self.assertEqual(self.library.load("p1")["items"][0]["notes"], notes)
        # from before there were notes
        self.save("p2", items=[values])
        self.assertEqual(Project.from_dict(self.library.load("p2")).items[0].notes, {})
        for wrong in ({"#ffffff": 3}, {"#ffffff": None}, {"white": "cream"}, {"#ffffff/x": "cream"}, {"#ffffff": "x" * 501}, ["cream"], "cream"):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(LibraryError, "damaged"):
                self.save("p3", items=[{**values, "notes": wrong}])

    def test_ids_from_outside(self) -> None:
        outside = self.folder / "secret.json"
        outside.write_text("{}")
        for project_id in ("../secret", "..", "", "a/b", "a\\b", "a.b", "a\0", "é", "x" * 65, "secret\n"):
            for action in (self.library.load, self.save, self.library.delete, self.library.restore, self.library.picture):
                with self.subTest(project_id), self.assertRaises(NotFound):
                    action(project_id)
        self.assertEqual(outside.read_text(), "{}")

    def test_trash(self) -> None:
        self.save("p1")
        self.file_of("p1", "png").write_bytes(b"picture")
        self.save("p10", name="Other")
        self.library.delete("p1")
        self.assertEqual((self.names(), self.names(trash=True)), (["Other"], ["Bib"]))
        with self.assertRaises(NotFound):
            self.library.load("p1")
        # the page may still want to save something
        with self.assertRaises(InTrash):
            self.save("p1", name="Late")
        self.assertEqual(self.library.picture("p1").read_bytes(), b"picture")
        self.library.restore("p1")
        self.library.restore("p1")
        self.assertEqual((sorted(self.names()), self.names(trash=True)), (["Bib", "Other"], []))
        self.assertTrue(self.file_of("p1", "png").exists())
        with self.assertRaises(NotFound):
            self.library.delete("p2")

    def test_damaged_project(self) -> None:
        self.save("p1", name="First")
        self.save("p1", name="Second")
        for content in (b"", b'{"name": "Seco', b"\0" * 100, b"[]"):
            with self.subTest(content[:20]):
                self.file_of("p1").write_bytes(content)
                with self.assertLogs("stitchwell"):
                    self.assertEqual(self.library.load("p1")["name"], "First")
                # it is repaired, and what was left of it is kept
                self.assertEqual(json.loads(self.file_of("p1").read_bytes())["name"], "First")
                self.assertIn(content, [path.read_bytes() for path in self.library.damaged.iterdir()])
        self.file_of("p1").unlink()
        with self.assertLogs("stitchwell"):
            self.assertEqual(self.names(), ["First"])

    def test_damaged_project_without_a_version_before(self) -> None:
        self.save("p1")
        self.save("p2", name="Fine")
        self.file_of("p1").write_bytes(b"{")
        self.assertEqual(self.names(), ["Fine"])
        with self.assertRaises(NotFound):
            self.library.load("p1")
        self.assertEqual([path.read_bytes() for path in self.library.damaged.iterdir()], [b"{"])
        # it doesn't disappear without a word, but once is enough
        self.assertIn("One project", self.library.told_about_lost_projects())
        self.assertEqual((self.names(), self.library.told_about_lost_projects()), (["Fine"], ""))

    def test_nothing_is_lost_if_saving_fails(self) -> None:
        self.save("p1", name="First")
        with patch("os.replace", side_effect=OSError(errno.ENOSPC, "full")), self.assertRaises(OSError):
            self.save("p1", name="Second")
        self.assertEqual(self.library.load("p1")["name"], "First")
        self.assertEqual([path for path in self.library.projects.iterdir() if path.suffix not in (".json", ".bak")], [])

    def test_settings(self) -> None:
        self.assertEqual(self.library.settings(), {})
        self.library.save_settings({"fabric": "towel"})
        self.assertEqual(Library(self.library.folder).settings(), {"fabric": "towel"})
        with self.assertRaises(LibraryError):
            self.library.save_settings([1])
        with self.assertRaises(LibraryError):
            self.library.save_settings({"a": "x" * 2_000_000})
        (self.library.folder / "settings.json").write_text("{")
        self.assertEqual(self.library.settings(), {})

    def test_picture_of_a_project(self) -> None:
        project = Project(id="p1", items=[self.rose()])
        with self.assertRaises(NotFound):
            self.library.picture("p1")
        self.library.stitched("p1", self.service.result(project))
        # it isn't saved yet, so there is nothing to draw
        self.library.draw_pictures()
        self.assertFalse(self.file_of("p1", "png").exists())
        self.library.save("p1", project.to_dict())
        self.assertEqual(self.library.list_projects()[0]["width"], 60)
        self.library.draw_pictures()
        self.assertTrue(self.file_of("p1", "png").read_bytes().startswith(b"\x89PNG"))
        # after a restart
        shown = Library(self.library.folder).list_projects()[0]
        self.assertEqual((shown["width"], shown["height"]), (60, 80))

    def corner(self) -> str:
        """The color of the fabric in the picture."""
        with Image.open(self.library.picture("p1")) as image:
            return "#{:02x}{:02x}{:02x}".format(*image.convert("RGB").getpixel((0, 0)))

    def test_picture_has_the_color_of_the_fabric(self) -> None:
        project = Project(id="p1", items=[self.rose()])
        self.library.stitched("p1", self.service.result(project))
        self.library.save("p1", project.to_dict())
        light = self.corner()
        # the page asks for no new stitches
        project.fabric_color = "#1f2a44"
        self.library.save("p1", project.to_dict())
        dark = self.corner()
        self.assertGreater(int(light[1:3], 16), 200)
        self.assertLess(int(dark[1:3], 16), 60)
        # also if the new stitches come from the cache, and before the first picture was drawn
        project.fabric_color = "#e6e2d9"
        self.library.stitched("p1", self.service.result(project))
        self.library.save("p1", project.to_dict())
        self.assertEqual(self.corner(), light)

    def test_picture_is_only_drawn_when_something_has_changed(self) -> None:
        project = Project(id="p1", items=[self.rose()])
        self.library.stitched("p1", self.service.result(project))
        self.library.save("p1", project.to_dict())
        with patch.object(library_module, "picture_of", return_value=b"") as draw:
            self.library.draw_pictures()
            self.library.save("p1", {**project.to_dict(), "name": "Another name"})
            self.library.draw_pictures()
            self.library.picture("p1")
        self.assertEqual(draw.call_count, 1)

    def test_picture_is_drawn_later_if_the_disk_is_full(self) -> None:
        project = Project(id="p1", items=[self.rose()])
        self.library.save("p1", project.to_dict())
        self.library.stitched("p1", self.service.result(project))
        with patch.object(library_module, "write_atomically", side_effect=OSError(errno.ENOSPC, "full")), self.assertRaises(OSError):
            self.library.draw_pictures()
        self.library.draw_pictures()
        self.assertTrue(self.file_of("p1", "png").exists())

    def test_stitches_of_many_projects_are_not_kept(self) -> None:
        for number in range(12):
            project = Project(id=f"p{number}", items=[self.rose()])
            self.library.stitched(project.id, self.service.result(project))
            # every second one is only tried out
            if number % 2:
                self.library.save(project.id, project.to_dict())
                self.library.draw_pictures()
        self.assertLessEqual(len(self.library._stitched), library_module.MAX_WAITING_PICTURES)
        self.assertIn("p11", self.library._stitched)
        self.assertEqual(len(list(self.library.projects.glob("*.png"))), 6)

    def test_size_is_known_while_the_picture_is_drawn(self) -> None:
        project = Project(id="p1", items=[self.rose()])
        self.library.stitched("p1", self.service.result(project))
        self.library.save("p1", project.to_dict())
        widths = []

        def draw(*_: Any) -> bytes:
            widths.append(self.library.list_projects()[0]["width"])
            return b""

        with patch.object(library_module, "picture_of", draw):
            self.library.draw_pictures()
        widths.append(self.library.list_projects()[0]["width"])
        self.assertEqual(widths, [60, 60])


class CleaningTest(LibraryTest):
    def setUp(self) -> None:
        super().setUp()
        self.items = {}
        for number, name in enumerate(("used", "deleted", "before", "unused")):
            self.items[name] = self.rose(20 + number, 20, name=f"{name}.pes")
        for path in self.library.uploads.directory.iterdir():
            os.utime(path, (1e9, 1e9))
        for path in (self.library.uploads.directory / "info").iterdir():
            os.utime(path, (1e9, 1e9))

    def save(self, project_id: str, *names: str) -> None:
        self.library.save(project_id, Project(items=[self.items[name] for name in names]).to_dict())

    def left(self) -> List[str]:
        return [name for name, item in self.items.items() if (self.library.uploads.directory / item.file).exists()]

    def test_only_what_no_project_needs(self) -> None:
        self.save("p1", "used", "before")
        self.save("p1", "used")
        self.save("p2", "deleted")
        self.library.delete("p2")
        self.library.remove_unused_files()
        self.assertEqual(self.left(), ["used", "deleted", "before"])

    def test_nothing_if_a_project_can_not_be_read(self) -> None:
        self.save("p1", "used")
        self.file_of("p1").write_bytes(b"{")
        self.assertEqual(self.library.remove_unused_files(), [])
        # it isn't a project any more after this
        self.library.list_projects()
        self.assertEqual(self.library.remove_unused_files(), [])
        self.assertEqual(len(self.left()), 4)


class ExportTest(LibraryTest):
    """Files for the machine, on a folder which stands in for a stick."""

    def setUp(self) -> None:
        super().setUp()
        self.downloads = self.folder / "Downloads"
        self.stick = self.folder / "BROTHER"
        self.stick.mkdir()
        self.drives = [native.Drive(str(self.stick), "BROTHER", 7000)]
        self.ejected: List[List[str]] = []
        for patcher in (patch.dict(os.environ, {"STITCHWELL_DOWNLOADS": str(self.downloads)}),
                        patch.object(native, "drives", lambda: self.drives), patch.object(native, "clean_and_eject", self.eject)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def eject(self, drive: native.Drive, written: List[str]) -> bool:
        self.assertEqual(drive.id, str(self.stick))
        self.ejected.append(written)
        return True

    def export(self, project: Optional[Project] = None, name: str = "Emma's bib", drive: Optional[str] = "stick") -> Export:
        project = project or Project(id="p1", items=[self.rose()])
        return export(self.library, self.service, project, name, str(self.stick) if drive == "stick" else drive)

    def assert_refused(self, words: str, **options: Any) -> None:
        with self.assertRaises(LibraryError) as context:
            self.export(**options)
        self.assertIn(words, str(context.exception))
        self.assertEqual(self.ejected, [])

    def on_stick(self) -> List[str]:
        return sorted(path.name for path in self.stick.iterdir()) if self.stick.is_dir() else []

    def test_stick(self) -> None:
        made = self.export()
        self.assertEqual(made.to_dict(), {"file": "Emmas-bib.pes", "place": "BROTHER", "safe_to_unplug": True, "note": ""})
        # at the top level, where the machine looks for it
        self.assertEqual(self.on_stick(), ["Emmas-bib.pes"])
        self.assertEqual(self.ejected, [[str(self.stick / "Emmas-bib.pes")]])
        design = load_design(str(self.stick / "Emmas-bib.pes"))
        self.assertEqual((round(design.width), round(design.height), design.colors), (60, 80, ["#ed171f", "#0a55a3"]))
        # another program sees the same
        pattern = pystitch.read(str(self.stick / "Emmas-bib.pes"))
        self.assertEqual([thread.hex_color() for thread in pattern.threadlist], ["#ed171f", "#0a55a3"])
        self.assertEqual(design.stitches, self.service.result(Project(items=[self.rose()])).stats.stitches)
        # and the library has it when the stick is gone
        self.assertEqual(made.copy.read_bytes(), made.path.read_bytes())

    def test_downloads(self) -> None:
        made = self.export(drive=None)
        self.assertEqual((made.place, made.safe_to_unplug, made.path), ("Downloads", False, self.downloads / "Emmas-bib.pes"))
        self.assertEqual((self.on_stick(), self.ejected), ([], []))

    def test_nothing_is_overwritten(self) -> None:
        (self.stick / "EMMAS-BIB.PES").write_bytes(b"something else")
        self.assertEqual(self.export().file, "Emmas-bib-2.pes")
        self.assertIn("There already was another", self.export(Project(id="p2", items=[self.rose(50)])).note)
        self.assertEqual(self.on_stick(), ["EMMAS-BIB.PES", "Emmas-bib-2.pes", "Emmas-bib-3.pes"])
        self.assertEqual((self.stick / "EMMAS-BIB.PES").read_bytes(), b"something else")
        # the same design again
        self.assertEqual((self.export().file, self.export().note), ("Emmas-bib-2.pes", "The same file was already there."))
        self.assertEqual(len(self.on_stick()), 3)

    def test_long_and_strange_names(self) -> None:
        for name in ("Grandma's 80th birthday tablecloth with roses", "🌸🌸", "../../evil", "COM1", "Zoë & Jürgen", " .hidden", "a/b:c"):
            with self.subTest(name):
                file = self.export(name=name).file
                self.assertRegex(file, r"^[A-Za-z0-9][A-Za-z0-9_-]{0,23}\.pes$")
                self.assertTrue((self.stick / file).is_file())
        self.assertTrue(all(path.parent == self.stick for path in self.folder.rglob("*.pes") if self.library.folder not in path.parents))

    def test_only_sideways(self) -> None:
        made = self.export(Project(id="p1", items=[self.rose(170, 100)]))
        self.assertIn("turned: its top points to the right side", made.note)
        design = load_design(str(made.path))
        self.assertEqual((round(design.width), round(design.height)), (100, 170))

    def test_what_can_not_be_stitched(self) -> None:
        self.assert_refused("nothing to stitch", project=Project(id="p1"))
        self.assert_refused("hoop", project=Project(id="p1", items=[self.rose(200, 200)]))
        self.assertEqual(self.on_stick(), [])

    def test_stick_which_is_not_there(self) -> None:
        self.drives = []
        self.assert_refused("isn't plugged in any more")

    def test_stick_with_a_problem(self) -> None:
        self.drives[0].ok, self.drives[0].problem = False, "This stick is full."
        self.assert_refused("This stick is full.")

    def test_the_only_stick_is_taken(self) -> None:
        self.assertEqual(self.export(drive="").place, "BROTHER")
        self.drives.append(native.Drive("/other", "OTHER", 7000))
        self.ejected.clear()
        self.assert_refused("isn't plugged in", drive="")

    def test_removed_too_early(self) -> None:
        with self.when_writing(lambda: shutil.rmtree(self.stick)):
            self.assert_refused("removed too early")

    def test_removed_before_anything_was_written(self) -> None:
        shutil.rmtree(self.stick)
        self.assert_refused("removed too early")

    def test_full(self) -> None:
        with patch.object(shutil, "disk_usage", return_value=shutil._ntuple_diskusage(8000, 8000, 100)):
            self.assert_refused("BROTHER is full.")
            with self.assertRaisesRegex(LibraryError, "Your disk is full"):
                self.export(drive=None)
        self.assertEqual(self.on_stick(), [])

    def test_errors_of_the_stick(self) -> None:
        for number, words in ((errno.ENOSPC, "BROTHER is full"), (errno.EROFS, "BROTHER is locked"), (errno.EACCES, "not allowed to save in BROTHER"),
                              (errno.EIO, "removed too early"), (errno.EINVAL, "could not be saved on BROTHER")):
            with self.subTest(words), self.when_writing(Mock(side_effect=OSError(number, "problem"))):
                self.assert_refused(words)
                self.assertEqual(self.on_stick(), [])

    def when_writing(self, action: Callable[[], Any]) -> Any:
        """Something happens to the stick when a file has nearly been written."""
        real = os.fsync

        def fsync(file: int) -> None:
            real(file)
            if os.fstat(file).st_ino in [path.stat().st_ino for path in self.stick.iterdir()]:
                action()

        return patch("os.fsync", fsync)

    def test_stick_which_forgets(self) -> None:
        with patch.object(library_module, "_read_from_disk", return_value=b"rubbish"):
            self.assert_refused("The file on BROTHER has errors")
        self.assertEqual(self.on_stick(), [])

    def test_file_which_is_not_what_was_shown(self) -> None:
        with patch.object(library_module, "pes_bytes", return_value=design_bytes(60, 80, ["#ed171f"])), self.assertLogs("stitchwell"):
            self.assert_refused("Something went wrong while making the file")
        self.assertEqual(self.on_stick(), [])

    def test_stick_which_can_not_be_ejected(self) -> None:
        with patch.object(native, "clean_and_eject", side_effect=RuntimeError("busy")), self.assertLogs("stitchwell"):
            made = self.export()
        self.assertFalse(made.safe_to_unplug)
        self.assertEqual(self.on_stick(), ["Emmas-bib.pes"])

    def test_removed_before_it_was_ejected(self) -> None:
        content = []

        def remove(_drive: native.Drive, written: List[str]) -> bool:
            content.append(Path(written[0]).read_bytes())
            shutil.rmtree(self.stick)
            return False

        with patch.object(native, "clean_and_eject", remove), self.assertRaisesRegex(LibraryError, "removed too early.*once more"):
            self.export()
        # she does what the message says, and the file has survived
        self.stick.mkdir()
        (self.stick / "Emmas-bib.pes").write_bytes(content[0])
        made = self.export()
        self.assertEqual((made.file, made.safe_to_unplug), ("Emmas-bib.pes", True))


class ReadProjectTest(FolderTest):
    def test_real_project(self) -> None:
        settings = {"text": "Emma", "font": "venezia", "height": 12.5, "curve": "arch", "crop": None, "angles": {"#ff0000": 45}}
        project = Project(name="Emma", items=[Item(type="text", settings=settings, colors={"#ff0000": None})])
        self.assertEqual(read_project(json.loads(json.dumps(project.to_dict()))), project)

    def test_time_for_a_big_project(self) -> None:
        project = Project(items=[Item(type="text", settings={"text": "x" * 500}) for _number in range(300)]).to_dict()
        start = time.monotonic()
        read_project(project)
        self.assertLess(time.monotonic() - start, 0.5)
