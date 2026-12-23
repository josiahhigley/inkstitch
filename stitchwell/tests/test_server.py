# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import json
import logging
import os
import re
import socket
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPResponse
from io import BytesIO
from pathlib import Path
from threading import Thread
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

from PIL import Image
from werkzeug.serving import make_server

from stitchwell import native, server
from stitchwell import service as service_module
from stitchwell.model import Item, Project

from .helpers import SlowDigitizer, design_bytes, picture_bytes, zip_bytes

# Only a problem takes so long, even on a busy computer
SLOW = 30


class Answer:
    def __init__(self, response: HTTPResponse):
        self.status = response.status
        self.headers = response.headers
        self.content = response.read()

    @property
    def json(self) -> Any:
        return json.loads(self.content)


class ServerTest(TestCase):
    """Talks to a real server like the page does."""

    port: int
    token: str
    folder: Path

    @classmethod
    def setUpClass(cls) -> None:
        directory = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(directory.cleanup)
        cls.folder = Path(directory.name)
        logger = logging.getLogger("werkzeug")
        cls.addClassCleanup(logger.setLevel, logger.level)
        logger.setLevel(logging.WARNING)
        for patcher in (patch.object(server, "SECONDS_UNTIL_PICTURES", 0.01),
                        patch.dict(os.environ, {"STITCHWELL_DOWNLOADS": str(cls.folder / "Downloads")})):
            patcher.start()
            cls.addClassCleanup(patcher.stop)
        app = server.create_app(cls.folder / "library")
        cls.token = app.extensions["stitchwell"].token
        http = make_server("127.0.0.1", 0, app, threaded=True)
        cls.port = http.server_port
        Thread(target=http.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        cls.addClassCleanup(http.server_close)
        cls.addClassCleanup(http.shutdown)

    def use(self, patcher: Any) -> None:
        patcher.start()
        self.addCleanup(patcher.stop)

    def call(self, method: str, path: str, body: Any = None, headers: Dict[str, Optional[str]] = {}) -> Answer:
        """Headers which are None are not sent."""
        all_headers: Dict[str, Optional[str]] = {"X-Token": self.token, "Origin": f"http://127.0.0.1:{self.port}", **headers}
        if body is not None and not isinstance(body, bytes):
            body = json.dumps(body).encode()
        connection = HTTPConnection("127.0.0.1", self.port, timeout=SLOW)
        try:
            connection.request(method, path, body, {name: value for name, value in all_headers.items() if value is not None})
            return Answer(connection.getresponse())
        finally:
            connection.close()

    def ok(self, method: str, path: str, body: Any = None) -> Any:
        answer = self.call(method, path, body)
        self.assertEqual(answer.status, 200, answer.content[:300])
        return answer.json

    def assert_error(self, answer: Answer, status: int, words: str = "") -> None:
        self.assertEqual(answer.status, status, answer.content[:300])
        self.assertEqual(list(answer.json), ["error"])
        self.assertRegex(answer.json["error"], r"^[A-Z].*[.]$")
        self.assertIn(words, answer.json["error"])

    def upload(self, *files: Tuple[str, bytes]) -> Answer:
        limit = uuid4().hex
        body = b"".join(f'--{limit}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n\r\n'.encode() + content + b"\r\n"
                        for name, content in files) + f"--{limit}--\r\n".encode()
        return self.call("POST", "/api/files", body, {"Content-Type": f"multipart/form-data; boundary={limit}"})

    def project(self, files: Sequence[Tuple[str, bytes]], project_id: str = "", **item: Any) -> Dict[str, Any]:
        items = [Item(id=f"item{number}", type=file["type"], name=file["name"], file=file["id"], **item)
                 for number, file in enumerate(self.upload(*files).json["files"])]
        return Project(id=project_id or uuid4().hex, name="Emma's bib", items=items).to_dict()

    def design(self, width: float = 60, height: float = 80, **options: Any) -> Dict[str, Any]:
        return self.project([("Rose.pes", design_bytes(width, height, ["#ed171f", "#0a55a3"]))], **options)


class ProtectionTest(ServerTest):
    def test_page(self) -> None:
        answer = self.call("GET", "/", headers={"X-Token": None, "Origin": None})
        self.assertEqual((answer.status, answer.headers["Cache-Control"]), (200, "no-store"))
        self.assertIn(f'<meta name="token" content="{self.token}">', answer.content.decode())
        self.assertIn("default-src 'self'", answer.headers["Content-Security-Policy"])
        script = self.call("GET", "/js/app.js", headers={"X-Token": None})
        self.assertEqual((script.status, script.headers["Content-Type"].split(";")[0]), (200, "text/javascript"))

    def test_only_with_token(self) -> None:
        for path in ("/api/app", "/api/projects", "/api/fonts", "/api/nothing"):
            for token in (None, "", "wrong", self.token[:-1], "é"):
                with self.subTest(path, token=token):
                    self.assert_error(self.call("GET", path, headers={"X-Token": token and token.encode().decode("latin-1")}), 403)
        self.assertEqual(self.call("GET", f"/api/app?token={self.token}", headers={"X-Token": None}).status, 200)

    def test_other_web_pages(self) -> None:
        # another page whose name leads to this computer
        for path in ("/", "/js/app.js", "/api/app"):
            for host in ("evil.example", f"evil.example:{self.port}", "127.0.0.1", "127.0.0.1:1", f"127.0.0.1.evil.example:{self.port}"):
                with self.subTest(path, host=host):
                    self.assert_error(self.call("GET", path, headers={"Host": host}), 403)
        for origin in ("http://evil.example", "null", "", f"https://127.0.0.1:{self.port}", "http://127.0.0.1:1"):
            with self.subTest(origin):
                self.assert_error(self.call("PUT", "/api/settings", {}, headers={"Origin": origin}), 403)
        self.assertEqual(self.call("GET", "/api/app", headers={"Host": f"localhost:{self.port}", "Origin": None}).status, 200)

    def test_files_of_the_computer_stay_secret(self) -> None:
        (self.folder / "library" / "settings.json").write_text('{"secret": 1}')
        for path in ("/../server.py", "/%2e%2e/server.py", "/..%2fserver.py", "/js/../../server.py", "//etc/passwd", "/%2fetc/passwd",
                     "/js/..%5c..%5cserver.py", "/js", "/js/", "/a%00b",
                     "/api/files/..%2f..%2fsettings.json", "/api/files/../../settings.json/picture", "/api/files/..%2f..%2fsettings.json/thumbnail",
                     "/api/projects/..%2fsettings", "/api/projects/..%2fsettings/thumbnail", "/api/fonts/..%2f..%2fserver.py/sample"):
            with self.subTest(path):
                answer = self.call("GET", path)
                self.assertNotIn(b"import", answer.content)
                self.assertNotIn(b"secret", answer.content)
                self.assertNotIn(b"root:", answer.content)
                if "fonts" not in path:
                    self.assertIn(answer.status, (400, 404))

    def test_what_does_not_exist(self) -> None:
        self.assert_error(self.call("GET", "/api/nothing"), 404)
        self.assert_error(self.call("GET", "/nothing.js"), 404)
        self.assert_error(self.call("DELETE", "/api/app"), 405)

    def test_too_much(self) -> None:
        self.assert_error(self.call("PUT", "/api/settings", {"a": "x" * 6_000_000}), 413)
        with patch.object(server, "MAX_UPLOAD_BYTES", 100_000):
            self.assert_error(self.upload(("a.png", bytes(5_000_000))), 413, "too big")

    def test_nonsense(self) -> None:
        for method, path in (("POST", "/api/stitch"), ("PUT", "/api/projects/a"), ("POST", "/api/export"), ("POST", "/api/sheet"),
                             ("PUT", "/api/settings")):
            for body in (b"", b"{", b"\xff\xfe", b"[1, 2]", b'"x"', b"null", b"NaN", b"[" * 100_000):
                with self.subTest(path, body=body[:10]):
                    self.assert_error(self.call(method, path, body), 400)

    def test_unexpected_problems_are_not_shown(self) -> None:
        with patch.object(native, "drives", side_effect=RuntimeError("0x1234")), self.assertLogs("stitchwell"):
            answer = self.call("GET", "/api/drives")
        self.assert_error(answer, 500, "Something went wrong")
        with patch.object(native, "drives", side_effect=OSError(28, "No space left on device")), self.assertLogs("stitchwell"):
            self.assert_error(self.call("GET", "/api/drives"), 500, "Your disk is full.")


class ContractTest(ServerTest):
    """What is written in README.md."""

    def test_app(self) -> None:
        info = self.ok("GET", "/api/app")
        self.assertEqual(info["name"], "Stitchwell")
        self.assertEqual(info["hoops"][0], {"id": "5x7", "name": "5 × 7 in", "width": 130, "height": 180})
        self.assertLessEqual({"id", "name", "stabilizer", "topping", "needle", "hooping", "min_letter_height", "color"}, set(info["fabrics"][0]))
        self.assertEqual((len(info["threads"]), set(info["threads"][0])), (61, {"name", "number", "color"}))
        self.assertLessEqual({"jpg", "png", "heic", "svg"}, set(info["picture_extensions"]))
        self.assertLessEqual({"pes", "dst", "jef", "exp"}, set(info["design_extensions"]))
        self.assertEqual((info["min_size"], info["max_size"], info["max_stitches"]), (1, 400, 50000))
        # as in the results
        stabilizers = {fabric["id"]: fabric["stabilizer"] for fabric in info["fabrics"]}
        self.assertEqual((stabilizers["cotton"], stabilizers["towel"]), ("Tear-away, medium", "Tear-away, medium, two layers"))
        self.ok("PUT", "/api/settings", {"fabric": "towel"})
        self.assertEqual(self.ok("GET", "/api/app")["settings"], {"fabric": "towel"})

    def test_files(self) -> None:
        answer = self.upload(("Rex.JPG", picture_bytes((900, 600), "JPEG")), ("Rose.PES", design_bytes(60, 80)), ("notes.txt", b"hello"),
                             ("Shop.zip", zip_bytes({"5x7/Tulip.pes": design_bytes(120, 170), "4x4/Tulip.pes": design_bytes(90, 95)})))
        self.assertEqual(answer.status, 200)
        rex, rose, tulip = answer.json["files"]
        self.assertEqual([error["name"] for error in answer.json["errors"]], ["notes.txt"])
        self.assertEqual((rex["name"], rex["type"], rex["width"], rex["height"]), ("Rex", "picture", 900, 600))
        self.assertEqual((rose["name"], rose["type"], rose["width"], rose["height"], rose["colors"]), ("Rose", "design", 60, 80, ["#ed171f"]))
        self.assertEqual((tulip["name"], tulip["height"]), ("Tulip", 170))
        self.assertTrue(tulip["note"])
        self.assertEqual(self.ok("GET", f"/api/files/{rose['id']}"), rose)
        for file, kind in ((rex, "thumbnail"), (rex, "picture"), (rose, "thumbnail"), (tulip, "thumbnail")):
            answer = self.call("GET", f"/api/files/{file['id']}/{kind}?token={self.token}", headers={"X-Token": None, "Origin": None})
            self.assertEqual(answer.status, 200)
            self.assertIn("immutable", answer.headers["Cache-Control"])
            self.assertIn("sandbox", answer.headers["Content-Security-Policy"])
            image = Image.open(BytesIO(answer.content))
            self.assertLessEqual(max(image.size), 512 if kind == "thumbnail" else 2400)
        for path in ("", "/thumbnail", "/picture"):
            self.assert_error(self.call("GET", f"/api/files/{'0' * 32}.pes{path}"), 404)
        self.assert_error(self.upload(), 400)

    def test_svg_has_no_scripts(self) -> None:
        svg = (b'<svg xmlns="http://www.w3.org/2000/svg" width="90" height="90" onload="alert(1)"><script>alert(2)</script>'
               b'<rect width="50" height="50"/></svg>')
        file = self.upload(("logo.svg", svg)).json["files"][0]
        for kind in ("picture", "thumbnail"):
            answer = self.call("GET", f"/api/files/{file['id']}/{kind}")
            self.assertEqual(answer.headers["Content-Type"].split(";")[0], "image/svg+xml")
            self.assertNotIn(b"alert", answer.content)
            self.assertIn(b"rect", answer.content)

    def test_stitch(self) -> None:
        preview = self.ok("POST", "/api/stitch", self.design())
        self.assertEqual(set(preview), {"blocks", "stats", "checks", "verdict", "items"})
        self.assertEqual(set(preview["blocks"][0]), {
            "color", "machine_name", "machine_color", "looks", "shade", "number", "stop", "trims", "stitches", "minutes", "thread_length", "hint",
            "runs"})
        self.assertEqual(set(preview["blocks"][0]["runs"][0]), {"item", "points"})
        self.assertEqual(set(preview["stats"]), {
            "stitches", "width", "height", "thread_changes", "trims", "bounds", "stiffness", "minutes", "stitching_minutes", "changing_minutes",
            "longest_minutes", "thread_length", "bobbin_length", "bobbins", "stabilizer", "topping", "offset"})
        self.assertEqual(set(preview["items"]["item0"]), {"width", "height", "natural_width", "natural_height", "colors", "threads", "called",
                                                          "notes", "errors", "grade", "advice", "background_removed", "part", "steps", "on_applique"})
        self.assertEqual((preview["stats"]["width"], preview["stats"]["height"], preview["stats"]["thread_changes"]), (60, 80, 1))
        too_large = self.ok("POST", "/api/stitch", self.design(200, 200))["checks"][0]
        self.assertEqual((set(too_large), too_large["level"]), ({"id", "level", "title", "detail", "item", "fix"}, "error"))
        self.assertEqual(set(too_large["fix"]["changes"][0]), {"item", "key", "value"})
        self.assertEqual(self.ok("GET", "/api/progress/whatever"), {"running": False, "text": "", "fraction": 1, "seconds": 0})

    def test_fonts(self) -> None:
        fonts = self.ok("GET", "/api/fonts")["fonts"]
        self.assertGreater(len(fonts), 5)
        self.assertLessEqual({"id", "name", "size", "min", "max", "styles", "monogram"}, set(fonts[0]))
        answer = self.call("GET", f"/api/fonts/{fonts[0]['id']}/sample?text=Emma&token={self.token}")
        image = Image.open(BytesIO(answer.content))
        self.assertIn("A", image.getbands())

        by_id = {font["id"]: font for font in fonts}
        self.assertIsNone(by_id["magnolia_KOR"]["bold"])
        self.assertEqual({"size", "min", "max", "note"}, set(by_id["learning_curve"]["bold"]))
        thin, bold = (self.call("GET", f"/api/fonts/learning_curve/sample?text=Emma{line}&token={self.token}").content for line in ("", "&line=bold"))
        self.assertNotEqual(thin, bold)

    def test_projects(self) -> None:
        project = self.design(project_id="contract")
        self.ok("POST", "/api/stitch", project)
        saved = self.ok("PUT", "/api/projects/contract", project)
        self.assertEqual(set(saved), {"id", "changed"})
        listed = {"id": "contract", "name": "Emma's bib", "changed": saved["changed"], "width": 60, "height": 80}
        self.assertEqual(self.ok("GET", "/api/projects"), {"projects": [listed], "problem": ""})
        self.assertEqual(self.ok("GET", "/api/projects/contract"), project)

        picture = self.call("GET", "/api/projects/contract/thumbnail")
        self.assertEqual((picture.status, picture.headers["Content-Type"]), (200, "image/png"))
        self.assertEqual(self.call("GET", "/api/projects/contract/thumbnail", headers={"If-None-Match": picture.headers["ETag"]}).status, 304)

        self.ok("DELETE", "/api/projects/contract")
        damaged = next(self.folder.rglob("contract.png")).parent / "damaged.json"
        damaged.write_bytes(b"{")
        self.assertEqual(set(self.ok("GET", "/api/projects?trash=1")), {"projects"})
        self.assertIn("One project could not be read any more.", self.ok("GET", "/api/projects")["problem"])
        self.assertEqual(self.ok("GET", "/api/projects"), {"projects": [], "problem": ""})
        self.assertEqual(self.ok("GET", "/api/projects?trash=1")["projects"], [listed])
        self.assert_error(self.call("GET", "/api/projects/contract"), 404)
        self.assert_error(self.call("PUT", "/api/projects/contract", project), 409, "trash")
        self.ok("POST", "/api/projects/contract/restore", {})
        self.assertEqual(self.ok("GET", "/api/projects")["projects"], [listed])
        self.assert_error(self.call("GET", "/api/projects/nobody"), 404)
        self.assert_error(self.call("GET", "/api/projects/nobody/thumbnail"), 404)
        self.ok("DELETE", "/api/projects/contract")

    def test_export(self) -> None:
        stick = self.folder / "BROTHER"
        stick.mkdir()
        drive = native.Drive(str(stick), "BROTHER", 7000)
        self.use(patch.object(native, "drives", lambda: [drive]))
        self.use(patch.object(native, "clean_and_eject", lambda drive, written: True))
        self.assertEqual(self.ok("GET", "/api/drives")["drives"],
                         [{"id": str(stick), "name": "BROTHER", "free_mb": 7000, "ok": True, "problem": ""}])
        project = self.design()
        order = {"project": project, "name": "Emma's bib", "to": "drive", "drive": str(stick)}
        self.assertEqual(self.ok("POST", "/api/export", order), {"file": "Emmas-bib.pes", "place": "BROTHER", "safe_to_unplug": True, "note": ""})
        self.assertEqual(self.ok("POST", "/api/export", {**order, "to": "mac"})["place"], "Downloads")
        with patch.object(native, "reveal") as reveal:
            self.ok("POST", "/api/reveal", {})
        reveal.assert_called_once_with(str(self.folder / "Downloads" / "Emmas-bib.pes"))
        for mac, text in ((True, "The share menu did not open."), (False, "Sharing only works in the Mac app.")):
            with patch.object(native, "share", return_value=False), patch.object(native, "MAC", mac):
                self.assert_error(self.call("POST", "/api/share", {}), 400, f"{text} The file is in your Downloads folder.")

        self.assert_error(self.call("POST", "/api/export", {**order, "drive": "/etc"}), 400, "isn't plugged in")
        self.assert_error(self.call("POST", "/api/export", {**order, "to": "moon"}), 400)
        self.assert_error(self.call("POST", "/api/export", {**order, "drive": 5}), 400)
        self.assert_error(self.call("POST", "/api/export", {**order, "project": self.design(200, 200)}), 400, "hoop")
        drive.ok, drive.problem = False, "This stick is locked."
        self.assert_error(self.call("POST", "/api/export", order), 400, "This stick is locked.")
        self.assertEqual([path.name for path in stick.iterdir()], ["Emmas-bib.pes"])

    def test_sheet(self) -> None:
        answer = self.call("POST", "/api/sheet", self.design())
        self.assertEqual((answer.status, answer.headers["Content-Type"].split(";")[0]), (200, "text/html"))
        self.assertIn("Emma&#x27;s bib", answer.content.decode())
        self.assertIn("2.36 × 3.15 in", answer.content.decode())
        self.assertIn("60 × 80 mm", self.call("POST", "/api/sheet?unit=mm", self.design()).content.decode())
        project = self.design()
        self.ok("POST", "/api/stitch", project)
        self.assertIn("<h1>Another name</h1>", self.call("POST", "/api/sheet", {**project, "name": "Another name"}).content.decode())
        self.assert_error(self.call("POST", "/api/sheet", Project().to_dict()), 400)


class StrangeProjectTest(ServerTest):
    def test_name_with_half_an_emoji(self) -> None:
        # JavaScript counts halves when it cuts a long name
        project = self.design(project_id="flower")
        project["name"] = "Bib 🌸 \ud83c"
        project["items"][0]["name"] = "Rose\udf38"
        self.ok("PUT", "/api/projects/flower", project)
        saved = self.ok("GET", "/api/projects/flower")
        self.assertEqual((saved["name"], saved["items"][0]["name"]), ("Bib 🌸 ", "Rose"))
        self.assertEqual(self.call("POST", "/api/sheet", project).status, 200)
        self.assertEqual(self.ok("POST", "/api/export", {"project": project, "name": project["name"], "to": "mac"})["file"], "Bib.pes")

    def test_project_of_a_newer_version(self) -> None:
        for item in ({"type": "applique"}, {"type": "text", "settings": {"text": "Leo", "font": "later"}}):
            project = {**Project(id="later", name="Later").to_dict(), "items": [{"id": "a", **item}]}
            (self.folder / "library" / "projects" / "later.json").write_text(json.dumps(project))
            self.assert_error(self.call("GET", "/api/projects/later"), 400, "newer Stitchwell")
            self.assert_error(self.call("POST", "/api/stitch", project), 400, "newer Stitchwell")
            # the app starts with it, and all projects are in the list
            self.assertEqual(self.call("GET", "/api/app").status, 200)
            self.assertIn("Later", [entry["name"] for entry in self.ok("GET", "/api/projects")["projects"]])


class BusyTest(ServerTest):
    """The converter needs time, everything else has to go on."""
    seconds = 1.0

    def setUp(self) -> None:
        self.digitizer = SlowDigitizer(self.seconds)
        self.use(patch.object(service_module, "digitize", self.digitizer))
        self.threads = ThreadPoolExecutor(8)
        self.addCleanup(self.threads.shutdown)

    def picture(self, project_id: str, **item: Any) -> Dict[str, Any]:
        # every test has its own picture, because the server remembers what it has converted
        size = (300 + len(self.id()), 200)
        return self.project([("Rex.png", picture_bytes(size))], project_id=project_id, **item)

    def wait_for_conversions(self, number: int) -> None:
        end = time.monotonic() + SLOW
        while len(self.digitizer.calls) < number:
            self.assertLess(time.monotonic(), end)
            time.sleep(0.005)

    def test_newer_request(self) -> None:
        older = self.threads.submit(self.call, "POST", "/api/stitch", self.picture("a"))
        self.wait_for_conversions(1)
        newer = self.threads.submit(self.call, "POST", "/api/stitch", self.picture("a", width=50.0))
        self.assert_error(older.result(SLOW), 409)
        self.assertEqual(newer.result(SLOW).status, 200)
        self.assertEqual(self.digitizer.finished, 1)

    def test_picture_of_a_style(self) -> None:
        answer = self.call("POST", "/api/style-picture", self.picture("a"))
        self.assertEqual((answer.status, answer.headers["Content-Type"], answer.content[:4]), (200, "image/png", b"\x89PNG"))
        self.assert_error(self.call("POST", "/api/style-picture", self.design()), 400)

    def test_everything_else_is_fast(self) -> None:
        self.ok("PUT", "/api/projects/saved", self.design(project_id="saved"))
        rose = self.upload(("Rose.pes", design_bytes(60, 80))).json["files"][0]["id"]
        busy = [self.threads.submit(self.call, "POST", "/api/stitch", self.picture(name, width=width)) for name, width in (("a", 40.0), ("b", 50.0))]
        self.wait_for_conversions(2)
        texts: List[str] = []
        for path in ("/", "/js/app.js", "/api/app", "/api/projects", "/api/projects/saved", f"/api/files/{rose}/thumbnail", "/api/drives"):
            self.assertEqual(self.call("GET", path).status, 200)
            texts.append(self.ok("GET", "/api/progress/a")["text"])
        self.assertEqual(self.ok("POST", "/api/stitch", self.design())["stats"]["width"], 60)
        # all of this happened while both pictures were converted
        self.assertEqual(self.digitizer.finished, 0)
        self.assertEqual(texts[-1], "Finding the colors of “Rex”")
        self.assertEqual([request.result(SLOW).status for request in busy], [200, 200])

    def test_page_gives_up(self) -> None:
        self.use(patch.object(service_module, "SECONDS_AFTER_PAGE_LEFT", 0.1))
        body = json.dumps(self.picture("c")).encode()
        connection = socket.create_connection(("127.0.0.1", self.port))
        connection.sendall(f"POST /api/stitch HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\nX-Token: {self.token}\r\n"
                           f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
        self.wait_for_conversions(1)
        self.assertTrue(self.ok("GET", "/api/progress/c")["running"])
        connection.close()
        time.sleep(self.seconds)
        self.assertFalse(self.ok("GET", "/api/progress/c")["running"])
        self.assertEqual(self.digitizer.finished, 0)


class PageTest(TestCase):
    def test_page_has_a_place_for_the_token(self) -> None:
        self.assertEqual(len(re.findall(r'<meta\s+name="token"[^>]*>', (server.WEB / "index.html").read_text("utf-8"))), 1)
