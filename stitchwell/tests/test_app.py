# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""The app without its window.  mac/check_on_mac.sh tries the window on a real Mac."""

import logging
import os
import re
import signal
import subprocess
import sys
import time
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from typing import Any, Callable, Iterator, List, Optional, Tuple

import pytest

from stitchwell import app
from stitchwell.app import App, OnlyOne, Server


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Server]:
    monkeypatch.setenv("STITCHWELL_HOME", str(tmp_path))
    server = Server()
    server.start()
    yield server
    server.stop()


def ask(server: Server, path: str, method: str = "GET", body: Optional[bytes] = None) -> Tuple[int, bytes]:
    connection = HTTPConnection("127.0.0.1", server.port, timeout=10)
    connection.request(method, path, body)
    answer = connection.getresponse()
    return answer.status, answer.read()


def test_page(server: Server) -> None:
    status, page = ask(server, "/")
    assert status == 200 and b"<html" in page


def test_errors_of_the_page_are_in_the_log(server: Server, caplog: pytest.LogCaptureFixture) -> None:
    page = ask(server, "/")[1].decode()
    # before all other scripts
    assert page.index("/app/error") < page.index("js/app.js")
    assert ask(server, "/app/error", "POST", "SyntaxError: Rosé http://127.0.0.1/js/stage.js:13:0".encode())[0] == 200
    assert server.page_errors == ["SyntaxError: Rosé http://127.0.0.1/js/stage.js:13:0"]
    assert "stage.js:13:0" in caplog.text


def test_only_the_page_gets_opened_files(server: Server, tmp_path: Path) -> None:
    path = tmp_path / "Rosé & leaf.png"
    path.write_bytes(b"picture")
    url = server.url_of(str(path))
    assert ask(server, url) == (200, b"picture")
    assert ask(server, url.split("?")[0])[0] == 404
    assert ask(server, url.replace(server.secret, "guessed"))[0] == 404
    assert ask(server, url.replace("/0?", "/1?"))[0] == 404


def test_only_one_app(server: Server, tmp_path: Path) -> None:
    opened: List[List[str]] = []
    server.on_open = opened.append
    first, second = OnlyOne(tmp_path), OnlyOne(tmp_path)
    assert first.is_first()
    first.announce(server)
    assert first.contact.stat().st_mode & 0o077 == 0
    assert not second.is_first()
    assert second.send_to_first(["/tmp/Rosé.pes"])
    assert opened == [["/tmp/Rosé.pes"]]
    first.leave()
    assert not first.contact.exists()


def test_saving_is_counted(server: Server) -> None:
    during: List[int] = []

    def slow(_environ: object, _start_response: object) -> List[bytes]:
        during.append(server.saving)
        return []

    server.app = slow  # type: ignore[assignment]
    for method in ("PUT", "GET"):
        server._count_changes({"REQUEST_METHOD": method}, None)
    assert during == [1, 0]
    assert server.saving == 0


def test_the_page_knows_every_command_of_the_menus() -> None:
    script = (Path(app.__file__).parent / "web/js/app.js").read_text()
    commands = script[script.index("const COMMANDS = {"):]
    known = set(re.findall(r"^  '?([\w-]+)'?: ", commands[:commands.index("\n};")], re.MULTILINE))
    names = {command[1] for _title, menu in app.MENUS for command in menu if command[1]}
    assert names and not names - known


def test_shortcuts_are_unique() -> None:
    keys = [(key, shift) for _title, menu in app.MENUS for _name, _command, key, shift, _selector in menu if key]
    assert len(keys) == len(set(keys))


def test_logs_have_their_own_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STITCHWELL_HOME", raising=False)
    assert app.log_folder() != app.data_folder()
    assert not str(app.log_folder()).startswith(str(app.data_folder()))


# ---- the window ----

class FakeWindow:
    """A window with a page which is always on the same screen."""

    def __init__(self, app_: App, screen: Optional[str]):
        self.app = app_
        self.screen = screen
        self.html = ""
        self.left = 0
        self.closed = 0
        self.leave: Callable[[], None] = lambda: None
        self.events = SimpleNamespace(loaded=self)

    def __iadd__(self, handler: Callable[[], None]) -> "FakeWindow":
        self.loaded = handler
        return self

    def load_url(self, _url: str) -> None:
        Thread(target=self.loaded, daemon=True).start()

    def load_html(self, html: str) -> None:
        self.html = html

    def evaluate_js(self, script: str) -> Any:
        if script.endswith("app.screen"):
            return self.screen
        if "leave()" in script and script != app.PAGE_SCRIPT:
            self.left += 1
            self.leave()
        return None

    def destroy(self) -> None:
        self.closed += 1


@pytest.fixture
def make_app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Callable[[Optional[str]], App]]:
    monkeypatch.setenv("STITCHWELL_HOME", str(tmp_path))
    monkeypatch.setattr(app, "PAGE_TIMEOUT", 1)
    # It would end the tests
    monkeypatch.setattr(App, "end", lambda self: None)
    apps: List[App] = []

    def make(screen: Optional[str]) -> App:
        apps.append(App([]))
        apps[-1].window = FakeWindow(apps[-1], screen)
        return apps[-1]

    yield make
    for made in apps:
        if made.server:
            made.server.stop()


def test_start(make_app: Callable[[Optional[str]], App], caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    started = make_app("start")
    started._begin()
    assert started._ready.is_set() and not started.window.html
    assert "Ready after" in caplog.text


@pytest.mark.parametrize("screen", [None, "loading", "broken"])
def test_a_page_which_does_not_start(make_app: Callable[[Optional[str]], App], caplog: pytest.LogCaptureFixture, screen: Optional[str]) -> None:
    caplog.set_level(logging.INFO)
    broken = make_app(screen)
    broken._begin()
    assert not broken._ready.is_set()
    assert "can’t start" in broken.window.html
    assert "The app can't start" in caplog.text and "Ready after" not in caplog.text


def test_a_second_click_on_the_red_button_waits_for_the_last_change(make_app: Callable[[Optional[str]], App]) -> None:
    closed = make_app("hoop")
    closed._begin()
    saved: List[float] = []

    def save() -> None:
        time.sleep(0.5)
        saved.append(time.monotonic())

    closed.window.leave = save
    assert not closed._closing()
    time.sleep(0.1)
    assert not closed._closing()
    # Cmd+Q
    closed.save()
    assert len(saved) == 1
    deadline = time.monotonic() + 5
    while not closed.window.closed and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.1)
    assert closed.window.left == 1 and closed.window.closed == 1
    assert closed._closing()


@pytest.mark.skipif(not hasattr(signal, "SIGUSR2"), reason="needs signals")
def test_an_app_which_hangs_can_say_where(tmp_path: Path) -> None:
    """The scripts for the Mac send this signal."""
    process = subprocess.Popen([sys.executable, "-m", "stitchwell", "--serve", "0"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               env={**os.environ, "STITCHWELL_HOME": str(tmp_path), "PYTHONUNBUFFERED": "1"})
    try:
        assert process.stdout and process.stderr
        assert process.stdout.readline().startswith("Open http://127.0.0.1:")
        process.send_signal(signal.SIGUSR2)
        time.sleep(0.5)
        assert process.poll() is None
    finally:
        process.terminate()
        output = process.communicate(timeout=10)[1]
    assert "most recent call first" in output and "in serve" in output
