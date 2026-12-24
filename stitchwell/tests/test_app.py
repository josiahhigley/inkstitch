# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""The app without its window.  mac/check_on_mac.sh tries the window on a real Mac."""

import errno
import json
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

from stitchwell import app, library, native, self_test
from stitchwell.app import App, OnlyOne, Server
from stitchwell.model import Project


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


def put(server: Server, path: str, body: Any) -> int:
    token = re.search(rb'name="token" content="([^"]+)"', ask(server, "/")[1])
    assert token
    return ask(server, f"{path}?token={token[1].decode()}", "PUT", json.dumps(body).encode())[0]


def test_the_server_remembers_that_a_project_was_not_saved(server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
    project = Project(name="Emma").to_dict()
    path = f"/api/projects/{project['id']}"

    def full(*_: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    assert put(server, path, project) == 200
    assert (server.saves, server.save_failed) == (1, False)
    with monkeypatch.context() as patch:
        patch.setattr(library, "write_atomically", full)
        project["name"] = "Rosé"
        assert put(server, path, project) == 500
        assert (server.saves, server.save_failed) == (2, True)
        # Nobody would miss the settings
        assert put(server, "/api/settings", {}) == 500
    assert put(server, "/api/settings", {}) == 200
    assert (server.saves, server.save_failed) == (2, True)
    assert put(server, path, project) == 200
    assert (server.saves, server.save_failed) == (3, False)


def test_the_page_knows_every_command_of_the_menus() -> None:
    script = (Path(app.__file__).parent / "web/js/app.js").read_text()
    commands = script[script.index("const COMMANDS = {"):]
    known = set(re.findall(r"^  '?([\w-]+)'?: ", commands[:commands.index("\n};")], re.MULTILINE))
    names = {command[1] for _title, menu in app.MENUS for command in menu if command[1]}
    assert names and not names - known


def test_everybody_looks_for_save() -> None:
    commands = [(name, command, key) for _title, menu in app.MENUS for name, command, key, _shift, _selector in menu]
    assert ("Save", "save", "s") in commands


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
        # What the page does when it shall save the last change, and whether there is one.  None: it is too busy to answer
        self.leave: Callable[[], Optional[bool]] = lambda: False
        # What she answers when it can't be saved.  None: the page does not ask
        self.answers: List[Optional[bool]] = []
        self.events = SimpleNamespace(loaded=self)

    def __iadd__(self, handler: Callable[[], None]) -> "FakeWindow":
        self.loaded = handler
        return self

    def load_url(self, _url: str) -> None:
        Thread(target=self.loaded, daemon=True).start()

    def load_html(self, html: str) -> None:
        self.html = html

    def evaluate_js(self, script: str, callback: Optional[Callable[[Any], None]] = None) -> Any:
        if script.endswith("app.screen"):
            return self.screen
        if script.endswith("leave()"):
            self.left += 1
            return self.leave()
        if callback and script.endswith("goHome()"):
            answer = self.answers.pop(0)
            if answer is not None:
                callback(answer)
                return True
        return None

    def restore(self) -> None:
        pass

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


def test_the_page_knows_whether_the_app_was_started_with_a_file(make_app: Callable[[Optional[str]], App], tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """Then it is a new project, and otherwise the page asks."""
    scripts: List[str] = []

    def run(_app: App, script: str) -> str:
        scripts.append(script)
        return "start"

    monkeypatch.setattr(App, "_run_script", run)
    started = make_app("start")
    for name in ("rose.pes", "leaf.pes"):
        (tmp_path / name).write_bytes(b"design")
        started.open_files([str(tmp_path / name)])
        if name == "rose.pes":
            started._begin()

    def opened() -> List[str]:
        return [script for script in scripts if "stitchwellApp.open" in script]

    wait_until(lambda: len(opened()) == 2)
    assert "rose.pes" in opened()[0] and opened()[0].endswith("true); true")
    assert "leaf.pes" in opened()[1] and opened()[1].endswith("false); true")


@pytest.mark.parametrize("screen", [None, "loading", "broken"])
def test_a_page_which_does_not_start(make_app: Callable[[Optional[str]], App], caplog: pytest.LogCaptureFixture, screen: Optional[str]) -> None:
    caplog.set_level(logging.INFO)
    broken = make_app(screen)
    broken._begin()
    assert not broken._ready.is_set()
    assert "can’t start" in broken.window.html
    assert "The app can't start" in caplog.text and "Ready after" not in caplog.text


def test_a_project_which_crashes_the_page_is_not_opened_forever(make_app: Callable[[Optional[str]], App]) -> None:
    started = make_app("start")
    started._begin()
    assert started.server
    library = started.server.app.extensions["stitchwell"].library
    library.save_settings({"last_project": "heavy", "unit": "mm"})
    started.page_has_crashed()
    assert library.settings()["last_project"] == "heavy"
    started.page_has_crashed()
    assert library.settings() == {"last_project": None, "unit": "mm"}


def test_a_second_click_on_the_red_button_waits_for_the_last_change(make_app: Callable[[Optional[str]], App]) -> None:
    closed = make_app("hoop")
    closed._begin()
    server = closed.server
    assert server
    saved: List[float] = []

    def save() -> bool:
        time.sleep(0.5)
        saved.append(time.monotonic())
        server.saves += 1
        return True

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


@pytest.fixture
def full_disk(make_app: Callable[[Optional[str]], App]) -> App:
    """An app whose page can't save"""
    full = make_app("hoop")
    full._begin()
    server = full.server
    assert server

    def fail() -> bool:
        server.saves += 1
        server.save_failed = True
        return True

    full.window.leave = fail
    return full


def wait_until(condition: Callable[[], Any]) -> None:
    deadline = time.monotonic() + 5
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert condition()


def test_changes_which_are_not_saved_are_never_lost_without_a_question(full_disk: App) -> None:
    window = full_disk.window
    window.answers = [False, False, True]
    for times in (1, 2):
        assert not full_disk._closing()
        wait_until(lambda: len(window.answers) == 3 - times)
        # Each time it is tried again
        assert window.left == times and not window.closed and not full_disk._can_close
    assert not full_disk._closing()
    wait_until(lambda: window.closed)
    assert window.closed == 1 and full_disk._closing()


def test_a_signal_ends_the_app_without_a_question(full_disk: App) -> None:
    full_disk.close(anyway=True)
    assert full_disk.window.closed == 1


def test_a_page_which_can_not_ask_does_not_keep_the_window_open(full_disk: App, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app, "ASK_TIMEOUT", 0.1)
    full_disk.window.answers = [None]
    full_disk.close()
    assert full_disk.window.closed == 1


def test_a_page_which_is_busy_gets_the_time_to_save(full_disk: App) -> None:
    # It answers later that everything is saved, or that she wants to leave
    full_disk.window.leave = lambda: None
    full_disk.window.answers = [True]
    full_disk.close()
    wait_until(lambda: full_disk.window.closed)
    assert not full_disk.window.answers


def test_a_change_which_does_not_arrive_is_not_saved(make_app: Callable[[Optional[str]], App], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app, "SAVE_TIMEOUT", 0.3)
    slow = make_app("hoop")
    slow._begin()
    slow.window.leave = lambda: True
    assert not slow.save()
    slow.window.leave = lambda: None
    assert not slow.save()
    slow.window.leave = lambda: False
    assert slow.save()


def test_the_page_has_what_the_window_asks_for() -> None:
    """PAGE_SCRIPT uses them"""
    scripts = Path(app.__file__).parent / "web/js"
    assert "export async function goHome(" in (scripts / "flow.js").read_text()
    session = (scripts / "session.js").read_text()
    assert "this.saving ??= " in session and "this.saved = 'saved'" in session


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EDQUOT])
def test_start_with_a_full_disk(make_app: Callable[[Optional[str]], App], monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    def full(*_: Any) -> None:
        raise OSError(code, "full")

    # The other Stitchwell would not find this one, but that is all
    monkeypatch.setattr(OnlyOne, "announce", full)
    started = make_app("start")
    started._begin()
    assert started._ready.is_set() and not started.window.html

    monkeypatch.setattr(app, "Server", full)
    broken = make_app("start")
    broken._begin()
    assert app.DISK_IS_FULL in broken.window.html and "install it again" not in broken.window.html


def test_a_full_disk_before_there_is_a_window(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    told: List[Tuple[str, str]] = []

    def full(_folder: Path) -> None:
        try:
            raise OSError(errno.ENOSPC, "full")
        except OSError as error:
            raise ValueError("something else because of that") from error

    monkeypatch.setenv("STITCHWELL_HOME", str(tmp_path))
    monkeypatch.setattr(app, "start_logging", lambda to_terminal: None)
    monkeypatch.setattr(app, "tell", lambda *message: told.append(message))
    monkeypatch.setattr(app, "OnlyOne", full)
    assert app.main(["Emma.pes"]) == 1
    assert told == [("Stitchwell can’t start", app.DISK_IS_FULL)]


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


# ---- what only a Mac has ----

def test_the_app_works_without_what_macos_does_in_another_way(make_app: Callable[[Optional[str]], App], monkeypatch: pytest.MonkeyPatch,
                                                              caplog: pytest.LogCaptureFixture) -> None:
    started = make_app("start")
    monkeypatch.setattr(app, "MAC", True)
    # The import fails here like it would on a Mac where something is missing
    monkeypatch.setitem(sys.modules, "stitchwell.cocoa", None)
    assert [menu.title for menu in started._menus()] == [title for title, _commands in app.MENUS]
    started.show()
    started._begin()
    assert started._ready.is_set()
    started.window.create_file_dialog = lambda *_args, **_options: ("/tmp/Emma.pes",)
    assert started._choose_files() == ["/tmp/Emma.pes"]
    started.finish()
    assert not started.only_one.contact.exists()
    assert "Only without complete_menus" in caplog.text


class Nothing:
    """Something of macOS which isn't there"""
    def __getattr__(self, name: str) -> Any:
        raise AttributeError(name)


@pytest.fixture
def cocoa(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """cocoa.py on a Mac which has nothing of what it asks for"""
    class Delegate:
        pass

    calls: List[Tuple[Any, ...]] = []
    view = type("BrowserView", (), {"AppDelegate": Delegate, "BrowserDelegate": Delegate})
    for name, module in {
            "AppKit": Nothing(), "Foundation": Nothing(), "UniformTypeIdentifiers": Nothing(), "objc": Nothing(), "PyObjCTools": SimpleNamespace(
                AppHelper=SimpleNamespace(callAfter=lambda function, *arguments: calls.append((function, *arguments)))),
            "webview.platforms.cocoa": SimpleNamespace(BrowserView=view, menu_handler=Nothing())}.items():
        monkeypatch.setitem(sys.modules, name, module)
    import webview.platforms
    monkeypatch.setattr(webview.platforms, "cocoa", sys.modules["webview.platforms.cocoa"], raising=False)
    monkeypatch.delitem(sys.modules, "stitchwell.cocoa", raising=False)
    import stitchwell
    from stitchwell import cocoa as module_
    monkeypatch.setattr(module_, "calls", calls, raising=False)
    yield module_
    del stitchwell.cocoa
    sys.modules.pop("stitchwell.cocoa", None)


def test_nothing_which_macos_calls_ends_with_an_error(cocoa: Any, make_app: Callable[[Optional[str]], App]) -> None:
    """It would end the app"""
    started = make_app("start")
    started.window.native = Nothing()
    started.window.events.before_show = started.window
    cocoa.prepare(started)
    view = cocoa.BrowserView
    page = view.BrowserDelegate()
    answers: List[Any] = []
    page.webView_runOpenPanelWithParameters_initiatedByFrame_completionHandler_(None, Nothing(), None, answers.append)
    # WebKit has to get an answer
    assert answers == [None]
    page._webView_printFrame_(Nothing(), None)
    page.webViewWebContentProcessDidTerminate_(Nothing())
    view.print_webview(Nothing())
    view.AppDelegate().application_openURLs_(None, [Nothing()])
    view._process_menu_items(None, started._menus()[0].items, SimpleNamespace(title=lambda: "Window"))
    cocoa.send_to_text("undo:")
    cocoa.show(started.window)
    for function, *arguments in cocoa.calls:
        function(*arguments)


def test_quitting_does_not_depend_on_the_reason(cocoa: Any, make_app: Callable[[Optional[str]], App]) -> None:
    """macOS waits for an answer, and until then nothing else can be done in the app"""
    started = make_app("start")
    started.window.events.before_show = started.window
    cocoa.prepare(started)
    application = SimpleNamespace(replyToApplicationShouldTerminate_="reply")
    assert cocoa.BrowserView.AppDelegate().applicationShouldTerminate_(application) == cocoa.TERMINATE_LATER
    wait_until(lambda: cocoa.calls)
    assert cocoa.calls == [("reply", True)]


def test_the_self_test_does_not_ask_for_more_than_the_app_needs(cocoa: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(native, "drives", lambda: [])
    test = self_test._Test(tmp_path)
    assert "NOTHING of cocoa.py works, 0 USB sticks, subject of the photo not found" in test.mac()
    words = "NOTHING of cocoa.py works"
    assert words in (Path(app.__file__).parent / "mac/check_on_mac.sh").read_text()
    # Without a window there is no app
    monkeypatch.setitem(sys.modules, "webview.platforms.cocoa", None)
    with pytest.raises(ImportError):
        test.mac()
