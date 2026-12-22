# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""The app without its window.  mac/check_on_mac.sh tries the window on a real Mac."""

import re
from http.client import HTTPConnection
from pathlib import Path
from typing import Iterator, List, Tuple

import pytest

from stitchwell import app
from stitchwell.app import OnlyOne, Server


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Server]:
    monkeypatch.setenv("STITCHWELL_HOME", str(tmp_path))
    server = Server()
    server.start()
    yield server
    server.stop()


def ask(server: Server, path: str, method: str = "GET") -> Tuple[int, bytes]:
    connection = HTTPConnection("127.0.0.1", server.port, timeout=10)
    connection.request(method, path)
    answer = connection.getresponse()
    return answer.status, answer.read()


def test_page(server: Server) -> None:
    status, page = ask(server, "/")
    assert status == 200 and b"<html" in page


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
