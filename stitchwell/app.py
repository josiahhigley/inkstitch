# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""The app: a window which shows the page, the server behind the page, menus, and files which are opened from outside.

    python -m stitchwell [files]            the app
    python -m stitchwell --serve 8765       only the server
    python -m stitchwell --self-test        use everything once, exit code 0 if it works

This also runs on Linux to work on it.  What only a Mac has is in cocoa.py.
"""

import argparse
import errno
import faulthandler
import http.client
import json
import logging
import logging.handlers
import math
import mimetypes
import os
import secrets
import signal
import socket
import sys
import time
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import platformdirs

NAME = "Stitchwell"
MAC = sys.platform == "darwin"
START_TIMEOUT = 60
# How long the page may take until it shows something, on an old Mac which has just been started
PAGE_TIMEOUT = 45
# How long the last change may take to be saved when the app is closed
SAVE_TIMEOUT = 3
# How long the page may take until it asks what to do with changes which can't be saved
ASK_TIMEOUT = 10
# How long macOS gets to end the app when everything is saved
END_TIMEOUT = 2
# A page which crashes twice within these seconds probably crashes because of the project which it opens at the start
CRASHES_AGAIN = 120

DISK_IS_FULL = "Your disk is full. Make some room and open Stitchwell again."

logger = logging.getLogger("stitchwell")


def data_folder() -> Path:
    """Projects and uploaded files.  On a Mac: ~/Library/Application Support/Stitchwell"""
    return Path(os.environ.get("STITCHWELL_HOME") or platformdirs.user_data_dir(NAME, False))


def log_folder() -> Path:
    """On a Mac: ~/Library/Logs/Stitchwell"""
    if os.environ.get("STITCHWELL_HOME"):
        return data_folder() / "logs"
    return Path(platformdirs.user_log_dir(NAME, False))


def main(arguments: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="stitchwell", description="Pictures, designs and names for the embroidery machine")
    parser.add_argument("files", nargs="*", help="pictures and designs to open")
    parser.add_argument("--serve", type=int, metavar="PORT", help="only start the server, for a browser")
    parser.add_argument("--self-test", action="store_true", help="use everything once and exit")
    # Old versions of macOS add "-psn_0_12345"
    options = parser.parse_args([argument for argument in arguments or sys.argv[1:] if not argument.startswith("-psn")])

    if hasattr(signal, "SIGUSR2"):
        # Shows what every thread does.  install.sh and check_on_mac.sh ask for it when the app hangs.
        faulthandler.register(signal.SIGUSR2)
    if options.self_test:
        from .self_test import self_test
        return self_test()

    start_logging(to_terminal=options.serve is not None)
    if options.serve is not None:
        return serve(options.serve)
    try:
        return App(options.files).run()
    except Exception as error:
        logger.exception("The app has failed")
        if is_disk_full(error):
            tell("Stitchwell can’t start", DISK_IS_FULL)
            return 1
        tell("Stitchwell has a problem", "Please open it again. Your projects are saved. If this happens again, send the file "
             f"“stitchwell.log” from the folder {log_folder()} to the person who helps you.")
        return 1


def start_logging(to_terminal: bool) -> None:
    folder = log_folder()
    handlers: List[logging.Handler] = [logging.StreamHandler()] if to_terminal else []
    try:
        folder.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.handlers.RotatingFileHandler(folder / "stitchwell.log", maxBytes=1_000_000, backupCount=2, encoding="utf-8"))
        if not to_terminal and not sys.stderr.isatty():
            # Whatever libraries print, and where the program was if it crashes
            path = folder / "output.log"
            if path.exists() and path.stat().st_size > 1_000_000:
                path.unlink()
            output = open(path, "a", encoding="utf-8", buffering=1)
            for stream in (sys.stdout, sys.stderr):
                stream.flush()
                os.dup2(output.fileno(), stream.fileno())
            faulthandler.enable(output)
    except (OSError, AttributeError, ValueError):
        # A full disk is no reason not to start
        handlers = handlers or [logging.StreamHandler()]
    logging.basicConfig(level=logging.INFO, handlers=handlers, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    logger.info("Stitchwell starts: Python %s on %s, %s", sys.version.split()[0], sys.platform, sys.executable)


def is_disk_full(error: Optional[BaseException]) -> bool:
    while error:
        if isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT):
            return True
        error = error.__cause__ or error.__context__
    return False


def tell(title: str, text: str) -> None:
    """A message for the time when there is no window."""
    logger.error("%s: %s", title, text)
    if MAC and not os.environ.get("STITCHWELL_QUIET"):
        import subprocess
        script = 'on run {title, message}\nactivate\ndisplay alert title message message as critical\nend run'
        subprocess.run(["/usr/bin/osascript", "-e", script, title, text], capture_output=True)
    else:
        print(f"{title}\n{text}", file=sys.stderr)


def on_mac(function: str, *arguments: Any) -> Any:
    """Call a function of cocoa.py.  None if that is not possible: what a new macOS does in another way may cost something nice, but never
    the start of the app or her work."""
    if not MAC:
        return None
    try:
        from . import cocoa
        return getattr(cocoa, function)(*arguments)
    except Exception:
        logger.exception("Only without %s", function)
        return None


# ---- the server ----

class Server:
    """The page and its API on a free port of this computer.  Other computers can't reach it."""

    def __init__(self, port: int = 0):
        from werkzeug.serving import make_server

        from .server import create_app
        self.secret = secrets.token_urlsafe(24)
        self.app = create_app(data_folder())
        # Changes which are written just now
        self.saving = 0
        # How often a project was saved or not, and whether the last time failed
        self.saves = 0
        self.save_failed = False
        self._saving_lock = Lock()
        self._opened: List[str] = []
        # What went wrong in the page, the first thing first
        self.page_errors: List[str] = []
        self.on_open: Callable[[List[str]], None] = lambda paths: None
        self._add_routes()
        self._server = make_server("127.0.0.1", port, self._count_changes, threaded=True)
        self.url = f"http://127.0.0.1:{self._server.server_port}/"

    @property
    def port(self) -> int:
        return self._server.server_port

    def serve(self) -> None:
        self._server.serve_forever()

    def start(self) -> None:
        Thread(target=self.serve, name="server", daemon=True).start()
        wait_until_it_answers(self.port)

    def stop(self) -> None:
        self._server.shutdown()

    def _count_changes(self, environ: Dict[str, Any], start_response: Any) -> Iterable[bytes]:
        """The app must not quit while something is saved, and not without a question when a project could not be saved."""
        method = environ["REQUEST_METHOD"]
        if method not in ("PUT", "DELETE"):
            return self.app(environ, start_response)
        is_project = method == "PUT" and environ.get("PATH_INFO", "").startswith("/api/projects/")
        status = ""

        def answer(line: str, *rest: Any) -> Any:
            nonlocal status
            status = line
            return start_response(line, *rest)

        with self._saving_lock:
            self.saving += 1
        try:
            return self.app(environ, answer)
        finally:
            with self._saving_lock:
                self.saving -= 1
                if is_project:
                    self.saves += 1
                    self.save_failed = not status.startswith("2")

    # Pages can't read files, so they get those which are opened from the Finder over HTTP.  Nobody else knows the secret.

    def _add_routes(self) -> None:
        from flask import Response, abort, request, send_file

        def check() -> None:
            if not secrets.compare_digest(request.args.get("secret", ""), self.secret):
                abort(404)

        def opened(number: int) -> Response:
            check()
            if number >= len(self._opened):
                abort(404)
            path = self._opened[number]
            return send_file(path, mimetypes.guess_type(path)[0] or "application/octet-stream", max_age=0)

        def open_files() -> Dict[str, bool]:
            check()
            self.on_open([str(path) for path in request.get_json()])
            return {"ok": True}

        def page_error() -> Dict[str, bool]:
            error = request.get_data(as_text=True)[:2000]
            self.page_errors.append(error)
            logger.error("In the page: %s", error)
            return {"ok": True}

        def watch_page(response: Response) -> Response:
            if request.path == "/":
                response.set_data(response.get_data().replace(b"<head>", b"<head>" + ERROR_SCRIPT.encode(), 1))
            return response

        self.app.after_request(watch_page)
        self.app.add_url_rule("/app/error", "app_error", page_error, methods=["POST"])
        self.app.add_url_rule("/app/opened/<int:number>", "app_opened", opened)
        self.app.add_url_rule("/app/open", "app_open", open_files, methods=["POST"])

    def url_of(self, path: str) -> str:
        self._opened.append(path)
        return f"/app/opened/{len(self._opened) - 1}?secret={self.secret}"


def wait_until_it_answers(port: int) -> None:
    deadline = time.monotonic() + START_TIMEOUT
    while True:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=5):
                return
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)


def serve(port: int) -> int:
    server = Server(port)
    print(f"Open {server.url}  (Ctrl+C to stop)")
    try:
        server.serve()
    except KeyboardInterrupt:
        pass
    return 0


# ---- only one app at a time ----

class OnlyOne:
    """Two apps would overwrite each other's projects.  The second one gives its files to the first one."""

    def __init__(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        self.contact = folder / "running.json"
        self._lock_file = open(folder / "running.lock", "w")

    def is_first(self) -> bool:
        try:
            import fcntl
            fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        except (ImportError, OSError):
            # Some network drives can't lock
            logger.warning("Can't check if the app is already open")
        self.contact.unlink(missing_ok=True)
        return True

    def announce(self, server: Server) -> None:
        self.contact.touch(mode=0o600)
        self.contact.write_text(json.dumps({"port": server.port, "secret": server.secret}))

    def leave(self) -> None:
        self.contact.unlink(missing_ok=True)

    def send_to_first(self, paths: List[str]) -> bool:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            try:
                contact = json.loads(self.contact.read_text())
                connection = http.client.HTTPConnection("127.0.0.1", contact["port"], timeout=5)
                connection.request("POST", f"/app/open?secret={contact['secret']}", json.dumps(paths), {"Content-Type": "application/json"})
                if connection.getresponse().status == 200:
                    return True
            except (OSError, ValueError, KeyError, http.client.HTTPException):
                # It is still starting
                pass
            time.sleep(0.3)
        return False


# ---- the window ----

# Menu entries which the page does: (title, name of the command, key, with shift, what macOS does while text is edited)
Command = Tuple[str, str, str, bool, str]
SEPARATOR: Command = ("", "", "", False, "")

MENUS: List[Tuple[str, List[Command]]] = [
    ("File", [
        ("New Project", "new", "n", False, ""),
        ("Open…", "open", "o", False, ""),
        SEPARATOR,
        ("Save", "save", "s", False, ""),
        ("Send to Machine…", "send", "e", False, ""),
        ("Print…", "print", "p", False, ""),
        SEPARATOR,
        ("Close", "", "w", False, "performClose:"),
    ]),
    ("Edit", [
        ("Undo", "undo", "z", False, "undo:"),
        ("Redo", "redo", "z", True, "redo:"),
        SEPARATOR,
        ("Cut", "", "x", False, "cut:"),
        ("Copy", "", "c", False, "copy:"),
        ("Paste", "", "v", False, "paste:"),
        ("Duplicate", "duplicate", "d", False, ""),
        ("Delete", "delete", "", False, "delete:"),
        ("Select All", "select-all", "a", False, "selectAll:"),
    ]),
    ("View", [
        ("Zoom In", "zoom-in", "+", False, ""),
        ("Zoom Out", "zoom-out", "-", False, ""),
        ("Whole Hoop", "zoom-fit", "0", False, ""),
        ("100%", "zoom-real", "1", False, ""),
        SEPARATOR,
    ]),
    ("Help", [
        ("Keyboard and Trackpad", "shortcuts", "", False, ""),
    ]),
]

# The keys which do the same in the page.  The keys of the menu are used if there is none.
PAGE_KEYS = {"delete": "Backspace", "zoom-in": "=", "shortcuts": "?"}

# The first script of the page: what fails in the others comes into the log, because the window has no console.  It only uses what
# every browser knows, so that it works when they don't.
ERROR_SCRIPT = """<script>
(function () {
  var left = 20;
  function report(event) {
    var error = event.error || event.reason, target = event.target || {}, text = event.message || String(error);
    if (event.filename) text += ' ' + event.filename + ':' + event.lineno + ':' + event.colno;
    if (target.tagName === 'SCRIPT' || target.tagName === 'LINK') text = 'Not loaded: ' + (target.src || target.href);
    // The second one is only a remark about sizes which change while the window is painted
    else if (target.tagName || /^ResizeObserver loop/.test(text)) return;
    if (error && error.stack) text += '\\n' + error.stack;
    if (left-- > 0) fetch('/app/error', {method: 'POST', body: text}).catch(function () {});
  }
  addEventListener('error', report, true);
  addEventListener('unhandledrejection', report);
})();
</script>"""

# Commands and files come to the page as events of the window: "stitchwell-command" with the name as detail and
# "stitchwell-files" with the files and whether the app was started with them.  If nobody calls preventDefault(), the page gets the key
# or a drop instead.
PAGE_SCRIPT = """
(() => {
  if (window.stitchwellApp) return;
  const isText = () => {
    let element = document.activeElement;
    while (element?.shadowRoot?.activeElement) element = element.shadowRoot.activeElement;
    return !!element && (element.isContentEditable || element.tagName === 'TEXTAREA'
      || (element.tagName === 'INPUT' && !/^(button|checkbox|color|file|image|radio|range|reset|submit)$/.test(element.type)));
  };
  const event = (name, detail) => !window.dispatchEvent(new CustomEvent(name, {detail, cancelable: true}));
  const press = (key, shift, meta) => (document.activeElement || document.body).dispatchEvent(new KeyboardEvent('keydown', {
    key: shift ? key.toUpperCase() : key, shiftKey: shift, metaKey: meta && MAC, ctrlKey: meta && !MAC, bubbles: true, cancelable: true}));
  const MAC = /Mac/.test(navigator.platform);

  // WebKit only sends these events outside of text fields if somebody asks for them
  for (const name of ['beforecopy', 'beforecut', 'beforepaste']) {
    window.addEventListener(name, (before) => isText() || before.preventDefault());
  }
  for (const [name, key] of [['copy', 'c'], ['cut', 'x']]) {
    window.addEventListener(name, (after) => after.defaultPrevented || isText() || event('stitchwell-command', name) || press(key, false, true));
  }

  window.stitchwellApp = {
    // true: macOS has to do it, because text is edited
    command(name, key, shift, meta, textToo) {
      if (textToo && isText()) return true;
      if (!event('stitchwell-command', name)) press(key, shift, meta);
      return false;
    },
    // isStart: the app was started with these files
    async open(list, isStart) {
      const files = await Promise.all(list.map(async ([url, name]) => new File([await (await fetch(url)).blob()], name)));
      if (event('stitchwell-files', {files, isStart})) return;
      const dataTransfer = new DataTransfer();
      for (const file of files) dataTransfer.items.add(file);
      const clientX = innerWidth / 2, clientY = innerHeight / 2;
      const target = document.elementFromPoint(clientX, clientY) || document.body;
      for (const name of ['dragenter', 'dragover', 'drop']) {
        target.dispatchEvent(new DragEvent(name, {dataTransfer, clientX, clientY, bubbles: true, cancelable: true}));
      }
    },
    // true: there is something to save, and the request for it is on its way
    leave() {
      // the page also keeps what is just being typed, so only then it knows whether there is something to save
      window.dispatchEvent(new PageTransitionEvent('pagehide'));
      const saved = window.stitchwell?.app.editor?.saved;
      return saved !== undefined && saved !== 'saved';
    },
    // Back to the projects.  If the last changes can't be saved, the page asks what to do.  false: she stays in her project
    async goHome() {
      const {app} = window.stitchwell;
      await (await import('/js/flow.js')).goHome();
      while (app.editor && (app.dialog || app.editor.saving)) await new Promise((resolve) => setTimeout(resolve, 100));
      return !app.editor;
    },
  };
})();
"""

WELCOME = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="color-scheme" content="light dark"><title>Stitchwell</title>
<style>
  :root { --paper: #faf6f1; --ink: #3d3531; --soft: #857a73; --thread: #d9486e }
  @media (prefers-color-scheme: dark) { :root { --paper: #1f1c1a; --ink: #f3ece6; --soft: #a79c94; --thread: #f0708f } }
  * { box-sizing: border-box }
  body { margin: 0; height: 100vh; display: grid; place-items: center; background: var(--paper); color: var(--ink);
         font: 15px/1.5 -apple-system, BlinkMacSystemFont, system-ui, sans-serif; cursor: default; user-select: none; -webkit-user-select: none }
  main { max-width: 30rem; padding: 2rem; text-align: center }
  h1 { font-size: 1.35rem; font-weight: 600; margin: 0 0 .4rem }
  p { margin: 0 0 .8rem }
  small { color: var(--soft); user-select: text; -webkit-user-select: text; overflow-wrap: anywhere }
  path { fill: none; stroke: var(--thread); stroke-width: 3; stroke-linecap: round; stroke-dasharray: 9 7; animation: sew 1s linear infinite }
  @keyframes sew { to { stroke-dashoffset: -16 } }
  @media (prefers-reduced-motion) { path { animation: none } }
</style></head><body><main>%s</main></body></html>"""
WAITING = WELCOME % ('<svg width="120" height="26" viewBox="0 0 120 26" role="img" aria-label="Stitchwell is starting">'
                     '<path d="M3 13c10-14 20-14 28.500 0s19 14 28.500 0 19-14 28.500 0 19 14 28.500 0"/></svg>')


class App:
    def __init__(self, files: List[str]):
        self.window: Any = None
        self.server: Optional[Server] = None
        self.only_one = OnlyOne(data_folder())
        self._waiting = [os.path.abspath(path) for path in files]
        self._waiting_lock = Lock()
        self._ready = Event()
        self._leaving = Lock()
        self._saved = False
        self._can_close = False
        self._crashed_at = -math.inf

    def run(self) -> int:
        if not self.only_one.is_first():
            if self.only_one.send_to_first(self._waiting):
                return 0
            tell("Stitchwell is already open", "But it does not answer. Restart your computer, then open Stitchwell again. "
                 "Your projects are saved.")
            return 1

        import webview
        webview.settings["SHOW_DEFAULT_MENUS"] = False
        webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
        self.window = webview.create_window(
            NAME, html=WAITING, width=1280, height=840, min_size=(1000, 680), background_color="#faf6f1", text_select=True, easy_drag=False)
        self.window.events.closing += self._closing
        self._quit_on_signals()
        on_mac("prepare", self)
        webview.start(self._begin, menu=self._menus())
        self.finish()
        # There may still be work in other threads which nobody waits for
        os._exit(0)

    def _begin(self) -> None:
        """The window is there, now the slow part."""
        try:
            started = time.monotonic()
            self.server = Server()
            self.server.on_open = self.open_files
            self.server.start()
            try:
                self.only_one.announce(self.server)
            except OSError:
                # A full disk is no reason not to start: she can look at her projects and send them to the machine
                logger.exception("A second Stitchwell will not find this one")
            self.window.events.loaded += self._page_is_loaded
            self.window.load_url(self.server.url)
            if not self._ready.wait(PAGE_TIMEOUT):
                raise TimeoutError("The page shows nothing")
            # install.sh waits for these words, or for those below
            logger.info("Ready after %.1f seconds", time.monotonic() - started)
        except Exception as error:
            logger.exception("The app can't start")
            advice = f"<p>{DISK_IS_FULL}</p>" if is_disk_full(error) else (
                "<p>Please quit and open it again. If that doesn’t help, install it again: your projects are safe, they are not part of the "
                f"app.</p><small>For the person who helps you: {log_folder() / 'stitchwell.log'}</small>")
            self.window.load_html(WELCOME % f"<h1>Stitchwell can’t start</h1>{advice}")
            return
        self._send_files(is_start=True)

    def _page_is_loaded(self) -> None:
        """Also after the page was loaded again"""
        self._run_script(PAGE_SCRIPT)
        deadline = time.monotonic() + PAGE_TIMEOUT
        # "broken": the page itself says that it can't start.  None: its scripts did not run.
        while self._run_script("window.stitchwell?.app.screen") in (None, "loading", "broken"):
            if time.monotonic() > deadline:
                return
            time.sleep(0.1)
        self._ready.set()

    # ---- files from the Finder, the Dock and the menu ----

    def open_files(self, paths: List[str]) -> None:
        """Called from any thread, also before the page is there."""
        with self._waiting_lock:
            self._waiting += paths
        if self._ready.is_set():
            Thread(target=self._send_files).start()
        self.show()

    def _send_files(self, is_start: bool = False) -> None:
        with self._waiting_lock:
            paths = [path for path in self._waiting if os.path.isfile(path)]
            self._waiting = []
        if paths and self.server:
            logger.info("Opening %s files", len(paths))
            files = [[self.server.url_of(path), os.path.basename(path)] for path in paths]
            self._run_script(f"window.stitchwellApp.open({json.dumps(files)}, {json.dumps(is_start)}); true")

    def page_has_crashed(self) -> None:
        """Call this before the page is loaded again.  It opens the last project, but not forever if that is the reason."""
        crashed_at, self._crashed_at = self._crashed_at, time.monotonic()
        if self.server and self._crashed_at - crashed_at < CRASHES_AGAIN:
            logger.warning("It has crashed again, so it starts with the list of projects")
            library = self.server.app.extensions["stitchwell"].library
            library.save_settings({**library.settings(), "last_project": None})

    def show(self) -> None:
        if MAC:
            on_mac("show", self.window)
        elif self.window:
            self.window.restore()

    # ---- menus ----

    def _menus(self) -> List[Any]:
        from webview.menu import Menu, MenuSeparator
        menus = [Menu(title, [MenuSeparator() if command is SEPARATOR else self._entry(command) for command in commands])
                 for title, commands in MENUS]
        return on_mac("complete_menus", menus) or menus

    def _entry(self, command: Command) -> Any:
        from webview.menu import MenuAction
        title, name, key, shift, selector = command
        entry: Any = MenuAction(title, lambda: self._do(name, PAGE_KEYS.get(name, key), shift, bool(key), selector))
        # For cocoa.py.  Without a name macOS does everything.
        entry.key, entry.shift, entry.selector = key, shift, "" if name else selector
        return entry

    def _do(self, name: str, key: str, shift: bool, meta: bool, selector: str) -> None:
        if not self._ready.is_set():
            return
        if name == "open":
            self.open_files(self._choose_files())
            return
        arguments = ", ".join(json.dumps(argument) for argument in (name, key, shift, meta, bool(selector)))
        is_text = self._run_script(f"window.stitchwellApp.command({arguments})")
        if is_text:
            on_mac("send_to_text", selector)

    def _choose_files(self) -> List[str]:
        chosen: Optional[List[str]] = on_mac("choose_files", True)
        if chosen is not None:
            return chosen
        import webview
        return list(self.window.create_file_dialog(webview.FileDialog.OPEN, allow_multiple=True) or [])

    def _run_script(self, script: str, callback: Optional[Callable[[Any], None]] = None) -> Any:
        """callback: gets what a promise of the script leads to"""
        try:
            return self.window.evaluate_js(script, callback)
        except Exception:
            logger.exception("The page did not understand")
            return None

    # ---- the end ----

    def _closing(self) -> bool:
        """Called on the main thread, where nobody may wait for the page.  False: not yet"""
        if self._can_close or not self._ready.is_set():
            return True
        Thread(target=self.close).start()
        return False

    def close(self, anyway: bool = False) -> None:
        """Not for the main thread.  anyway: what can't be saved is lost, nobody is asked."""
        if not self.save() and not anyway:
            self.ask_about_changes()
            return
        with self._leaving:
            if self._can_close:
                return
            self._can_close = True
        self.window.destroy()
        self.end()

    def ask_about_changes(self) -> None:
        """They can't be saved.  The page asks whether to try again, to stay or to leave without them.  After that the app ends or goes on."""
        logger.warning("The last changes are not saved, so the page asks what to do")
        self.show()

        def answered(answer: Any) -> None:
            # Anything else than an answer means that the page can't ask
            if answer is not False:
                Thread(target=self.close, args=(True,)).start()

        if not self._run_in_time("window.stitchwellApp.goHome()", ASK_TIMEOUT, answered):
            logger.error("The page can't ask")
            self.close(anyway=True)

    def end(self) -> None:
        """Everything is saved.  macOS may only notice that the app has ended when the next thing happens, for example a click."""
        time.sleep(END_TIMEOUT)
        logger.warning("macOS did not end the app")
        self.finish()
        os._exit(0)

    def save(self) -> bool:
        """Let the page save the last change.  False: that is not possible, for example because the disk is full.  Not for the main thread.
        Whoever comes second waits for the first one."""
        if not self._ready.is_set() or not self.server:
            return True
        with self._leaving:
            self._saved = self._saved or self._save_last_change(self.server)
            return self._saved

    def _save_last_change(self, server: Server) -> bool:
        before = server.saves
        is_changed = self._run_in_time("window.stitchwellApp?.leave()", SAVE_TIMEOUT)
        deadline = time.monotonic() + SAVE_TIMEOUT
        time.sleep(0.15)
        while (server.saving or is_changed and server.saves == before) and time.monotonic() < deadline:
            time.sleep(0.05)
        # None: the page is so busy that nobody knows whether there is something to save
        is_missing = is_changed is None or is_changed and server.saves == before
        return not server.save_failed and not is_missing

    def _run_in_time(self, script: str, seconds: float, callback: Optional[Callable[[Any], None]] = None) -> Any:
        """Like _run_script, but a page which hangs is given up: None"""
        done = Event()
        answers: List[Any] = []

        def run() -> None:
            answers.append(self._run_script(script, callback))
            done.set()

        Thread(target=run, daemon=True).start()
        return answers[0] if done.wait(seconds) else None

    def finish(self) -> None:
        logger.info("Stitchwell ends")
        self.only_one.leave()
        on_mac("save_settings")
        logging.shutdown()

    def _quit_on_signals(self) -> None:
        """The installer asks the app to quit with a signal.  Python functions for signals are only called when the main thread runs Python,
        which it doesn't do while nothing happens in the window, but C code writes into the pipe at once."""
        reader, writer = os.pipe()
        os.set_blocking(writer, False)
        signal.set_wakeup_fd(writer)
        for number in (signal.SIGTERM, signal.SIGINT):
            signal.signal(number, lambda *_: os.write(writer, b"."))

        def wait() -> None:
            os.read(reader, 1)
            logger.info("Somebody asks the app to quit")
            Thread(target=self.close, args=(True,), daemon=True).start()
            time.sleep(3 * SAVE_TIMEOUT)
            logger.error("The app hangs, see output.log")
            faulthandler.dump_traceback()
            os._exit(1)

        Thread(target=wait, daemon=True).start()
