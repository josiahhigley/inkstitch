# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""The parts of check_on_mac.sh which look at the app from the inside.  They run with the Python of the installed app:

check_on_mac.py stick <path>            write a design to this disk image like the page does it, and eject it
check_on_mac.py photo <photo> <folder>  the subject of a photo
check_on_mac.py window <folder>         start the app, describe its window and take pictures of it
check_on_mac.py design <file>           write a design
check_on_mac.py opened <folder>         ask the app which works in this folder what it has opened
check_on_mac.py screen <file>           take a picture of the screen, if that is allowed
check_on_mac.py quit <process>          let macOS ask this app to quit, like Cmd+Q

Lines which start with RESULT are for the summary.  Whatever fails is printed, and the rest goes on.
"""

import errno
import faulthandler
import json
import logging
import os
import re
import signal
import subprocess
import sys
import time
import traceback
from http.client import HTTPConnection
from pathlib import Path
from threading import Event
from typing import Any, Callable, Dict, List

from stitchwell import app, library, native
from stitchwell.library import Library, export
from stitchwell.model import Item, Project
from stitchwell.service import Service

MAX_PICTURE = 1600
WAIT = 20

# These run in the page
FACTS = """(() => {
  const canvas = document.createElement('canvas');
  const gl = canvas.getContext('webgl2');
  const info = gl && gl.getExtension('WEBGL_debug_renderer_info');
  return JSON.stringify({
    webgl2: !!gl, renderer: gl ? gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER) : '', agent: navigator.userAgent,
    size: `${innerWidth} x ${innerHeight}`, pixels: devicePixelRatio, dark: matchMedia('(prefers-color-scheme: dark)').matches,
    pinch: 'GestureEvent' in window, screen: window.stitchwell?.app.screen,
  });
})()"""
STILL_BUSY = "!!window.stitchwell?.app.session?.busy"
COUNT_FRAMES = """(() => {
  const started = performance.now();
  window.stitchwellCheck = {frames: 0};
  const count = () => { window.stitchwellCheck.frames += 1; if (performance.now() - started < 1000) requestAnimationFrame(count); };
  requestAnimationFrame(count);
  return true;
})()"""
CHANGE_SOMETHING = """!!window.stitchwell?.app.editor?.change('Rename', (project) => { project.name = 'Not saved'; })"""
# The Esc key does the same as this button, and it also works while nothing is drawn because the screen is locked
STAY_HERE = """(() => {
  const {app} = window.stitchwell;
  const isAsked = !!app.dialog;
  if (isAsked) window.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', cancelable: true}));
  return isAsked && !app.dialog;
})()"""
AFTER_WORK = """JSON.stringify({
  ...window.stitchwellCheck, screen: window.stitchwell?.app.screen, items: window.stitchwell?.app.session?.project?.items?.length})"""


def result(kind: str, text: str) -> None:
    print(f"RESULT {kind:<8} {text}", flush=True)


def tried(what: str, function: Callable[[], Any]) -> Any:
    """One thing which fails must not hide the others."""
    try:
        return function()
    except Exception:
        result("PROBLEM", f"{what}: {traceback.format_exc(limit=0).strip().splitlines()[-1]}")
        traceback.print_exc(file=sys.stdout)
        return None


def name_as_design() -> Project:
    return Project(name="Emma test", items=[Item(type="text", settings={"text": "Emma", "height": 20})])


def why_nothing_is_visible() -> str:
    """macOS doesn't draw windows which nobody can see, so some things can't be checked then."""
    if not app.MAC:
        return ""
    import Quartz  # type: ignore[import-not-found]
    session = Quartz.CGSessionCopyCurrentDictionary()
    if not session:
        return "nobody is logged in on the screen"
    if session.get("CGSSessionScreenIsLocked"):
        return "the screen is locked"
    return "the display is asleep" if Quartz.CGDisplayIsAsleep(Quartz.CGMainDisplayID()) else ""


# ---- files ----

def design(path: str) -> None:
    Service(str(app.data_folder() / "files")).write(name_as_design(), path)


def stick(path: str) -> None:
    drives = tried("Looking for USB sticks", native.drives) or []
    for drive in drives:
        print(drive)
    if [drive.id for drive in drives] != [path]:
        result("PROBLEM", f"The app does not see the stick, it sees {len(drives)}")
        return
    result("ok" if drives[0].ok and not drives[0].problem else "PROBLEM", f"The app sees the stick. {drives[0].problem}".strip())

    library = Library(app.data_folder())
    started = time.monotonic()
    made = tried("Saving on the stick", lambda: export(library, Service(str(library.uploads.directory)), name_as_design(), "Emma test", path))
    if made:
        print(made)
        result("ok" if made.safe_to_unplug else "PROBLEM", f"{made.file} was saved on {made.place} in {time.monotonic() - started:.1f} s, "
               f"{'safe' if made.safe_to_unplug else 'NOT safe'} to unplug")


# ---- photos ----

def photo(path: str, folder: str) -> None:
    import numpy as np
    from PIL import Image
    mask: Any = None
    # The first time macOS has to load what it needs
    for attempt in ("first", "second"):
        started = time.monotonic()
        try:
            # subject_mask() hides the reason
            mask = native._vision_mask(path)
        except Exception:
            result("PROBLEM", "Vision has failed, see below")
            traceback.print_exc(file=sys.stdout)
            return
        seconds = time.monotonic() - started
        if mask is None:
            result("PROBLEM", f"Vision has not found a subject ({attempt} time, {seconds:.1f} s)")
            return
        share = float(np.mean(mask > 127))
        used = "used" if native.usable_mask(mask) is not None else "not used by the app"
        result("ok" if used == "used" else "PROBLEM", f"Subject of the photo, {attempt} time: {seconds:.1f} s, {mask.shape[1]} x {mask.shape[0]} "
               f"pixels, {share:.0%} of the picture, {used}")
    image = Image.open(path).convert("RGB")
    Image.composite(image, Image.new("RGB", image.size, "#ff2f7d"), Image.fromarray(mask)).save(Path(folder, "stitchwell-subject.jpg"), quality=80)


# ---- the window ----

class CheckedApp(app.App):
    """The real app, which looks at itself when it is ready and then quits."""

    def __init__(self, files: List[str], pictures: Path):
        super().__init__(files)
        self.pictures = pictures

    def _begin(self) -> None:
        started = time.monotonic()
        super()._begin()
        if self._ready.is_set():
            result("ok", f"The page was ready {time.monotonic() - started:.1f} s after the window")
        else:
            result("PROBLEM", f"The page was not ready after {time.monotonic() - started:.1f} s")
        # The rest also tells why it was not ready
        for what, look in (("The page", self._page), ("Errors in the page", self._errors), ("The menus", self._menu_bar),
                           ("The frame of the window", self._frame), ("The picture of the page", self._picture_of_page),
                           ("The picture of the window", self._picture_of_window), ("Quitting with a full disk", self._quit_with_full_disk)):
            tried(what, look)
        # Like the installer.  On a Mac nothing after this is certain to run.
        os.kill(os.getpid(), signal.SIGTERM)

    def _quit_with_full_disk(self) -> None:
        """Cmd+Q must not throw away what can't be saved: the page has to ask, and "Stay here" has to keep the window open."""
        def full(*_: Any) -> None:
            raise OSError(errno.ENOSPC, "No space left on device (this is only a test)")

        print("From here on nothing can be saved, on purpose. These errors are not a problem:", flush=True)
        setattr(library, "write_atomically", full)
        if not self._ready.is_set() or not self.window.evaluate_js(CHANGE_SOMETHING):
            result("PROBLEM", "Quitting with a full disk was not tried, because there is no project which can be changed")
            return
        if app.MAC:
            import AppKit  # type: ignore[import-not-found]
            from PyObjCTools import AppHelper  # type: ignore[import-not-found]
            AppHelper.callAfter(AppKit.NSApplication.sharedApplication().terminate_, None)
        else:
            self._closing()
        deadline = time.monotonic() + WAIT
        while not self.window.evaluate_js(STAY_HERE) and time.monotonic() < deadline:
            time.sleep(0.2)
        is_asked = time.monotonic() < deadline
        # Long enough to end, if the answer was not understood
        time.sleep(2)
        result("ok" if is_asked else "PROBLEM", f"With a full disk Cmd+Q {'asks' if is_asked else 'does NOT ask'} what to do with the last change")

    def _errors(self) -> None:
        """Also those from before it was ready.  They were printed when they came."""
        errors = self.server.page_errors if self.server else []
        result("PROBLEM" if errors else "ok", f"{len(errors)} errors in the page" + (f", first: {errors[0].splitlines()[0][:300]}" if errors else ""))

    def _page(self) -> None:
        facts: Dict[str, Any] = json.loads(self.window.evaluate_js(FACTS))
        print(json.dumps(facts, indent=1))
        result("ok" if facts["webgl2"] else "PROBLEM", f"WebGL2: {'yes' if facts['webgl2'] else 'NO'}, {facts['renderer']}")
        deadline = time.monotonic() + WAIT
        time.sleep(1.5)
        while self.window.evaluate_js(STILL_BUSY) and time.monotonic() < deadline:
            time.sleep(0.2)
        after: Dict[str, Any] = {"frames": 0}
        for _ in range(3):
            # The first pictures of the hoop take longer
            if after["frames"] < 25:
                self.window.evaluate_js(COUNT_FRAMES)
                time.sleep(1.5)
                after = json.loads(self.window.evaluate_js(AFTER_WORK))
                print(after)
        self._seen(after["frames"] >= 25, f"{after['frames']} frames per second, page \"{after.get('screen')}\"")

    def _seen(self, works: bool, text: str) -> None:
        """The result of something which only works while the window can be seen"""
        hidden = "" if works else why_nothing_is_visible() or self._what_covers_it()
        if hidden:
            result("note", f"{text}. That says nothing, because {hidden}")
        else:
            result("ok" if works else "PROBLEM", text)

    def _what_covers_it(self) -> str:
        if not app.MAC:
            return ""
        import AppKit
        is_visible = native.on_main_thread(lambda: self.window.native.occlusionState() & AppKit.NSWindowOcclusionStateVisible)
        return "" if is_visible else "the window can't be seen, maybe others cover it"

    def _menu_bar(self) -> None:
        if not app.MAC:
            return
        import AppKit

        def read() -> List[str]:
            menus = [entry.submenu() for entry in AppKit.NSApplication.sharedApplication().mainMenu().itemArray()]
            return [f"{menu.title() or '?'}: " + ", ".join(f"{entry.title()} [{shortcut(entry)}]" for entry in menu.itemArray()
                                                           if entry.title() and not entry.isHidden()) for menu in menus if menu]
        menus = native.on_main_thread(read) or []
        print("\n".join(menus))
        result("ok" if len(menus) >= len(app.MENUS) else "PROBLEM", f"{len(menus)} menus")

    def _frame(self) -> None:
        if not app.MAC:
            return
        import AppKit

        def read() -> str:
            window = self.window.native
            frame, screen = window.frame(), window.screen()
            name = AppKit.NSRunningApplication.currentApplication().localizedName()
            # A Mac mini may have no display
            on = (f"screen {screen.frame().size.width:.0f} x {screen.frame().size.height:.0f} at {screen.backingScaleFactor():.0f}x"
                  if screen else "on no screen")
            return (f"{name}: window \"{window.title()}\", {frame.size.width:.0f} x {frame.size.height:.0f} "
                    f"at {frame.origin.x:.0f}, {frame.origin.y:.0f}, {on}")
        print(native.on_main_thread(read))

    def _picture_of_page(self) -> None:
        """WebKit draws it, so nobody has to allow it."""
        if not app.MAC:
            return
        import AppKit
        from PyObjCTools import AppHelper
        from stitchwell.cocoa import BrowserView
        done = Event()
        answers: List[Any] = []

        def finished(image: Any, error: Any) -> None:
            answers.extend([image.TIFFRepresentation() if image else None, error])
            done.set()

        view = BrowserView.instances[self.window.uid].webview
        AppHelper.callAfter(view.takeSnapshotWithConfiguration_completionHandler_, None, finished)
        if not done.wait(WAIT):
            self._seen(False, "WebKit did not draw stitchwell-page.jpg")
            return
        if answers[0] is None:
            raise ValueError(answers[1])
        self._save_picture(AppKit.NSBitmapImageRep.imageRepWithData_(answers[0]), "stitchwell-page.jpg")

    def _picture_of_window(self) -> None:
        """An app may take pictures of its own windows, at least until Apple removes this function."""
        if not app.MAC:
            return
        import AppKit
        import Quartz
        print("This terminal may record the screen:", bool(Quartz.CGPreflightScreenCaptureAccess()))

        def take() -> Any:
            image = create_image(Quartz.CGRectNull, Quartz.kCGWindowListOptionIncludingWindow, self.window.native.windowNumber(),
                                 Quartz.kCGWindowImageDefault)
            return AppKit.NSBitmapImageRep.alloc().initWithCGImage_(image) if image else None
        create_image = getattr(Quartz, "CGWindowListCreateImage", None)
        picture = native.on_main_thread(take) if create_image else None
        if picture is None:
            result("note", "macOS did not give a picture of the whole window, see stitchwell-page.jpg")
        else:
            self._save_picture(picture, "stitchwell-window.jpg")

    def _save_picture(self, picture: Any, name: str) -> None:
        import AppKit
        from PIL import Image, ImageStat
        path = self.pictures / "picture.png"
        picture.representationUsingType_properties_(AppKit.NSBitmapImageFileTypePNG, {}).writeToFile_atomically_(str(path), True)
        image = Image.open(path).convert("RGB")
        path.unlink()
        size = image.size
        image.thumbnail((MAX_PICTURE, MAX_PICTURE))
        image.save(self.pictures / name, quality=75)
        is_empty = max(ImageStat.Stat(image).stddev) < 2
        self._seen(not is_empty, f"{name} was taken, {size[0]} x {size[1]} pixels{', but it is empty' if is_empty else ''}")


def shortcut(entry: Any) -> str:
    import AppKit
    mask, key = entry.keyEquivalentModifierMask(), entry.keyEquivalent()
    if not key:
        return ""
    names = (("Ctrl+", AppKit.NSEventModifierFlagControl), ("Shift+", AppKit.NSEventModifierFlagShift), ("Cmd+", AppKit.NSEventModifierFlagCommand))
    return "".join(name for name, flag in names if mask & flag) + key


def window(folder: str) -> None:
    path = app.data_folder() / "Test design.pes"
    design(str(path))
    CheckedApp([str(path)], Path(folder)).run()


def opened(folder: str) -> None:
    """The page makes a project out of a file which is opened from the Finder."""
    contact = json.loads(Path(folder, "running.json").read_text())

    def get(path: str, token: str = "") -> bytes:
        connection = HTTPConnection("127.0.0.1", contact["port"], timeout=WAIT)
        connection.request("GET", path, headers={"X-Token": token})
        answer = connection.getresponse()
        content = answer.read()
        if answer.status != 200:
            raise ValueError(f"{path}: {answer.status} {content[:200]!r}")
        return content

    token = re.search(rb'name="token" content="([^"]+)"', get("/"))
    projects = json.loads(get("/api/projects", token[1].decode() if token else ""))["projects"]
    print(projects)
    if projects:
        result("ok", f"The design from the Finder is in the app, {projects[0].get('width')} x {projects[0].get('height')} mm")
    else:
        result("PROBLEM", "The app has no project with the design from the Finder")


def screen(path: str) -> None:
    """Asking for this permission would open a window of macOS, and the pictures of the app itself don't need it."""
    hidden = why_nothing_is_visible()
    allowed = True
    if app.MAC:
        import Quartz
        allowed = bool(Quartz.CGPreflightScreenCaptureAccess())
    if hidden or not allowed:
        result("note", f"No picture of the whole screen, because {hidden or 'this terminal may not record it'}. That doesn't matter")
        return
    answer = subprocess.run(["screencapture", "-x", path], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=WAIT)
    if os.path.exists(path):
        result("ok", "stitchwell-screen.jpg shows the whole screen")
    else:
        result("note", f"No picture of the whole screen: {(answer.stderr or answer.stdout).strip()}")


def quit_app(process: str) -> None:
    """The only way to press Cmd+Q in another app for which nobody has to give a permission."""
    import AppKit
    other = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(int(process))
    print("macOS has asked it to quit:", bool(other and other.terminate()))


def main() -> None:
    # For a part which hangs: "kill -USR2" shows what every thread does
    faulthandler.register(signal.SIGUSR2)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    parts: Dict[str, Callable[..., None]] = {"stick": stick, "photo": photo, "window": window, "design": design, "opened": opened,
                                             "screen": screen, "quit": quit_app}
    app.data_folder().mkdir(parents=True, exist_ok=True)
    tried(f"The check \"{sys.argv[1]}\"", lambda: parts[sys.argv[1]](*sys.argv[2:]))
    sys.stdout.flush()
    # Work which is still going on in other threads doesn't matter
    os._exit(0)


if __name__ == "__main__":
    main()
