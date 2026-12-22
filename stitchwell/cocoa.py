# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""What the window needs on a Mac and pywebview doesn't have: shortcuts in the menus, files from the Finder and the Dock, a dialog which
knows embroidery files, printing in real size and remembering the place of the window.

Import this only on a Mac.  It changes classes of pywebview 6.2, so look at webview/platforms/cocoa.py before using another version.
"""

import logging
import os
import subprocess
from contextlib import contextmanager
from functools import lru_cache
from threading import Thread
from typing import TYPE_CHECKING, Any, Iterator, List

import AppKit  # type: ignore[import-not-found]
import Foundation  # type: ignore[import-not-found]
import objc  # type: ignore[import-not-found]
import UniformTypeIdentifiers  # type: ignore[import-not-found]
from PyObjCTools import AppHelper  # type: ignore[import-not-found]
from webview.menu import Menu, MenuAction, MenuSeparator
from webview.platforms import cocoa

from .native import on_main_thread

if TYPE_CHECKING:
    from .app import App

logger = logging.getLogger(__name__)

BrowserView: Any = cocoa.BrowserView

# NSApplicationTerminateReply
TERMINATE_LATER = 2
# kAEQuitReason: macOS writes it into the event when it restarts, shuts down or logs out, but not for Quit in the menu or in the Dock
QUIT_REASON = int.from_bytes(b"why?", "big")
PRINT_MARGIN = 36


@contextmanager
def careful(what: str) -> Iterator[None]:
    """For everything macOS calls.  An error there can end the app, but it is not worth more than a line in the log."""
    try:
        yield
    except Exception:
        logger.exception("Can't %s", what)


def prepare(app: "App") -> None:
    """Call this before the window is shown."""
    with careful("prepare the frame of the window"):
        _allow_color_of_frame()
    with careful("ask before the app ends"):
        _app_delegate(app)
    with careful("prepare the page"):
        _browser_delegate(app)
    BrowserView._process_menu_items = _add_menu_items
    app.window.events.before_show += lambda: _place_window(app.window.native)


# ---- the window ----

def _allow_color_of_frame() -> None:
    """pywebview gives a color to a part of the frame before it shows the window.  Apple never said that this part has a color, and
    without it there would be no window at all."""
    if not AppKit.NSView.instancesRespondToSelector_("setBackgroundColor:"):
        nothing = objc.selector(lambda self, color: None, selector=b"setBackgroundColor:", signature=b"v@:@")
        objc.classAddMethods(AppKit.NSView, [nothing])


def _place_window(window: Any) -> None:
    AppKit.NSWindow.setAllowsAutomaticWindowTabbing_(False)
    # In dark mode the color for light mode would flash
    window.setBackgroundColor_(AppKit.NSColor.windowBackgroundColor())
    # macOS remembers the size and the place, and moves the window if the screen is gone
    window.setFrameUsingName_("Stitchwell")
    window.setFrameAutosaveName_("Stitchwell")


def save_settings() -> None:
    Foundation.NSUserDefaults.standardUserDefaults().synchronize()


def show(window: Any) -> None:
    def run() -> None:
        with careful("show the window"):
            if window.native.isMiniaturized():
                window.native.deminiaturize_(None)
            window.native.makeKeyAndOrderFront_(None)
            AppKit.NSApplication.sharedApplication().activateIgnoringOtherApps_(True)

    if window and window.native:
        AppHelper.callAfter(run)


# ---- opening files and quitting ----

def _app_delegate(app: "App") -> None:

    class StitchwellAppDelegate(BrowserView.AppDelegate):
        def application_openURLs_(self, application: Any, urls: Any) -> None:
            with careful("open files"):
                app.open_files([str(url.path()) for url in urls if url.isFileURL()])

        def applicationShouldHandleReopen_hasVisibleWindows_(self, application: Any, visible: bool) -> bool:
            show(app.window)
            return True

        def applicationShouldTerminate_(self, application: Any) -> int:
            """Quit, or the Mac shuts down.  The page needs a moment to save the last change."""
            is_shutdown = False
            with careful("see why the app has to quit"):
                event = Foundation.NSAppleEventManager.sharedAppleEventManager().currentAppleEvent()
                is_shutdown = event is not None and event.attributeDescriptorForKeyword_(QUIT_REASON) is not None

            def save() -> None:
                can_end = app.save() or is_shutdown
                AppHelper.callAfter(application.replyToApplicationShouldTerminate_, can_end)
                if can_end:
                    app.end()
                else:
                    app.ask_about_changes()

            Thread(target=save).start()
            return TERMINATE_LATER

        def applicationWillTerminate_(self, notification: Any) -> None:
            # The function which has started the window never returns
            app.finish()
            os._exit(0)

    BrowserView.AppDelegate = StitchwellAppDelegate


def _browser_delegate(app: "App") -> None:

    class StitchwellBrowserDelegate(BrowserView.BrowserDelegate):
        def webView_runOpenPanelWithParameters_initiatedByFrame_completionHandler_(self, webview: Any, parameters: Any, frame: Any,
                                                                                   handler: Any) -> None:
            # pywebview looks for MIME types, but embroidery files have none
            paths: List[str] = []
            with careful("choose files"):
                paths = _choose_files(bool(parameters.allowsMultipleSelection()))
            # WebKit ends the app if it gets no answer
            handler([Foundation.NSURL.fileURLWithPath_(path) for path in paths] or None)

        def _webView_printFrame_(self, webview: Any, frame: Any) -> None:
            # print() in a frame of the page
            with careful("print"):
                _print(webview, webview._printOperationWithPrintInfo_forFrame_(_print_info(), frame))

        def webViewWebContentProcessDidTerminate_(self, webview: Any) -> None:
            # macOS stops pages which need too much memory.  All work is saved, so it can go on.
            logger.warning("The page has crashed")
            with careful("start with the list of projects"):
                app.page_has_crashed()
            with careful("load the page again"):
                webview.reload()

    BrowserView.BrowserDelegate = StitchwellBrowserDelegate
    BrowserView.print_webview = staticmethod(_print_page)


# ---- printing ----

def _print_page(webview: Any) -> None:
    with careful("print"):
        _print(webview, webview._printOperationWithPrintInfo_(_print_info()))


def _print_info() -> Any:
    """pywebview makes pages smaller until they fit, but a template must have the size of the embroidery."""
    info = AppKit.NSPrintInfo.sharedPrintInfo().copy()
    info.setHorizontalPagination_(AppKit.NSPrintingPaginationModeAutomatic)
    info.setVerticalPagination_(AppKit.NSPrintingPaginationModeAutomatic)
    info.setHorizontallyCentered_(False)
    info.setVerticallyCentered_(False)
    info.setScalingFactor_(1.0)
    for set_margin in (info.setLeftMargin_, info.setRightMargin_, info.setTopMargin_, info.setBottomMargin_):
        set_margin(PRINT_MARGIN)
    return info


def _print(webview: Any, operation: Any) -> None:
    operation.setShowsPrintPanel_(True)
    # Without a size nothing is printed on some versions of macOS
    operation.view().setFrame_(webview.bounds())
    operation.runOperationModalForWindow_delegate_didRunSelector_contextInfo_(webview.window(), None, None, None)


# ---- choosing files ----

def choose_files(several: bool) -> List[str]:
    """Not for the main thread."""
    chosen: List[str] = []

    def run() -> None:
        chosen.extend(_choose_files(several))

    # She can take as long as she wants
    on_main_thread(run, timeout=24 * 3600)
    return chosen


def _choose_files(several: bool) -> List[str]:
    panel = AppKit.NSOpenPanel.openPanel()
    panel.setCanChooseFiles_(True)
    panel.setCanChooseDirectories_(False)
    panel.setAllowsMultipleSelection_(several)
    panel.setMessage_("Choose a photo, a drawing or an embroidery design")
    with careful("find the types of files"):
        panel.setAllowedContentTypes_(file_types())
    if panel.runModal() != AppKit.NSModalResponseOK:
        return []
    return [str(url.path()) for url in panel.URLs()]


@lru_cache(maxsize=None)
def file_types() -> List[Any]:
    from .designs import readable_extensions
    kinds = UniformTypeIdentifiers.UTType
    types = [kinds.typeWithIdentifier_("public.image")]
    types += [kinds.typeWithFilenameExtension_(extension) for extension in [*readable_extensions(), "svg", "webp", "heic", "avif", "zip"]]
    return [kind for kind in types if kind is not None]


# ---- menus ----

def complete_menus(menus: List[Any]) -> List[Any]:
    """Add what every Mac app has."""
    def native(title: str, selector: str, key: str = "", control: bool = False) -> Any:
        entry: Any = MenuAction(title, lambda: None)
        entry.key, entry.shift, entry.control, entry.selector = key, False, control, selector
        return entry

    view = next(menu for menu in menus if menu.title == "View")
    view.items.append(native("Enter Full Screen", "toggleFullScreen:", "f", control=True))
    support: Any = MenuAction("Show Log Files for Support", _show_log_files)
    support.key, support.shift, support.selector = "", False, ""
    menus[-1].items += [MenuSeparator(), support]
    menus.insert(-1, Menu("Window", [native("Minimize", "performMiniaturize:", "m"), native("Zoom", "performZoom:"), MenuSeparator(),
                                     native("Bring All to Front", "arrangeInFront:")]))
    return menus


def _show_log_files() -> None:
    from .app import log_folder
    subprocess.run(["/usr/bin/open", os.fspath(log_folder())])


def _add_menu_items(self: Any, entries: List[Any], menu: Any) -> None:
    """Like the function in pywebview, but with keys and with what macOS does itself."""
    with careful("make this one of the menus which macOS knows"):
        application = AppKit.NSApplication.sharedApplication()
        if menu.title() == "Window":
            application.setWindowsMenu_(menu)
        elif menu.title() == "Help":
            application.setHelpMenu_(menu)
    for number, entry in enumerate(entries):
        with careful("add an entry to a menu"):
            _add_menu_item(menu, entry, f"{menu.title()}.{number}")


def _add_menu_item(menu: Any, entry: Any, action: str) -> None:
    if isinstance(entry, MenuSeparator):
        menu.addItem_(AppKit.NSMenuItem.separatorItem())
        return
    menu.addItem_(_menu_item(entry, action, entry.key))
    if entry.key == "+":
        # The plus is on the key with "=", and nobody wants to press Shift for it
        other = _menu_item(entry, action, "=")
        other.setHidden_(True)
        other.setAllowsKeyEquivalentWhenHidden_(True)
        menu.addItem_(other)


def _menu_item(entry: Any, action: str, key: str) -> Any:
    item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(entry.title, entry.selector or "handleMenuAction:", key)
    mask = AppKit.NSEventModifierFlagCommand
    if entry.shift:
        mask |= AppKit.NSEventModifierFlagShift
    if getattr(entry, "control", False):
        mask |= AppKit.NSEventModifierFlagControl
    item.setKeyEquivalentModifierMask_(mask)
    if not entry.selector:
        cocoa.menu_handler.register_action(action, entry.function)
        item.setTarget_(cocoa.menu_handler)
        item.setRepresentedObject_(action)
    return item


def send_to_text(selector: str) -> None:
    """Let macOS do it in the text field which is edited."""
    def run() -> None:
        with careful(f"send {selector}"):
            AppKit.NSApplication.sharedApplication().sendAction_to_from_(selector, None, None)

    AppHelper.callAfter(run)
