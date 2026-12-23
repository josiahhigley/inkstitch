# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""The local server.  The page of the app talks to it, see "HTTP" in README.md.

Only programs on this computer can reach it, and other web pages can't use it: every request needs the token of the page,
and requests with another host or origin are refused.  Programs on this computer can read the token from the page, so it doesn't
protect against them.
"""

import hmac
import json
import logging
import re
import secrets
import socket
import sys
from pathlib import Path
from threading import Event, Lock, Thread
from time import sleep
from typing import Any, Callable, Dict, Optional, Tuple

from flask import Flask, Response, jsonify, request, send_file, send_from_directory
from lib.utils.threading import ExitThread
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from . import lettering, native
from .checks import stabilizer
from .designs import readable_extensions
from .fabrics import FABRICS
from .library import Export, InTrash, Library, LibraryError, NotFound, export, read_project
from .machine import MAX_STITCHES, machine_threads
from .model import HOOPS
from .service import MAX_SIZE_MM, MIN_SIZE_MM, Service
from .sheet import color_sheet
from .uploads import PICTURE_EXTENSIONS, UploadError

logger = logging.getLogger(__name__)

NAME = "Stitchwell"
VERSION = "0.1.0"
WEB = Path(__file__).parent / "web"
MAX_JSON_BYTES = 5_000_000
MAX_UPLOAD_BYTES = 400_000_000
# What is stitched and drawn after the page got its answer
SECONDS_UNTIL_PICTURES = 1.5

# Nothing comes from the internet.  Inline scripts are needed by the window of the Mac app, which runs scripts in the page.
PAGE_POLICY = "; ".join([
    "default-src 'self'", "script-src 'self' 'unsafe-inline' 'unsafe-eval'", "style-src 'self' 'unsafe-inline'", "img-src 'self' data: blob:",
    "font-src 'self' data:", "connect-src 'self'", "frame-src 'self' blob: data:", "object-src 'none'", "base-uri 'none'", "form-action 'none'",
    "frame-ancestors 'self'"])
# For pictures of the user: an SVG file could have scripts in it
FILE_POLICY = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; font-src data:; sandbox"


class Backend:
    """What the server works with."""

    def __init__(self, folder: Path):
        self.library = Library(folder)
        self.service = Service(str(self.library.uploads.directory))
        self.token = secrets.token_urlsafe(32)
        self.last_export: Optional[Export] = None
        self.exporting = Lock()
        self._new_picture = Event()
        Thread(target=self._work_in_background, daemon=True, name="background").start()

    def picture_has_changed(self) -> None:
        self._new_picture.set()

    def _work_in_background(self) -> None:
        try:
            self.library.remove_unused_files()
        except Exception:
            logger.exception("can't clean up")
        while True:
            self._new_picture.wait()
            # changes often come one after another
            sleep(SECONDS_UNTIL_PICTURES)
            self._new_picture.clear()
            try:
                self.library.draw_pictures()
            except Exception:
                logger.exception("can't draw the picture of a project")


def create_app(folder: Path) -> Flask:
    """The page and its API.  Everything is kept in the folder."""
    app = Flask(__name__, static_folder=None)
    server = Backend(folder)
    app.extensions["stitchwell"] = server

    @app.before_request
    def check_request() -> Optional[Tuple[Response, int]]:
        request.max_content_length = MAX_UPLOAD_BYTES if request.path == "/api/files" else MAX_JSON_BYTES
        port = request.environ.get("SERVER_PORT")
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = request.headers.get("Origin")
        if request.host not in hosts or origin is not None and origin not in {f"http://{host}" for host in hosts}:
            return _error("Stitchwell only works in its own window.", 403)
        if request.path.startswith("/api/"):
            token = request.headers.get("X-Token") or request.args.get("token") or ""
            if not hmac.compare_digest(token.encode(), server.token.encode()):
                return _error("This page is too old. Quit the app and open it again.", 403)
        return None

    @app.after_request
    def add_headers(response: Response) -> Response:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
        response.headers.setdefault("Content-Security-Policy", FILE_POLICY if request.path.startswith("/api/") else PAGE_POLICY)
        # The browser asks every time whether there is something new
        response.headers.setdefault("Cache-Control", "no-cache")
        return response

    _add_error_handlers(app)
    _add_page(app, server)
    _add_files(app, server)
    _add_stitches(app, server)
    _add_projects(app, server)
    _add_machine(app, server)
    return app


# ------------------------------------------------------------------------------------------------------------- errors

def _error(message: str, status: int) -> Tuple[Response, int]:
    return jsonify({"error": message}), status


def _add_error_handlers(app: Flask) -> None:
    @app.errorhandler(NotFound)
    @app.errorhandler(FileNotFoundError)
    def not_found(error: Exception) -> Tuple[Response, int]:
        return _error(str(error) if isinstance(error, NotFound) else "This file is missing.", 404)

    @app.errorhandler(InTrash)
    def in_trash(error: InTrash) -> Tuple[Response, int]:
        return _error(str(error), 409)

    @app.errorhandler(LibraryError)
    @app.errorhandler(UploadError)
    def refused(error: Exception) -> Tuple[Response, int]:
        return _error(str(error), 400)

    @app.errorhandler(ExitThread)
    def outdated(error: ExitThread) -> Tuple[Response, int]:
        return _error(str(error) or "There is a newer version of this design.", 409)

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error_: RequestEntityTooLarge) -> Tuple[Response, int]:
        _discard_body()
        return _error("These files are too big. Drop fewer at once, or make the pictures smaller.", 413)

    @app.errorhandler(HTTPException)
    def http_error(error: HTTPException) -> Tuple[Response, int]:
        return _error("This is not possible." if error.code != 404 else "This does not exist.", error.code or 500)

    @app.errorhandler(OSError)
    def disk_error(error: OSError) -> Tuple[Response, int]:
        logger.exception("disk")
        return _error("Your disk is full. Make some room and try again." if error.errno in (28, 69, 122) else
                      "Something could not be saved on your computer. Please try again.", 500)

    @app.errorhandler(Exception)
    def unexpected(_error_: Exception) -> Tuple[Response, int]:
        logger.exception("%s %s", request.method, request.path)
        return _error("Something went wrong. Please try again.", 500)


def _discard_body() -> None:
    """A browser only looks at the answer when it has sent everything."""
    length = min(request.content_length or 0, 4_000_000_000)
    stream = request.environ["wsgi.input"]
    while length > 0:
        part = stream.read(min(length, 1 << 20))
        if not part:
            break
        length -= len(part)


def _json() -> Any:
    try:
        # An emoji which was cut in half can't be written into a file, so what is left of it goes
        return json.loads(json.dumps(request.get_json(force=True), ensure_ascii=False).encode("utf-8", "ignore"))
    except RequestEntityTooLarge:
        raise
    except (HTTPException, RecursionError) as error:
        raise LibraryError("This is not possible.") from error


def _json_object() -> Dict[str, Any]:
    data = _json()
    if not isinstance(data, dict):
        raise LibraryError("This is not possible.")
    return data


# --------------------------------------------------------------------------------------------------------------- page

def _add_page(app: Flask, server: Backend) -> None:
    @app.get("/")
    def page() -> Response:
        html = (WEB / "index.html").read_text("utf-8")
        tag = f'<meta name="token" content="{server.token}">'
        html, count = re.subn(r'<meta\s+name="token"[^>]*>', tag, html, count=1)
        if not count:
            html = html.replace("<head>", f"<head>{tag}", 1)
        response = Response(html, mimetype="text/html")
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/<path:name>")
    def static_file(name: str) -> Response:
        return send_from_directory(WEB, name)

    @app.get("/api/app")
    def app_info() -> Response:
        return jsonify({
            "name": NAME, "version": VERSION, "platform": sys.platform,
            "hoops": [{"id": hoop.id, "name": hoop.name, "width": hoop.width, "height": hoop.height} for hoop in HOOPS],
            "fabrics": [{**fabric.to_dict(), "stabilizer": stabilizer(fabric)} for fabric in FABRICS],
            "threads": [{"name": thread.name, "number": thread.number, "color": thread.color} for thread in machine_threads()],
            "picture_extensions": PICTURE_EXTENSIONS, "design_extensions": readable_extensions(),
            "min_size": MIN_SIZE_MM, "max_size": MAX_SIZE_MM, "max_stitches": MAX_STITCHES,
            "settings": server.library.settings(),
        })

    @app.put("/api/settings")
    def save_settings() -> Response:
        server.library.save_settings(_json())
        return jsonify({})

    @app.get("/api/fonts")
    def fonts() -> Response:
        return jsonify({"fonts": lettering.catalogue(), **lettering.monogram_options()})

    @app.get("/api/fonts/<font>/sample")
    def font_sample(font: str) -> Response:
        picture = lettering.sample(font, request.args.get("text", "")[:60], line=request.args.get("line", "thin"))
        response = Response(picture, mimetype="image/png")
        response.headers["Cache-Control"] = "private, max-age=86400"
        return response


# -------------------------------------------------------------------------------------------------------------- files

def _add_files(app: Flask, server: Backend) -> None:
    uploads = server.library.uploads

    @app.post("/api/files")
    def add_files() -> Response:
        files = [(file.filename or "File", file.read()) for file in request.files.getlist("file")]
        if not files:
            raise UploadError("There was no file in there. Drop a picture or a design.")
        received = uploads.receive(files)
        return jsonify({"files": [file.to_dict() for file in received.files], "errors": received.errors})

    @app.get("/api/files/<file_id>")
    def file_info(file_id: str) -> Response:
        return jsonify(uploads.info(file_id).to_dict())

    @app.get("/api/files/<file_id>/thumbnail")
    def thumbnail(file_id: str) -> Response:
        return _picture_response(uploads.thumbnail(file_id))

    @app.get("/api/files/<file_id>/picture")
    def picture(file_id: str) -> Response:
        return _picture_response(uploads.picture(file_id))


def _picture_response(path: Path) -> Response:
    kinds = {".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg"}
    response = Response(path.read_bytes(), mimetype=kinds[path.suffix])
    # the name is made from the content, so it never changes
    response.headers["Cache-Control"] = "private, max-age=31536000, immutable"
    return response


# ----------------------------------------------------------------------------------------------------------- stitches

def _page_is_gone() -> Callable[[], bool]:
    """A function which tells whether the page has given up this request, for example because the project was closed."""
    connection: Optional[socket.socket] = request.environ.get("werkzeug.socket")

    def is_gone() -> bool:
        if connection is None:
            return False
        try:
            return not connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
        except BlockingIOError:
            return False
        except OSError:
            return True

    return is_gone


def _add_stitches(app: Flask, server: Backend) -> None:
    @app.post("/api/stitch")
    def stitch() -> Response:
        project = read_project(_json())
        preview = server.service.preview_newest(project, _page_is_gone())
        server.library.stitched(project.id, server.service.result(project))
        server.picture_has_changed()
        return jsonify(preview)

    @app.post("/api/style-picture")
    def style_picture() -> Response:
        project = read_project(_json())
        if [item.type for item in project.items] != ["picture"]:
            raise LibraryError("This is not possible.")
        return Response(server.service.style_picture(project, _page_is_gone()), mimetype="image/png")

    @app.get("/api/progress/<project_id>")
    def progress(project_id: str) -> Response:
        return jsonify(server.service.progress(project_id))


# ----------------------------------------------------------------------------------------------------------- projects

def _add_projects(app: Flask, server: Backend) -> None:
    library = server.library

    @app.get("/api/projects")
    def projects() -> Response:
        if request.args.get("trash") == "1":
            return jsonify({"projects": library.list_projects(trash=True)})
        # it is told only once, so not to somebody who only looks into the trash
        return jsonify({"projects": library.list_projects(), "problem": library.told_about_lost_projects()})

    @app.get("/api/projects/<project_id>")
    def load(project_id: str) -> Response:
        return jsonify(library.load(project_id))

    @app.put("/api/projects/<project_id>")
    def save(project_id: str) -> Response:
        saved = library.save(project_id, _json())
        server.picture_has_changed()
        return jsonify(saved)

    @app.delete("/api/projects/<project_id>")
    def delete(project_id: str) -> Response:
        library.delete(project_id)
        return jsonify({})

    @app.post("/api/projects/<project_id>/restore")
    def restore(project_id: str) -> Response:
        library.restore(project_id)
        return jsonify({})

    @app.get("/api/projects/<project_id>/thumbnail")
    def project_thumbnail(project_id: str) -> Response:
        response = send_file(library.picture(project_id), mimetype="image/png", conditional=True)
        response.headers["Cache-Control"] = "no-cache"
        return response


# ------------------------------------------------------------------------------------------------- machine and printer

def _add_machine(app: Flask, server: Backend) -> None:
    @app.get("/api/drives")
    def drives() -> Response:
        return jsonify({"drives": [{"id": drive.id, "name": drive.name, "free_mb": drive.free_mb, "ok": drive.ok, "problem": drive.problem}
                                   for drive in native.drives()]})

    @app.post("/api/export")
    def export_design() -> Response:
        data = _json_object()
        project = read_project(data.get("project"))
        target, drive = data.get("to"), data.get("drive") or ""
        if target not in ("drive", "mac") or not isinstance(drive, str):
            raise LibraryError("Choose a USB stick or your computer first.")
        name = str(data.get("name") or "")
        # one after another, so that two clicks can't choose the same name for their files
        with server.exporting:
            made = server.last_export = export(server.library, server.service, project, name, drive if target == "drive" else None)
        return jsonify(made.to_dict())

    @app.post("/api/reveal")
    def reveal() -> Response:
        native.reveal(str(_last_file(server)))
        return jsonify({})

    @app.post("/api/share")
    def share() -> Response:
        if not native.share(str(_last_file(server))):
            reason = "The share menu did not open." if native.MAC else "Sharing only works in the Mac app."
            raise LibraryError(f"{reason} The file is in your Downloads folder.")
        return jsonify({})

    @app.post("/api/sheet")
    def sheet() -> Response:
        result = server.service.result(read_project(_json()))
        if not result.blocks:
            raise LibraryError("There is nothing to stitch yet.")
        return Response(color_sheet(result, "mm" if request.args.get("unit") == "mm" else "in"), mimetype="text/html")


def _last_file(server: Backend) -> Path:
    made = server.last_export
    for path in (made.path, made.copy) if made else ():
        if path.exists():
            return path
    raise NotFound("The file isn't there any more. Save it again.")
