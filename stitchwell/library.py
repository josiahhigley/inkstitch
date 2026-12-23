# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Everything which is kept on the computer: projects, the files they use and what has been sent to the machine.

files/                 pictures and designs, see uploads.py
projects/<id>.json     a project, with the version before in <id>.bak, its picture in <id>.png and its size in <id>.size
trash/                 deleted projects.  Only the user empties it.
damaged/               projects which can't be read any more, nothing is ever thrown away
made/<project>/        the last file which was made for the machine
settings.json
"""

import errno
import json
import logging
import math
import os
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, RLock
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from . import checks, native
from .designs import load_design
from .fonts import FONTS
from .machine import MachineBlock, bounds, file_name, pes_bytes
from .model import Item, Project
from .render import render_stitches
from .service import Result, Service, blocks_to_json
from .uploads import DISK_FULL, Uploads, png, write_atomically

if sys.platform == "darwin":
    import fcntl

logger = logging.getLogger(__name__)

PROJECT_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
COLOR = re.compile(r"#[0-9a-fA-F]{6}")
# an original color, or one of several steps with this color, see Item.key_of
SOURCE_COLOR = re.compile(r"#[0-9a-fA-F]{6}(/\d{1,3})?")
MAX_ITEMS = 300
# "": nobody has chosen one, then it is the first one
KNOWN_FONTS = {"", *(font.id for font in FONTS)}
MAX_SETTINGS_BYTES = 1_000_000
# More than the page allows
MAX_NOTE_LENGTH = 500
# Files nobody has used for so long are deleted
UNUSED_DAYS = 60
PROJECT_PICTURE_SIZE = 480
MAX_WAITING_PICTURES = 8
MAX_NAME_LENGTH = 24
DOWNLOADS = "Downloads"

DAMAGED = "This project is damaged."
LOST = "{count} could not be read any more. What is left of {it} was kept: ask the person who helps you with your computer."
NEWER = "This project was made with a newer Stitchwell. Update the app to open it."


class LibraryError(Exception):
    """This didn't work.  The message is for the user."""


class NotFound(LibraryError):
    pass


class InTrash(LibraryError):
    pass


def downloads_folder() -> Path:
    return Path(os.environ.get("STITCHWELL_DOWNLOADS") or Path.home() / "Downloads")


# ------------------------------------------------------------------------------------------------- projects from outside

def read_project(data: Any) -> Project:
    """A project from JSON.  Raises LibraryError if something in there would only fail later."""
    try:
        project = Project.from_dict(data)
        _expect(isinstance(project.name, str) and isinstance(project.fabric, str) and isinstance(project.share_threads, str))
        _expect(isinstance(project.id, str) and PROJECT_ID.fullmatch(project.id))
        _expect(_is_number(project.hoop.width, 10, 1000) and _is_number(project.hoop.height, 10, 1000))
        _expect(COLOR.fullmatch(project.fabric_color))
        _expect(isinstance(data["items"], list) and len({item.id for item in project.items}) == len(project.items))
        if len(project.items) > MAX_ITEMS:
            raise LibraryError(f"More than {MAX_ITEMS} things in the hoop are not possible. Delete some of them.")
        for item in project.items:
            _check_item(item)
    except (TypeError, ValueError, AttributeError, KeyError) as error:
        raise LibraryError(DAMAGED) from error
    return project


def _check_item(item: Item) -> None:
    _expect(all(isinstance(text, str) for text in (item.type, item.id, item.name, item.file)) and len(item.id) <= 64)
    if item.type not in ("picture", "design", "text"):
        raise LibraryError(NEWER)
    # Sizes nobody can stitch are saved, too: service.py tells what is wrong with this item
    _expect(all(_is_number(value, -1e5, 1e5) for value in (item.x, item.y, item.rotation)) and _is_number(item.width, 0, 1e5))
    _expect(all(SOURCE_COLOR.fullmatch(source) and (color is None or COLOR.fullmatch(color)) for source, color in item.colors.items()))
    _expect(all(SOURCE_COLOR.fullmatch(source) and isinstance(note, str) and len(note) <= MAX_NOTE_LENGTH for source, note in item.notes.items()))
    _expect(item.before_step is None or isinstance(item.before_step, int) and not isinstance(item.before_step, bool))
    settings = item.settings
    _expect(isinstance(settings, dict) and len(json.dumps(settings)) < 100_000)
    for name, low, high in (("height", 0, 1e5), ("letter_spacing", -50, 100), ("line_spacing", 0, 10), ("curve_amount", 0, 1),
                            ("color_count", 1, 64), ("detail", 0, 1)):
        _expect(_is_number(settings.get(name, low), low, high))
    for name in ("text", "font", "align", "curve", "monogram", "frame", "style", "background"):
        _expect(isinstance(settings.get(name, ""), str) and len(settings.get(name, "")) <= 1000)
    if item.type == "text" and settings.get("font", "") not in KNOWN_FONTS:
        # its letters would be stitched in another font
        raise LibraryError(NEWER)
    crop = settings.get("crop")
    _expect(crop is None or len(crop) == 4 and all(_is_number(value, 0, 1) for value in crop) and crop[0] < crop[2] and crop[1] < crop[3])
    _expect(all(COLOR.fullmatch(color) and _is_number(angle, -3600, 3600) for color, angle in (settings.get("angles") or {}).items()))


def _expect(condition: Any) -> None:
    if not condition:
        raise ValueError("unexpected value")


def _is_number(value: Any, low: float, high: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and low <= value <= high


# ---------------------------------------------------------------------------------------------------------- the library

class Library:
    def __init__(self, folder: Path):
        self.folder = folder
        self.projects = self.folder / "projects"
        self.trash = self.folder / "trash"
        self.damaged = self.folder / "damaged"
        self.made = self.folder / "made"
        for directory in (self.projects, self.trash):
            directory.mkdir(parents=True, exist_ok=True)
        self.uploads = Uploads(self.folder / "files")
        self._lock = RLock()
        self._drawing = Lock()
        # how many projects had to be given up since somebody was told about it
        self._lost = 0
        # what has been stitched last for a project, and the projects whose pictures don't show it yet
        self._stitched: Dict[str, Result] = {}
        self._old_pictures: Set[str] = set()

    # ---------------------------------------------------------------------------------------------------------- settings

    def settings(self) -> Dict[str, Any]:
        try:
            settings = json.loads((self.folder / "settings.json").read_text("utf-8"))
            return settings if isinstance(settings, dict) else {}
        except (OSError, ValueError):
            return {}

    def save_settings(self, settings: Any) -> None:
        content = _to_json(settings)
        if not isinstance(settings, dict) or len(content) > MAX_SETTINGS_BYTES:
            raise LibraryError("These settings can't be saved.")
        with self._lock:
            write_atomically(self.folder / "settings.json", content)

    # ---------------------------------------------------------------------------------------------------------- projects

    def list_projects(self, trash: bool = False) -> List[Dict[str, Any]]:
        """The one which was changed last comes first."""
        folder = self.trash if trash else self.projects
        result = []
        with self._lock:
            for project_id in _project_ids(folder):
                data = self._read(folder, project_id)
                if data is not None:
                    width, height = self._read_size(folder, project_id)
                    result.append({"id": project_id, "name": str(data.get("name") or "Untitled"), "changed": _changed(folder / f"{project_id}.json"),
                                   "width": width, "height": height})
        return sorted(result, key=lambda project: project["changed"], reverse=True)

    def load(self, project_id: str) -> Dict[str, Any]:
        with self._lock:
            data = self._read(self.projects, _checked(project_id))
            if data is None:
                raise NotFound("This project could not be found.")
            data["id"] = project_id
            # What can't be saved again must not be opened, all changes would be lost
            read_project(data)
            return data

    def save(self, project_id: str, data: Any) -> Dict[str, str]:
        if isinstance(data, dict):
            data["id"] = _checked(project_id)
        read_project(data)
        with self._lock:
            path = self.projects / f"{project_id}.json"
            if not path.exists() and (self.trash / path.name).exists():
                raise InTrash("This project is in the trash. Restore it first.")
            # What isn't known here is kept: it may come from a newer version of the app
            content = _to_json(data)
            if path.exists():
                previous = path.read_bytes()
                if previous == content:
                    return {"id": project_id, "changed": _changed(path)}
                before = _parse(previous)
                if before is not None:
                    write_atomically(path.with_suffix(".bak"), previous)
                    if before.get("fabric_color") != data.get("fabric_color"):
                        # this needs no new stitches, but a new picture
                        self._old_pictures.add(project_id)
            write_atomically(path, content)
            return {"id": project_id, "changed": _changed(path)}

    def delete(self, project_id: str) -> None:
        self._move(_checked(project_id), self.projects, self.trash)

    def restore(self, project_id: str) -> None:
        with self._lock:
            if (self.projects / f"{_checked(project_id)}.json").exists():
                return
            self._move(project_id, self.trash, self.projects)

    def _move(self, project_id: str, source: Path, target: Path) -> None:
        with self._lock:
            files = [path for path in source.glob(f"{project_id}.*") if path.stem == project_id]
            if not any(path.suffix in (".json", ".bak") for path in files):
                raise NotFound("This project could not be found.")
            # the project comes last, so it is never in its new place without its picture
            for path in sorted(files, key=lambda path: path.suffix == ".json"):
                os.replace(path, target / path.name)

    def _read(self, folder: Path, project_id: str) -> Optional[Dict[str, Any]]:
        """Falls back to the version before if the file is damaged."""
        path = folder / f"{project_id}.json"
        backup = path.with_suffix(".bak")
        data = _parse(_content(path))
        if data is None and (path.exists() or backup.exists()):
            data = _parse(_content(backup))
            for file in (path, backup) if data is None else (path,):
                if file.exists():
                    self.damaged.mkdir(exist_ok=True)
                    shutil.copy2(file, self.damaged / f"{project_id} {datetime.now():%Y-%m-%d %H-%M-%S}{file.suffix}")
            if data is not None:
                logger.warning("project %s was damaged, the version before is used", project_id)
                write_atomically(path, _to_json(data))
            else:
                logger.warning("project %s is damaged, and there is no version before", project_id)
                path.unlink(missing_ok=True)
                backup.unlink(missing_ok=True)
                self._lost += 1
        return data

    def told_about_lost_projects(self) -> str:
        """What the user has to know, only once."""
        with self._lock:
            lost, self._lost = self._lost, 0
        return "" if not lost else LOST.format(count="One project" if lost == 1 else f"{lost} projects", it="it" if lost == 1 else "them")

    # ---------------------------------------------------------------------------------------------------------- pictures

    def stitched(self, project_id: str, result: Result) -> None:
        """Remember what the picture of the project has to show.  It is drawn later, because that takes a moment."""
        with self._lock:
            self._stitched.pop(project_id, None)
            self._stitched[project_id] = result
            self._old_pictures.add(project_id)
            # They need memory.  The last two are the open project, which may get another fabric, and what is tried out for it.
            for old in list(self._stitched)[:-2]:
                if old not in self._old_pictures or len(self._stitched) > MAX_WAITING_PICTURES:
                    del self._stitched[old]
                    self._old_pictures.discard(old)

    def draw_pictures(self) -> None:
        """Draw the pictures of all projects which have changed."""
        with self._lock:
            waiting = list(self._old_pictures)
        for project_id in waiting:
            self._draw_picture(project_id)

    def _draw_picture(self, project_id: str) -> None:
        # one after another, so that an older picture never replaces a newer one
        with self._drawing:
            with self._lock:
                result = self._stitched.get(project_id)
                project = _parse(_content(self.projects / f"{project_id}.json"))
                if project_id not in self._old_pictures or result is None or project is None:
                    # it may be saved in a moment
                    return
                self._old_pictures.remove(project_id)
            size = _to_json({"width": round(result.stats.width, 1), "height": round(result.stats.height, 1)})
            picture = picture_of(result, PROJECT_PICTURE_SIZE, Project.from_dict(project).fabric_color)
            with self._lock:
                if not (self.projects / f"{project_id}.json").exists():
                    return
                try:
                    write_atomically(self.projects / f"{project_id}.size", size)
                    write_atomically(self.projects / f"{project_id}.png", picture)
                except OSError:
                    # The disk may be full.  It is tried again after the next change.
                    self._old_pictures.add(project_id)
                    raise

    def picture(self, project_id: str) -> Path:
        self._draw_picture(_checked(project_id))
        for folder in (self.projects, self.trash):
            path = folder / f"{project_id}.png"
            if path.is_file():
                return path
        raise NotFound("This project has no picture yet.")

    def _read_size(self, folder: Path, project_id: str) -> Tuple[float, float]:
        with self._lock:
            result = self._stitched.get(project_id)
        if result is not None:
            return round(result.stats.width, 1), round(result.stats.height, 1)
        size = _parse(_content(folder / f"{project_id}.size")) or {}
        return size.get("width", 0.0), size.get("height", 0.0)

    # ---------------------------------------------------------------------------------------------------------- cleaning

    def remove_unused_files(self) -> List[str]:
        """Delete uploads which no project uses, also none in the trash.  If a project can't be read nothing is deleted."""
        used: Set[str] = set()
        with self._lock:
            if self.damaged.is_dir() and any(self.damaged.iterdir()):
                return []
            for path in [*self.projects.iterdir(), *self.trash.iterdir()]:
                if path.suffix in (".json", ".bak"):
                    data = _parse(_content(path))
                    if data is None:
                        return []
                    used |= {str(item.get("file")) for item in data.get("items", []) if isinstance(item, dict)}
            return self.uploads.remove_unused(used, UNUSED_DAYS)


def picture_of(result: Result, size: int, fabric_color: str, margin: float = 3.0) -> bytes:
    """The stitches on their fabric."""
    width, height = result.stats.width + 2 * margin, result.stats.height + 2 * margin
    scale = min(size / max(width, height), 12)
    return png(render_stitches(blocks_to_json(result.blocks), result.stats.bounds, scale, fabric_color, margin))


def _checked(project_id: str) -> str:
    if not PROJECT_ID.fullmatch(project_id):
        raise NotFound("This project could not be found.")
    return project_id


def _project_ids(folder: Path) -> List[str]:
    return sorted({path.stem for path in folder.iterdir() if path.suffix in (".json", ".bak") and PROJECT_ID.fullmatch(path.stem)})


def _content(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError:
        return b""


def _parse(content: bytes) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(content)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _to_json(data: Any) -> bytes:
    try:
        return json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False).encode()
    except (TypeError, ValueError) as error:
        raise LibraryError("This can't be saved.") from error


def _changed(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


# ------------------------------------------------------------------------------------------------- files for the machine

@dataclass
class Export:
    file: str
    # name of the stick or folder
    place: str
    safe_to_unplug: bool
    note: str
    path: Path
    # in the library, for when the stick is gone
    copy: Path

    def to_dict(self) -> Dict[str, Any]:
        return {"file": self.file, "place": self.place, "safe_to_unplug": self.safe_to_unplug, "note": self.note}


FULL = "{} is full. Move something from it to your computer, then try again."
REMOVED = "The stick was removed too early, so the design isn't on it. Plug it in and try again."
REMOVED_AFTERWARDS = "The stick was removed too early, so the design on it may be damaged. Plug it in and save it once more."
READ_ONLY = "{} is locked, so nothing can be saved there. Look for a small switch on the stick, or use another one."
FORBIDDEN = "Stitchwell is not allowed to save in {}. You can change that in System Settings, Privacy & Security, Files & Folders."


def export(library: Library, service: Service, project: Project, name: str, drive_id: Optional[str]) -> Export:
    """Write the file for the machine to a stick, or to the Downloads folder if drive_id is None."""
    result = service.result(project)
    problem = next((check for check in result.checks if check.level == "error"), None)
    if problem:
        raise LibraryError(f"{problem.title}. {problem.detail}".strip())
    if not result.blocks:
        raise LibraryError("There is nothing to stitch yet.")
    drive = _find_drive(drive_id) if drive_id is not None else None
    folder, place = (Path(drive.id), drive.name) if drive else (downloads_folder(), DOWNLOADS)

    blocks = service.blocks_for_machine(project)
    title = name.strip() or project.name
    content = pes_bytes(blocks, title)
    copy = library.made / project.id / f"{file_name(title)}.pes"
    shutil.rmtree(copy.parent, ignore_errors=True)
    write_atomically(copy, content)
    _compare(copy, blocks)

    if drive is None:
        folder.mkdir(parents=True, exist_ok=True)
    notes = []
    path, existed = _free_place(folder, file_name(title), content, place)
    if existed:
        notes.append("The same file was already there.")
    else:
        _write(path, content, place, on_stick=drive is not None)
        if path.stem.lower() != file_name(title).lower():
            notes.append(f"There already was another {file_name(title)}.pes, so this one is called {path.name}.")
    if checks.must_be_turned(project.hoop, result.stats):
        notes.append("The design only fits sideways, so it is turned: its top points to the right side of the hoop.")
    safe = drive is not None and _eject(drive, path)
    return Export(path.name, place, safe, " ".join(notes), path, copy)


def _find_drive(drive_id: str) -> native.Drive:
    drives = native.drives()
    usable = [drive for drive in drives if drive.ok]
    drive = next((drive for drive in drives if drive.id == drive_id), usable[0] if not drive_id and len(usable) == 1 else None)
    if drive is None:
        raise LibraryError("This stick isn't plugged in any more. Plug it in and try again.")
    if not drive.ok:
        raise LibraryError(drive.problem or "This stick can't be used.")
    return drive


def _eject(drive: native.Drive, path: Path) -> bool:
    """True: safe to unplug."""
    safe = False
    try:
        safe = native.clean_and_eject(drive, [str(path)])
    except Exception:
        logger.exception("can't eject the stick")
    if not safe and not os.path.exists(path):
        raise LibraryError(REMOVED_AFTERWARDS)
    return safe


def _free_place(folder: Path, name: str, content: bytes, place: str) -> Tuple[Path, bool]:
    """A name which isn't taken, or the place where exactly this file already is."""
    try:
        # FAT and macOS don't see a difference between capital and small letters
        taken = {entry.name.lower(): entry for entry in folder.iterdir()}
    except OSError as error:
        raise _explained(error, place) from error
    number = 1
    while True:
        suffix = f"-{number}" if number > 1 else ""
        path = folder / f"{name[:MAX_NAME_LENGTH - len(suffix)].rstrip('-_')}{suffix}.pes"
        existing = taken.get(path.name.lower())
        if existing is None:
            return path, False
        if existing.is_file() and _content(existing) == content:
            return existing, True
        number += 1


def _write(path: Path, content: bytes, place: str, on_stick: bool) -> None:
    """The file only gets its name when everything has arrived, so there is never half a design."""
    temporary = path.with_name(f"{path.stem}.part")
    try:
        if shutil.disk_usage(path.parent).free < len(content) + 32768:
            raise OSError(errno.ENOSPC, "full")
        with open(temporary, "wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        if _read_from_disk(temporary) != content:
            raise LibraryError(f"The file on {place} has errors. Try again, or use another stick.")
        os.replace(temporary, path)
        if path.stat().st_size != len(content):
            raise LibraryError(f"The file on {place} has errors. Try again, or use another stick.")
    except OSError as error:
        _remove(temporary)
        if on_stick and not path.parent.is_dir():
            raise LibraryError(REMOVED) from error
        raise _explained(error, place) from error
    except LibraryError:
        _remove(temporary)
        raise


def _read_from_disk(path: Path) -> bytes:
    """What really is on the stick, not what the system remembers."""
    with open(path, "rb") as file:
        if sys.platform == "darwin":
            fcntl.fcntl(file, fcntl.F_NOCACHE, 1)
        return file.read()


def _remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
        path.with_name("._" + path.name).unlink(missing_ok=True)
    except OSError:
        pass


def _explained(error: OSError, place: str) -> LibraryError:
    if error.errno in (errno.ENOSPC, errno.EDQUOT, errno.EFBIG):
        return LibraryError(DISK_FULL if place == DOWNLOADS else FULL.format(place))
    if error.errno == errno.EROFS:
        return LibraryError(READ_ONLY.format(place))
    if error.errno in (errno.EACCES, errno.EPERM):
        return LibraryError(FORBIDDEN.format(place))
    if error.errno in (errno.ENOENT, errno.ENXIO, errno.ENODEV, errno.EIO, errno.ENOTDIR):
        return LibraryError(REMOVED)
    logger.error("can't write: %s", error)
    return LibraryError(f"The file could not be saved on {place}. Try again, or use another stick.")


def _compare(path: Path, blocks: Sequence[MachineBlock]) -> None:
    """Read the finished file again: it has to be what was shown on the screen."""
    design = load_design(str(path))
    left, top, right, bottom = bounds(blocks)
    same = (abs(design.width - (right - left) / 10) < 0.11 and abs(design.height - (bottom - top) / 10) < 0.11
            and design.stitches == sum(block.stitches for block in blocks)
            and [block.color for block in design.blocks] == [block.color for block in blocks])
    if not same:
        logger.error("the file for the machine is different: %s × %s mm, %s stitches, %s", design.width, design.height, design.stitches,
                     design.colors)
        raise LibraryError("Something went wrong while making the file for the machine, so it was not saved.")
    offsets = [np.abs(run.points * 10 - (machine.points - (np.array([left + right, top + bottom]) / 2))).max()
               for block, machine_block in zip(design.blocks, blocks) if len(block.runs) == len(machine_block.runs)
               for run, machine in zip(block.runs, machine_block.runs) if len(run.points) == len(machine.points)]
    if offsets and max(offsets) > 0.6:
        logger.error("the file for the machine has stitches at other places: %s", max(offsets))
        raise LibraryError("Something went wrong while making the file for the machine, so it was not saved.")
