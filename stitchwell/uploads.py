# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Files the user has dropped: pictures, embroidery designs and the zip files of design shops.

A file is stored under the hash of its content, so nothing is stored twice and names can't do any harm.  What a file is depends
on its content: many downloads have the wrong extension.
"""

import errno
import hashlib
import json
import logging
import os
import re
import tempfile
import time
import zipfile
import zlib
from base64 import b64decode
from dataclasses import asdict, dataclass, field, replace
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from lxml import etree
from PIL import Image, ImageCms, ImageOps, features

from .designs import Design, DesignError, load_design, readable_extensions
from .digitize.picture import read_picture
from .model import Hoop
from .render import render_stitches

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC = ["heic", "heif"]
except ImportError:
    HEIC = []

logger = logging.getLogger(__name__)

PICTURE_EXTENSIONS = ["jpg", "jpeg", "png", "gif", "webp", "tif", "tiff", "bmp"] + HEIC + (["avif"] if features.check("avif") else []) + ["svg"]
# Pillow opens many more formats, some of them start other programs
PICTURE_FORMATS = {"JPEG": "jpg", "MPO": "jpg", "PNG": "png", "GIF": "gif", "WEBP": "webp", "TIFF": "tif", "BMP": "bmp", "HEIF": "heic",
                   "AVIF": "avif"}
Image.init()
OPENED_FORMATS = [name for name in PICTURE_FORMATS if name in Image.OPEN]
FILE_ID = re.compile(r"[0-9a-f]{32}\.[a-z0-9]{1,5}")

MAX_PICTURE_PIXELS = 120_000_000
# Pictures are never needed bigger than this
PICTURE_SIZE = 2400
# distance of Lab colors, more than the noise of a JPEG file
SAME_COLOR = 12.0
THUMBNAIL_SIZE = 512
DAMAGED = "This file could not be opened. It may be damaged."
DISK_FULL = "Your disk is full. Make some room and try again."
MAX_DESIGN_BYTES = 30_000_000
MAX_SVG_BYTES = 30_000_000

MAX_ZIP_ENTRIES = 20_000
MAX_ZIP_ENTRY_BYTES = 80_000_000
MAX_ZIP_BYTES = 600_000_000
# They all stay in memory
MAX_NESTED_ZIP_BYTES = 300_000_000
MAX_FILES_OF_ZIP = 20

# If a zip file has the same design in several formats, the first of these is used.  DST and EXP have no colors.
BEST_FORMATS = ["pes", "pec", "vp3", "jef", "hus", "xxx", "sew", "shv", "pcs"]
LAST_FORMATS = ["exp", "dst"]
# extensions which other files have too
UNUSUAL_FORMATS = {"dat", "max", "new", "p", "s", "x", "100", "tap", "stc", "gt", "mit", "bro"}

OTHER_SOFTWARE = {
    "emb": "Wilcom", "ofm": "Melco", "art": "Bernina", "jan": "Janome", "be": "Embrilliance", "bx": "Embrilliance", "pof": "Pfaff",
    "vip": "Husqvarna Viking", "vf3": "Husqvarna Viking", "can": "Embroidery Library", "cnd": "Melco", "pxf": "Pulse", "esa": "Embird",
}
CONVERT_FIRST = {
    "pdf": "PDF", "ai": "Illustrator", "eps": "EPS", "psd": "Photoshop", "indd": "InDesign", "doc": "Word", "docx": "Word", "pages": "Pages",
    "afdesign": "Affinity", "afphoto": "Affinity", "procreate": "Procreate", "studio": "Silhouette", "studio3": "Silhouette", "dxf": "DXF",
}
ARCHIVES = {"rar", "7z", "tar", "gz", "tgz", "sit", "sitx"}
UNPACK = "Double-click it in the Finder and drop only the ones you need."
# how a file starts and its extension
STARTS = {b"#PES": "pes", b"#PEC0001": "pec", b"%vsm%": "vp3", b"PK\x03\x04": "zip"}


class UploadError(Exception):
    """This file can't be used.  The message is for the user."""


@dataclass
class File:
    id: str
    name: str
    # "picture" or "design"
    type: str
    # pixels of a picture or mm of a design
    width: float
    height: float
    colors: List[str] = field(default_factory=list)
    stitches: int = 0
    note: str = ""
    # of a picture: "photo", "drawing" (on paper) or "flat" (clip art and logos)
    kind: str = ""
    # The part of a picture without its empty margin: left, top, right, bottom (0...1).  Only the converter knows it exactly.
    content: List[float] = field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])

    @property
    def is_complete(self) -> bool:
        """The first version of the app didn't look at the kind of a picture."""
        return bool(self.kind) or self.type == "design"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Received:
    """What came out of an upload."""
    files: List[File] = field(default_factory=list)
    errors: List[Dict[str, str]] = field(default_factory=list)


class Uploads:
    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------------------------------------------ receive

    def receive(self, uploads: Iterable[Tuple[str, bytes]], hoop: Hoop = Hoop()) -> Received:
        result = Received()
        waiting = _without_other_formats(list(uploads))
        for name, content in waiting:
            try:
                result.files += self._add(name, content, hoop)
            except (UploadError, DesignError) as error:
                result.errors.append({"name": _file_name(name), "error": str(error)})
            except Exception as error:
                logger.exception("upload")
                is_full = isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT)
                result.errors.append({"name": _file_name(name), "error": DISK_FULL if is_full else DAMAGED})
        return result

    def _add(self, name: str, content: bytes, hoop: Hoop) -> List[File]:
        if not content:
            raise UploadError("This file is empty. If it comes from iCloud or a stick, copy it to your Mac first.")
        kind = find_kind(name, content)
        if kind == "zip":
            return self._add_zip(content, hoop)
        return [self._store(name, kind, content)]

    def _store(self, name: str, kind: str, content: bytes, note: str = "") -> File:
        title = _title(name)
        file_id = f"{hashlib.sha256(content).hexdigest()[:32]}.{kind}"
        path = self.directory / file_id
        known = self._read_info(file_id)
        if known is not None and path.is_file() and known.is_complete:
            # Used again: it isn't old any more
            os.utime(path)
            file = replace(known, name=title, note=note or known.note)
            self._write_info(file)
            return file

        if kind == "svg":
            content, embedded = clean_svg(content)
            if embedded is not None:
                return self._store(name, find_kind("picture", embedded), embedded, note)
        write_atomically(path, content)
        try:
            file = self._examine(path, title)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        file.note = " ".join(text for text in (note, file.note) if text)
        self._write_info(file)
        return file

    @staticmethod
    def _examine(path: Path, title: str) -> File:
        if path.suffix == ".svg":
            width, height = _svg_size(path)
            kind, content = _look_at(str(path))
            return File(path.name, title, "picture", round(width), round(height), kind=kind, content=content)
        if path.suffix[1:] in PICTURE_FORMATS.values():
            with _open_picture(path) as image:
                turned = image.getexif().get(0x0112, 1) >= 5
                width, height = image.size[::-1] if turned else image.size
            # it is needed soon anyway
            prepared = prepared_picture(str(path))
            kind, content = _look_at(prepared)
            return File(path.name, title, "picture", width, height, kind=kind, content=content)
        design = load_design(str(path))
        return File(path.name, title, "design", round(design.width, 1), round(design.height, 1), design.colors, design.stitches,
                    _color_note(design, path))

    # ------------------------------------------------------------------------------------------------------ stored files

    def path(self, file_id: str) -> Path:
        path = self.directory / file_id
        if not FILE_ID.fullmatch(file_id) or not path.is_file():
            raise FileNotFoundError("This file is missing.")
        return path

    def info(self, file_id: str) -> File:
        path = self.path(file_id)
        file = self._read_info(file_id)
        if file is None or not file.is_complete:
            file = self._examine(path, file.name if file else "Picture" if path.suffix[1:] in PICTURE_EXTENSIONS else "Design")
            self._write_info(file)
        return file

    def picture(self, file_id: str) -> Path:
        """Something a browser can show."""
        path = self.path(file_id)
        return Path(prepared_picture(str(path))) if path.suffix[1:] in PICTURE_EXTENSIONS else self.thumbnail(file_id)

    def thumbnail(self, file_id: str) -> Path:
        path = self.path(file_id)
        if path.suffix == ".svg":
            return path
        thumbnail = _cache_path(path, "thumbnail.png")
        if not thumbnail.is_file():
            if path.suffix[1:] in PICTURE_EXTENSIONS:
                with Image.open(prepared_picture(str(path))) as image:
                    image.thumbnail((THUMBNAIL_SIZE, THUMBNAIL_SIZE))
                    write_atomically(thumbnail, _encoded(image, "PNG"))
            else:
                write_atomically(thumbnail, design_thumbnail(load_design(str(path))))
        return thumbnail

    def remove_unused(self, used: Set[str], days: float) -> List[str]:
        """Delete files which haven't been needed for a long time."""
        removed = []
        for path in self.directory.iterdir():
            if FILE_ID.fullmatch(path.name) and path.name not in used and time.time() - path.stat().st_mtime > days * 86400:
                path.unlink(missing_ok=True)
                self._info_path(path.name).unlink(missing_ok=True)
                for cached in _cache_path(path, "").parent.glob(f"{path.name}.*"):
                    cached.unlink(missing_ok=True)
                removed.append(path.name)
        return removed

    def _info_path(self, file_id: str) -> Path:
        return self.directory / "info" / f"{file_id}.json"

    def _read_info(self, file_id: str) -> Optional[File]:
        try:
            return File(**json.loads(self._info_path(file_id).read_text("utf-8")))
        except (OSError, ValueError, TypeError):
            return None

    def _write_info(self, file: File) -> None:
        write_atomically(self._info_path(file.id), json.dumps(file.to_dict(), ensure_ascii=False).encode())

    # ------------------------------------------------------------------------------------------------------ zip files

    def _add_zip(self, content: bytes, hoop: Hoop) -> List[File]:
        entries = list(_zip_entries(content, _Budget(MAX_NESTED_ZIP_BYTES)))
        budget = _Budget(MAX_ZIP_BYTES)
        groups = _groups_of_designs(entries)
        pictures = [entry for entry in entries if entry.extension in PICTURE_EXTENSIONS]
        problems: List[str] = []
        files = [self._try(problems, self._best_of_group, group, budget, hoop) for group in groups]
        if not any(files):
            if len(pictures) > MAX_FILES_OF_ZIP:
                raise UploadError(f"There are {len(pictures)} pictures in this zip file. " + UNPACK)
            files = [self._try(problems, self._store_entry, entry, budget) for entry in pictures]
        found = [file for file in files if file is not None]
        if not found:
            others = sorted({OTHER_SOFTWARE[entry.extension] for entry in entries if entry.extension in OTHER_SOFTWARE})
            if others and not problems:
                problems.append(f"This zip file only has files for {' and '.join(others)}. Ask the shop for PES.")
            raise UploadError(problems[-1] if problems else "There are no designs or pictures in this zip file.")
        return found

    @staticmethod
    def _try(problems: List[str], action: Callable[..., File], *args: Any) -> Optional[File]:
        """One damaged file doesn't stop the others."""
        try:
            return action(*args)
        except (DesignError, UploadError) as error:
            problems.append(str(error))
            return None

    def _store_entry(self, entry: '_Entry', budget: '_Budget') -> File:
        content = budget.read(entry)
        return self._store(entry.name, find_kind(entry.name, content), content)

    def _best_of_group(self, group: List['_Entry'], budget: '_Budget', hoop: Hoop) -> File:
        """The same design in several formats and sizes: the best format, and the biggest size which fits into the hoop."""
        problem: Exception = UploadError("This design is damaged.")
        for extension in sorted({entry.extension for entry in group}, key=_format_order):
            sizes = []
            for entry in group:
                if entry.extension == extension:
                    try:
                        data = budget.read(entry)
                        kind = find_kind(entry.name, data)
                        sizes.append(_Size(self._design_of(kind, data), entry, kind, data))
                    except (DesignError, UploadError) as error:
                        problem = error
            if sizes:
                size, note = _best_size(sizes, hoop)
                return self._store(size.entry.display_name, size.kind, size.content, note)
        raise problem

    def _design_of(self, kind: str, content: bytes) -> Design:
        if len(content) > MAX_DESIGN_BYTES or kind not in readable_extensions():
            raise UploadError("This is not an embroidery design.")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / f"design.{kind}"
            path.write_bytes(content)
            return load_design(str(path))


def _groups_of_designs(entries: Sequence['_Entry']) -> List[List['_Entry']]:
    groups: Dict[Tuple[str, ...], List[_Entry]] = {}
    for entry in entries:
        if entry.extension in readable_extensions():
            groups.setdefault(entry.key, []).append(entry)
    usual = [group for group in groups.values() if any(entry.extension not in UNUSUAL_FORMATS for entry in group)]
    if len(usual) > MAX_FILES_OF_ZIP:
        raise UploadError(f"There are {len(usual)} different designs in this zip file. " + UNPACK)
    return usual or list(groups.values())[:MAX_FILES_OF_ZIP]


class _Size(NamedTuple):
    design: Design
    entry: '_Entry'
    kind: str
    content: bytes

    @property
    def area(self) -> float:
        return self.design.width * self.design.height

    @property
    def text(self) -> str:
        return f"{self.design.width:.0f} × {self.design.height:.0f} mm"


def _best_size(sizes: Sequence[_Size], hoop: Hoop) -> Tuple[_Size, str]:
    """And a note for the user if there was a choice."""
    different = len({size.text for size in sizes})
    fitting = [size for size in sizes if _fits(size.design, hoop)]
    if fitting:
        best = max(fitting, key=lambda size: size.area)
        return best, f"This is the biggest of {different} sizes which fits into your hoop ({best.text})." if different > 1 else ""
    best = min(sizes, key=lambda size: size.area)
    return best, f"Even the smallest size in this zip file is bigger than your hoop ({best.text})." if different > 1 else ""


def _fits(design: Design, hoop: Hoop) -> bool:
    # turned by 90 degrees is fine too
    width, height = sorted((design.width, design.height))
    return width <= min(hoop.width, hoop.height) + 0.5 and height <= max(hoop.width, hoop.height) + 0.5


def _format_order(extension: str) -> Tuple[int, str]:
    if extension in BEST_FORMATS:
        return BEST_FORMATS.index(extension), extension
    return (100 if extension in LAST_FORMATS else 200 if extension in UNUSUAL_FORMATS else 50), extension


def _color_note(design: Design, path: Path) -> str:
    if design.has_colors:
        return ""
    return f"{path.suffix[1:].upper()} files have no colors, only the places where the thread changes. The colors here are made up: choose your own."


def _without_other_formats(uploads: List[Tuple[str, bytes]]) -> List[Tuple[str, bytes]]:
    """Somebody has dropped everything from a shop: the same design in all formats, with a picture of it."""
    if len(uploads) < 2:
        return uploads
    best: Dict[str, str] = {}
    formats = set(readable_extensions()) - UNUSUAL_FORMATS
    for name, _content in uploads:
        extension = _extension(name)
        stem = _title(name).lower()
        if extension in formats and (stem not in best or _format_order(extension) < _format_order(best[stem])):
            best[stem] = extension
    return [(name, content) for name, content in uploads
            if not _file_name(name).startswith(".") and best.get(_title(name).lower(), _extension(name)) == _extension(name)]


# ------------------------------------------------------------------------------------------------------------ what is it

def _file_name(name: str) -> str:
    return PurePosixPath(name.replace("\\", "/")).name.strip() or "File"


def _extension(name: str) -> str:
    return PurePosixPath(_file_name(name)).suffix.lower().lstrip(".")


def _title(name: str) -> str:
    """The name for the user, without extension."""
    title = PurePosixPath(_file_name(name)).stem
    return re.sub(r"[\x00-\x1f\x7f]", "", title).strip()[:80] or "Untitled"


def find_kind(name: str, content: bytes) -> str:
    """The extension this file should have.  Raises UploadError with a hint if the app can't use it."""
    extension = _extension(name)
    for start, kind in STARTS.items():
        if content.startswith(start) and not (kind == "zip" and extension in CONVERT_FIRST):
            return kind
    if _is_svg(extension, content):
        return "svg"
    kind = _picture_kind(content)
    if kind:
        return kind
    if content[:3] == b"LA:" and b"ST:" in content[:64]:
        return "dst"
    problem = _why_not(extension, content)
    if problem:
        raise UploadError(problem)
    if len(content) > MAX_DESIGN_BYTES:
        raise UploadError("This file is too big for an embroidery design.")
    return extension


def _why_not(extension: str, content: bytes) -> str:
    """Why this isn't a design, "" if it could be one."""
    if content[:5] == b"%PDF-" or extension in CONVERT_FIRST:
        kind = "PDF" if content[:5] == b"%PDF-" else CONVERT_FIRST[extension]
        return f"{kind} files can't be used directly. Open it, export it as PNG or SVG and drop that."
    if content[:4] == b"Rar!" or content[:6] == b"7z\xbc\xaf\x27\x1c" or extension in ARCHIVES:
        return "This is a packed file which the app can't open. Unpack it first and drop the PES file."
    if _start_of_text(content).startswith((b"<!doctype html", b"<html")):
        return "This is a web page and not a design. Download the file again from the shop."
    if extension in OTHER_SOFTWARE:
        return f"This is a working file of {OTHER_SOFTWARE[extension]}. Only that software can open it: export it as PES, or ask the shop for PES."
    if extension in PICTURE_EXTENSIONS:
        return "This picture is damaged."
    return "" if extension in readable_extensions() else "The app can't use this kind of file. Pictures and embroidery designs work."


def _start_of_text(content: bytes) -> bytes:
    return content[:1024].lstrip(b"\xef\xbb\xbf \t\r\n").lower()


def _is_svg(extension: str, content: bytes) -> bool:
    start = _start_of_text(content)
    begins_like_xml = start.startswith((b"<?xml", b"<!--", b"<!doctype svg"))
    return extension == "svgz" or start.startswith(b"<svg") or begins_like_xml and b"<svg" in content[:50000]


def _picture_kind(content: bytes) -> str:
    try:
        with Image.open(BytesIO(content), formats=OPENED_FORMATS) as image:
            return PICTURE_FORMATS[image.format or ""]
    except Image.DecompressionBombError as error:
        raise UploadError("This picture is too large. Make it smaller first.") from error
    except Exception:
        return ""


# ------------------------------------------------------------------------------------------------------------- pictures

def _cache_path(path: Path, ending: str) -> Path:
    return path.parent / "cache" / f"{path.name}.{ending}"


def _open_picture(path: Path) -> Image.Image:
    try:
        image = Image.open(path, formats=OPENED_FORMATS)
    except Exception as error:
        raise UploadError("This picture is damaged.") from error
    if image.width * image.height > MAX_PICTURE_PIXELS:
        raise UploadError(f"This picture is too large ({image.width:,} × {image.height:,} pixels). Make it smaller first.")
    if min(image.size) < 16:
        raise UploadError(f"This picture is too small ({image.width} × {image.height} pixels).")
    return image


def prepared_picture(path: str) -> str:
    """The picture in a form everything understands: upright, sRGB with 8 bits, not too big, PNG or JPEG.  SVG files stay as they are.

    A picture which is like that already is used itself, because writing it once more would change its pixels."""
    source = Path(path)
    if source.suffix.lower() in (".svg", ".svgz"):
        return path
    for ending in ("ready.jpg", "ready.png"):
        if _cache_path(source, ending).is_file():
            return str(_cache_path(source, ending))
    with _open_picture(source) as image:
        try:
            if _is_ready(image):
                return path
            # what gets smaller has new pixels anyway, everything else has to keep them
            as_jpeg = image.format in ("JPEG", "MPO", "HEIF", "AVIF", "WEBP") and max(image.size) > PICTURE_SIZE
            if image.format in ("JPEG", "MPO"):
                # much faster for photos of a camera
                image.draft("RGB", (PICTURE_SIZE, PICTURE_SIZE))
            picture = _upright_srgb(image)
        except UploadError:
            raise
        except Exception as error:
            raise UploadError("This picture is damaged.") from error
    as_jpeg = as_jpeg and picture.mode == "RGB"
    target = _cache_path(source, "ready.jpg" if as_jpeg else "ready.png")
    write_atomically(target, _encoded(picture, "JPEG" if as_jpeg else "PNG"))
    return str(target)


def _is_ready(image: Image.Image) -> bool:
    return (image.format in ("JPEG", "PNG") and image.mode == "RGB" and max(image.size) <= PICTURE_SIZE
            and image.getexif().get(0x0112, 1) == 1 and _is_srgb(image.info.get("icc_profile")))


def _is_srgb(profile: Optional[bytes]) -> bool:
    if not profile:
        return True
    try:
        return "srgb" in ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(BytesIO(profile))).lower()
    except (ImageCms.PyCMSError, OSError):
        return False


def _look_at(path: str) -> Tuple[str, List[float]]:
    """The kind of the picture and where it isn't empty, see File."""
    whole = [0.0, 0.0, 1.0, 1.0]
    try:
        picture = read_picture(path, 100.0, None)
    except Exception as error:
        if path.endswith(".svg"):
            # it was read before, so there is something in it which can't be drawn
            return "flat", whole
        raise UploadError("This picture is damaged.") from error
    visible = picture.opaque
    if visible is None:
        edge = np.concatenate([picture.lab[0], picture.lab[-1], picture.lab[:, 0], picture.lab[:, -1]])
        margin = np.median(edge, axis=0)
        if picture.kind != "flat" or (np.linalg.norm(edge - margin, axis=1) < SAME_COLOR).mean() < 0.98:
            return picture.kind, whole
        visible = np.linalg.norm(picture.lab - margin, axis=2) > SAME_COLOR
    rows, columns = (np.flatnonzero(visible.any(axis=axis)) for axis in (1, 0))
    if not len(rows):
        return picture.kind, whole
    height, width = visible.shape
    box = columns[0] / width, rows[0] / height, (columns[-1] + 1) / width, (rows[-1] + 1) / height
    return picture.kind, [round(float(value), 4) for value in box]


def _upright_srgb(image: Image.Image) -> Image.Image:
    profile = image.info.get("icc_profile")
    has_alpha = image.mode in ("RGBA", "LA", "PA", "La", "RGBa") or "transparency" in image.info
    if image.mode.startswith("I") or image.mode == "F":
        values = np.asarray(image, dtype=np.float64)
        top = 65535 if values.max() > 255 else 255
        image = Image.fromarray(np.clip(values * 255 / top, 0, 255).astype(np.uint8))
        profile = None
    picture = ImageOps.exif_transpose(image)
    if picture.mode == "P":
        picture = picture.convert("RGBA" if has_alpha else "RGB")
    if profile and picture.mode in ("RGB", "RGBA", "CMYK", "L"):
        try:
            alpha = picture.getchannel("A") if picture.mode == "RGBA" else None
            base = picture.convert("RGB") if alpha else picture
            source = ImageCms.ImageCmsProfile(BytesIO(profile))
            converted = ImageCms.profileToProfile(base, source, ImageCms.createProfile("sRGB"), outputMode="RGB")
            if converted is not None:
                if alpha:
                    converted.putalpha(alpha)
                picture = converted
        except (ImageCms.PyCMSError, OSError, ValueError):
            # a strange profile, the colors are close enough without it
            pass
    picture = picture.convert("RGBA" if has_alpha else "RGB")
    if has_alpha and picture.getextrema()[3][0] == 255:
        picture = picture.convert("RGB")
    picture.thumbnail((PICTURE_SIZE, PICTURE_SIZE), Image.Resampling.LANCZOS)
    picture.info.clear()
    return picture


def _encoded(image: Image.Image, image_format: str) -> bytes:
    file = BytesIO()
    options: Dict[str, Any] = {"quality": 97, "subsampling": 0} if image_format == "JPEG" else {"compress_level": 3}
    image.save(file, image_format, **options)
    return file.getvalue()


def design_thumbnail(design: Design) -> bytes:
    blocks = [{"color": block.color, "runs": [{"points": run.points} for run in block.runs]} for block in design.blocks]
    size = max(design.width, design.height) + 6
    bounds = (-design.width / 2, -design.height / 2, design.width / 2, design.height / 2)
    return png(render_stitches(blocks, bounds, min(THUMBNAIL_SIZE / size, 12), "#f4f1ea"))


def png(image: np.ndarray) -> bytes:
    return cv2.imencode(".png", image)[1].tobytes()


# ----------------------------------------------------------------------------------------------------------------- SVG

SVG = "{http://www.w3.org/2000/svg}"
XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
ACTIVE_ELEMENTS = {"script", "foreignObject", "iframe", "object", "embed", "handler", "listener", "animate", "set", "animateTransform",
                   "animateMotion"}
DRAWN_ELEMENTS = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "text"}


def clean_svg(content: bytes) -> Tuple[bytes, Optional[bytes]]:
    """The file without scripts, links and definitions in its header.  If it is only a wrapper for a photo, the photo is the second value."""
    root = _parse_svg(content)
    for element in [element for element in root.iter() if isinstance(element.tag, str)]:
        parent = element.getparent()
        if etree.QName(element).localname in ACTIVE_ELEMENTS and parent is not None:
            parent.remove(element)
        else:
            _remove_links(element)

    pictures = []
    drawn = False
    for element in root.iter(f"{SVG}*"):
        name = etree.QName(element).localname
        drawn = drawn or name in DRAWN_ELEMENTS and not _is_definition(element)
        link = (element.get("href") or element.get(XLINK_HREF) or "").strip()
        if name == "image" and ";base64," in link[:100]:
            pictures.append(link.split(",", 1)[1])
    embedded = None
    if pictures and not drawn:
        try:
            embedded = b64decode(max(pictures, key=len))
        except ValueError:
            pass
    return etree.tostring(root, encoding="utf-8", xml_declaration=True), embedded


def _parse_svg(content: bytes) -> etree._Element:
    if content[:2] == b"\x1f\x8b":
        try:
            content = zlib.decompressobj(31).decompress(content, MAX_SVG_BYTES + 1)
        except zlib.error as error:
            raise UploadError("This SVG file is damaged.") from error
    if len(content) > MAX_SVG_BYTES:
        raise UploadError("This SVG file is too big. Export it as PNG and drop that.")
    # The limits of the parser stay on: they stop files which grow to gigabytes
    parser = etree.XMLParser(resolve_entities="internal", no_network=True, load_dtd=False, huge_tree=False, remove_pis=True, recover=False)
    try:
        root = etree.fromstring(content, parser)
    except etree.XMLSyntaxError as error:
        raise UploadError("This SVG file is damaged. Export it again or use PNG.") from error
    if etree.QName(root).localname != "svg":
        raise UploadError("This is not an SVG picture.")
    return root


def _remove_links(element: etree._Element) -> None:
    for attribute, value in list(element.attrib.items()):
        name = etree.QName(attribute).localname.lower()
        links_outside = name == "href" and not value.strip().startswith(("#", "data:image/")) or \
            "url(" in value and "url(#" not in re.sub(r"[\s'\"]", "", value)
        if name.startswith("on") or links_outside:
            del element.attrib[attribute]
    if etree.QName(element).localname == "style" and element.text:
        element.text = re.sub(r"@import[^;]*;?|url\((?!\s*['\"]?#)[^)]*\)", "", element.text)


def _is_definition(element: etree._Element) -> bool:
    return any(etree.QName(parent).localname in ("defs", "clipPath", "mask", "symbol", "pattern") for parent in element.iterancestors()
               if isinstance(parent.tag, str))


def _svg_size(path: Path) -> Tuple[float, float]:
    root = etree.parse(str(path), etree.XMLParser(resolve_entities=False, no_network=True)).getroot()
    box = re.split(r"[\s,]+", (root.get("viewBox") or "").strip())
    sizes: List[Optional[float]] = [_number(root.get("width")), _number(root.get("height"))]
    if len(box) == 4 and (_number(box[2]) or 0) > 0 and (_number(box[3]) or 0) > 0:
        # the size on paper doesn't matter, only the shape
        sizes = [_number(box[2]), _number(box[3])]
    width, height = sizes
    if not width or not height or width <= 0 or height <= 0:
        return 100.0, 100.0
    factor = max(1.0, 100 / min(width, height))
    return width * factor, height * factor


def _number(text: Optional[str]) -> Optional[float]:
    match = re.match(r"\s*(-?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*(%?)", text or "")
    return float(match.group(1)) if match and not match.group(2) else None


# ----------------------------------------------------------------------------------------------------------- zip files

# "5x7", "4 x 4 in", "130x180mm" or "2.5 inch"
_LENGTH, _UNIT = r"(?<![a-z0-9.])\d+(?:[.,]\d+)?\s*", r"(?:inches|inch|in|mm|cm|[\"”])"
SIZE = re.compile(rf"{_LENGTH}{_UNIT}?\s*(?:x|×|by)\s*\d+(?:[.,]\d+)?\s*{_UNIT}?(?![a-z0-9])|{_LENGTH}{_UNIT}(?![a-z0-9])", re.IGNORECASE)
FORMAT_NAMES = {"pes", "pec", "dst", "jef", "exp", "vp3", "vip", "hus", "xxx", "pcs", "shv"}
NO_NAMES = {"files", "file", "format", "formats", "embroidery", "machine", "design", "designs", "hoop", "size", "sizes", "small", "medium", "large",
            "xlarge", "mini", "brother", "babylock", "janome", "tajima", "pfaff", "husqvarna", "viking", "singer", "bernina", "melco", "version"}


class _Entry(NamedTuple):
    archive: zipfile.ZipFile
    info: zipfile.ZipInfo
    # with folders
    path: str

    @property
    def name(self) -> str:
        return _file_name(self.path)

    @property
    def extension(self) -> str:
        return _extension(self.path)

    @property
    def key(self) -> Tuple[str, ...]:
        """The same for all formats and sizes of a design."""
        parts = PurePosixPath(self.path).with_suffix("").parts
        names = [_without_sizes(part, FORMAT_NAMES | NO_NAMES).lower() for part in parts]
        names = [name for name in names if name]
        # Some shops only write sizes on the files and the name on the folder
        return tuple(dict.fromkeys(names)) or ("design",)

    @property
    def display_name(self) -> str:
        parts = PurePosixPath(self.path).with_suffix("").parts
        name = next((name for name in (_without_sizes(part, FORMAT_NAMES) for part in reversed(parts)) if name), "Design")
        return f"{name}.{self.extension}"


def _without_sizes(name: str, unwanted: Set[str]) -> str:
    spaced = SIZE.sub(" ", re.sub(r"_", " ", name))
    words = [word for word in re.split(r"\s+", spaced) if word.strip("-+.,()[]").lower() not in unwanted]
    return re.sub(r"\s+", " ", re.sub(r"[-\s(\[]+$|^[-\s)\]]+|\(\s*\)|\[\s*\]", "", " ".join(words))).strip()


class _Budget:
    """Stops files which get much bigger when they are unpacked than they should."""

    def __init__(self, size: int):
        self.left = size

    def read(self, entry: _Entry) -> bytes:
        content = _unpack(entry.archive, entry.info, min(self.left, MAX_ZIP_ENTRY_BYTES))
        self.left -= len(content)
        return content


def _unpack(archive: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int) -> bytes:
    if info.flag_bits & 1:
        raise UploadError("This zip file has a password. Unpack it in the Finder and drop the PES file.")
    try:
        with archive.open(info) as file:
            content = file.read(limit + 1)
    except (zipfile.BadZipFile, zlib.error, EOFError, OSError) as error:
        raise UploadError("This zip file is damaged. Download it again.") from error
    except (NotImplementedError, RuntimeError) as error:
        raise UploadError("This zip file can't be opened here. Double-click it in the Finder and drop the PES file.") from error
    if len(content) > limit:
        raise UploadError("The files in this zip file are too big.")
    return content


def _zip_entries(content: bytes, budget: _Budget, folder: str = "", depth: int = 0) -> Iterator[_Entry]:
    try:
        archive = zipfile.ZipFile(BytesIO(content))
        infos = archive.infolist()
    except (zipfile.BadZipFile, OSError, ValueError, NotImplementedError) as error:
        raise UploadError("This zip file is damaged. Download it again.") from error
    if len(infos) > MAX_ZIP_ENTRIES:
        raise UploadError("There are too many files in this zip file. Unpack it in the Finder and drop only what you need.")
    for info in infos:
        path = PurePosixPath(folder + _zip_name(info))
        if info.is_dir() or "__MACOSX" in path.parts or path.name.startswith("."):
            continue
        entry = _Entry(archive, info, str(path))
        if entry.extension != "zip":
            yield entry
        elif depth < 2:
            # one zip file for each format is common
            try:
                yield from _zip_entries(budget.read(entry), budget, f"{path.with_suffix('')}/", depth + 1)
            except UploadError:
                continue


def _zip_name(info: zipfile.ZipInfo) -> str:
    name = info.filename
    if not info.flag_bits & 0x800:
        # Many programs write UTF-8 without saying so
        try:
            name = name.encode("cp437").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return "/".join(part for part in name.replace("\\", "/").split("/") if part not in ("", ".", ".."))


# ---------------------------------------------------------------------------------------------------------------- disk

def write_atomically(path: Path, content: bytes) -> None:
    """Either the old or the new content is there, also if the power fails."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".new-")
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
