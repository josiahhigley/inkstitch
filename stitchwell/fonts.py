# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""The embroidery fonts: which ones are offered and how their letters are read.

The fonts come with Ink/Stitch.  Every letter is a group of satin columns and running stitches in an SVG file which can be
several megabytes big, so letters are only read when they are needed.
"""

import json
import lzma
import os
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from threading import RLock
from typing import Any, Dict, List, Optional, Tuple, cast
from unicodedata import normalize

import inkex
import numpy as np
from lib.elements import EmbroideryElement
from lib.svg import PIXELS_PER_MM
from lib.svg.guides import get_guides
from lib.svg.tags import (CONNECTION_END, CONNECTION_START, INKSCAPE_LABEL, SVG_PATH_TAG, SVG_USE_TAG, XLINK_HREF)
from lib.svg.units import get_viewbox_transform
from lib.update import INKSTITCH_SVG_VERSION, update_legacy_params
from lib.utils import get_bundled_dir

INKSTITCH_NAMESPACE = "{http://inkstitch.org/namespace}"
GLYPH_LAYER = "GlyphLayer-"
COMMAND_SYMBOL = "#inkstitch_"
# parsed files which are kept: they are big, the letters which are made from them are small
OPEN_FILES = 3

# one subpath of a path: cubic Bézier curves with shape (number of curves, 4 control points, 2)
Curves = np.ndarray


@dataclass(frozen=True)
class FontInfo:
    """A font as it is offered.  All heights are the height of a capital letter in mm."""
    # the folder of the font.  It is saved in projects.
    id: str
    name: str
    styles: Tuple[str, ...]
    # Below min the thin strokes get too narrow for 40 wt thread on cotton
    min: float
    max: float
    # height of a capital letter at the original size of the font
    capital: float
    # a good size to start with
    size: float = 20.0
    # a version of the same font with settings for small letters, which is used below this height
    small: str = ""
    small_below: float = 0.0
    # letters are joined like handwriting
    script: bool = False
    # looks good with single big letters
    monogram: bool = False
    capitals_only: bool = False
    # letters with é, ñ, ü and the others of Western Europe
    accents: bool = True
    colors: int = 1
    # fonts with several colors: the color of the font which becomes the color of the text
    main_color: str = ""
    note: str = ""

    def folder(self, height: float) -> str:
        return self.small if self.small and height < self.small_below else self.id

    @property
    def folders(self) -> List[str]:
        return [self.id, self.small] if self.small else [self.id]


@dataclass
class Stroke:
    """One path of a letter: a satin column, a line or an area.  The unit is pixels, the letter starts at x = 0."""
    curves: List[Curves]
    # stroke or fill color in the font
    color: str
    filled: bool
    width: float
    # parameters of Ink/Stitch without prefix
    params: Dict[str, str]
    # {"ending_point": (x, y)}
    commands: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    @property
    def is_satin(self) -> bool:
        return not self.filled and self.params.get('satin_column', '').lower() in ('true', '1', 'yes') and (len(self.curves) > 1 or self.width > 1)

    @property
    def starts_anywhere(self) -> bool:
        """The satin starts where the thread comes from."""
        return self.is_satin and self.params.get('start_at_nearest_point') != "False" and "starting_point" not in self.commands

    @property
    def start(self) -> np.ndarray:
        if "starting_point" in self.commands:
            return np.array(self.commands["starting_point"])
        if self.is_satin:
            return (self.curves[0][0, 0] + self.curves[1][0, 0]) / 2 if len(self.curves) > 1 else self.curves[0][0, 0]
        return self.curves[0][0, 0]

    @property
    def order(self) -> int:
        """Colors of all letters are stitched in this order."""
        try:
            return int(self.params.get('color_sort_index', 0))
        except ValueError:
            return 0


@dataclass
class Glyph:
    name: str
    strokes: List[Stroke]
    # distance between the origin in the file and the left edge of the letter
    min_x: float
    width: float


class FontFile:
    """The letters of one folder."""

    def __init__(self, folder: str):
        self.folder = folder
        self.path = os.path.join(get_bundled_dir("fonts"), "src", folder)
        self.metadata = self._read_metadata()
        self._glyphs: Dict[str, Optional[Glyph]] = {}

    def _read_metadata(self) -> Dict[str, Any]:
        path = os.path.join(self.path, "font.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8-sig") as metadata:
                return json.load(metadata)
        with lzma.open(path + ".xz", "rt", encoding="utf-8-sig") as metadata:
            return json.load(metadata)

    @property
    def size(self) -> float:
        return float(self.metadata["size"])

    @property
    def leading(self) -> float:
        return float(self.metadata.get("leading") or 100)

    @property
    def word_spacing(self) -> float:
        return float(self.metadata.get("horiz_adv_x_space") or 20)

    @property
    def names(self) -> List[str]:
        return self.metadata.get("glyphs", [])

    def advance(self, glyph: Glyph) -> float:
        """The distance from the left edge of a letter to the origin of the next one."""
        advances = self.metadata.get("horiz_adv_x") or {}
        default = self.metadata.get("horiz_adv_x_default")
        if default is None:
            default = glyph.width + glyph.min_x
        return float(advances.get(glyph.name, default)) - glyph.min_x

    def kerning(self, left: str, right: str) -> float:
        pairs = self.metadata.get("kerning_pairs") or {}
        return float(pairs.get(f"{left} {right}", pairs.get(left + right, 0)))

    def glyph(self, name: str) -> Optional[Glyph]:
        if name not in self._glyphs:
            with _lock:
                document = _open_document(self.path)
                layer = document.layers.get(name)
                self._glyphs[name] = None if layer is None else document.read_glyph(name, layer)
        return self._glyphs[name]


_lock = RLock()
_files: Dict[str, FontFile] = {}
_documents: "OrderedDict[str, _Document]" = OrderedDict()


def font_file(folder: str) -> FontFile:
    if folder not in _files:
        _files[folder] = FontFile(folder)
    return _files[folder]


def _open_document(path: str) -> "_Document":
    document = _documents.pop(path, None) or _Document(path)
    _documents[path] = document
    while len(_documents) > OPEN_FILES:
        _documents.popitem(last=False)
    return document


class _Document:
    def __init__(self, path: str):
        self.baseline_correction = BASELINES.get(os.path.basename(path), 0.0) * PIXELS_PER_MM
        self.layers: Dict[str, inkex.BaseElement] = {}
        self.baselines: Dict[int, float] = {}
        self.roots = [self._load(file) for file in self._svg_files(path)]
        for root in self.roots:
            baseline = next((guide.position.y for guide in get_guides(root) if guide.label == "baseline"), 0.0)
            for group in root.iter(inkex.addNS('g', 'svg')):
                label = group.get(INKSCAPE_LABEL) or ""
                if label.startswith(GLYPH_LAYER):
                    self.layers[normalize('NFC', label[len(GLYPH_LAYER):])] = group
            self.baselines[id(root)] = baseline

    @staticmethod
    def _svg_files(path: str) -> List[str]:
        """Text from left to right is in ltr.svg or in a folder with several files."""
        for name in ("ltr", "→"):
            files = [os.path.join(path, name + extension) for extension in (".svg", ".svg.xz")]
            if os.path.isdir(os.path.join(path, name)):
                files += [os.path.join(path, name, file) for file in sorted(os.listdir(os.path.join(path, name)))
                          if file.endswith((".svg", ".svg.xz"))]
            files = [file for file in files if os.path.isfile(file)]
            if files:
                return files
        raise FileNotFoundError(f"There are no letters in {path}")

    @staticmethod
    def _load(file: str) -> inkex.SvgDocumentElement:
        if file.endswith(".xz"):
            with lzma.open(file, "rb") as stream:
                return inkex.load_svg(stream).getroot()
        return inkex.load_svg(file).getroot()

    def read_glyph(self, name: str, layer: inkex.BaseElement) -> Optional[Glyph]:
        root = layer.getroottree().getroot()
        page = np.array(get_viewbox_transform(root).matrix)
        version = root.xpath("//*[local-name()='inkstitch_svg_version']//text()")
        file_version = int(version[0]) if version and version[0].isdigit() else 0

        strokes: List[Stroke] = []
        by_id: Dict[str, Stroke] = {}
        for node in layer.iterdescendants(SVG_PATH_TAG):
            if node.get(CONNECTION_END) or node.get(CONNECTION_START):
                continue
            stroke = _read_stroke(node, _multiply(page, _composed_matrix(node)), file_version)
            if stroke:
                strokes.append(stroke)
                by_id[node.get('id', '')] = stroke
        if not strokes:
            return None
        self._read_commands(layer, page, by_id)

        # rungs only show the direction of the stitches, but the fonts are spaced with them
        points = np.concatenate([sample_curves(curves, 16).reshape(-1, 2) for stroke in strokes for curves in stroke.curves])
        left, right = points[:, 0].min(), points[:, 0].max()
        offset = np.array([left, self.baselines[id(root)] + self.baseline_correction])
        for stroke in strokes:
            stroke.curves = [curves - offset for curves in stroke.curves]
            stroke.commands = {command: (x - offset[0], y - offset[1]) for command, (x, y) in stroke.commands.items()}
        return Glyph(name, strokes, float(left), float(right - left))

    @staticmethod
    def _read_commands(layer: inkex.BaseElement, page: np.ndarray, by_id: Dict[str, Stroke]) -> None:
        targets = {connector.get(CONNECTION_START, "")[1:]: connector.get(CONNECTION_END, "")[1:]
                   for connector in layer.iterdescendants(SVG_PATH_TAG) if connector.get(CONNECTION_END)}
        for symbol in layer.iterdescendants(SVG_USE_TAG):
            href = symbol.get(XLINK_HREF, "")
            stroke = by_id.get(targets.get(symbol.get('id'), ""))
            if stroke and href.startswith(COMMAND_SYMBOL):
                matrix = _multiply(page, _composed_matrix(symbol))
                position = matrix[:, :2] @ (float(symbol.get('x', 0)), float(symbol.get('y', 0))) + matrix[:, 2]
                command = re.sub(r"[-\d]+$", "", href[len(COMMAND_SYMBOL):])
                if command == "trim":
                    stroke.params['trim_after'] = "True"
                else:
                    stroke.commands[command] = (float(position[0]), float(position[1]))


def sample_curves(curves: Curves, steps: int) -> np.ndarray:
    """Points on the curves with shape (number of curves, steps + 1, 2)."""
    t = np.linspace(0, 1, steps + 1)[:, None]
    weights = np.hstack([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3])
    return np.einsum('tp,cpx->ctx', weights, curves)


def _multiply(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return np.hstack([first[:, :2] @ second[:, :2], (first[:, :2] @ second[:, 2] + first[:, 2])[:, None]])


def _composed_matrix(node: inkex.BaseElement) -> np.ndarray:
    matrix = np.eye(3)[:2]
    ancestor: Optional[inkex.BaseElement] = node
    while ancestor is not None:
        transform = ancestor.get('transform')
        if transform:
            matrix = _multiply(np.array(inkex.Transform(transform).matrix), matrix)
        ancestor = ancestor.getparent()
    return matrix


def _inherited(node: inkex.BaseElement, name: str, default: str) -> str:
    """A style property.  This is a lot faster than the full cascade of CSS, which the fonts don't need."""
    ancestor: Optional[inkex.BaseElement] = node
    while ancestor is not None:
        match = re.search(rf"(?:^|;)\s*{name}\s*:\s*([^;]+)", ancestor.get('style') or "")
        value = match.group(1).strip() if match else ancestor.get(name)
        if value and value != "inherit":
            return value
        ancestor = ancestor.getparent()
    return default


def _is_hidden(node: inkex.BaseElement) -> bool:
    ancestor = node
    # the layers of all letters are hidden
    while not (ancestor.get(INKSCAPE_LABEL) or "").startswith(GLYPH_LAYER):
        if re.search(r"display\s*:\s*none", ancestor.get('style') or "") or ancestor.get('display') == "none":
            return True
        ancestor = ancestor.getparent()
    return False


def _read_stroke(node: inkex.BaseElement, matrix: np.ndarray, file_version: int) -> Optional[Stroke]:
    d = node.get('d')
    if not d or _is_hidden(node):
        return None
    if file_version < INKSTITCH_SVG_VERSION:
        # the names and meanings of some parameters have changed
        copy = inkex.PathElement(attrib=dict(node.attrib))
        copy.style = inkex.Style({name: _inherited(node, name, default) for name, default in (('stroke', 'none'), ('fill', 'none'))})
        update_legacy_params(_EMPTY_DOCUMENT, EmbroideryElement(copy), file_version, INKSTITCH_SVG_VERSION)
        attributes = dict(copy.attrib)
    else:
        attributes = dict(node.attrib)
    params = {name[len(INKSTITCH_NAMESPACE):]: value for name, value in attributes.items()
              if name.startswith(INKSTITCH_NAMESPACE) and value.strip()}

    fill, line = _inherited(node, 'fill', 'black'), _inherited(node, 'stroke', 'none')
    filled = fill != 'none' and _inherited(node, 'fill-opacity', '1') != '0' and 'satin_column' not in params
    if not filled and line == 'none':
        return None
    curves = [subpath for subpath in _to_curves(d, matrix)]
    if not curves:
        return None
    width = inkex.units.convert_unit(_inherited(node, 'stroke-width', '1'), 'px') * np.sqrt(abs(np.linalg.det(matrix[:, :2])))
    return Stroke(curves, _to_hex(fill if filled else line), filled, float(width), params)


def _to_curves(d: str, matrix: np.ndarray) -> List[Curves]:
    result = []
    for subpath in inkex.Path(d).to_superpath():
        points = np.array(subpath, dtype=float)
        if len(points) < 2:
            continue
        curves = np.stack([points[:-1, 1], points[:-1, 2], points[1:, 0], points[1:, 1]], axis=1)
        result.append(curves @ matrix[:, :2].T + matrix[:, 2])
    return result


def _to_hex(color: str) -> str:
    try:
        rgb = list(cast(Any, inkex.Color(color)).to('rgb'))[:3]
    except (ValueError, inkex.ColorError):
        rgb = [0, 0, 0]
    return "#%02x%02x%02x" % tuple(int(channel) for channel in rgb)


_EMPTY_DOCUMENT = inkex.load_svg('<svg xmlns="http://www.w3.org/2000/svg"/>').getroot()


# The line on which the letters stand is not where the file of these fonts says (mm)
BASELINES = {"allegria55": 1.9, "bluenesia_satin": 51.8, "chicken_scratch": 5.9, "colorful": 1.6, "cooper_marif": 1.1, "decadent_flowers_monogram": 10.0,
             "dinomouse72": 50.9, "emilio_20": -1.6, "emilio_20_simple": -5.0, "emilio_20_simple_small": -5.0, "manga_impact": 40.5,
             "montecarlo": 41.1, "violin_serif": 8.1, "western_light": 1.7}

FONTS: List[FontInfo] = []
