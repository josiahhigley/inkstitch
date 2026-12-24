# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Names and monograms: places the letters of an embroidery font, stitches them for the fabric and draws samples.

Letters are stitched once for each size and fabric and then only moved, so typing one more letter or bending the text is fast.
Lengths are pixels (96 per inch) like in the stitch engine, if the name doesn't say mm.
"""

import logging
import math
import re
from collections import OrderedDict
from copy import copy
from dataclasses import dataclass, field, replace
from threading import RLock
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from unicodedata import normalize

import cv2
import inkex
import numpy as np
from lib.elements import EmbroideryElement, FillStitch, SatinColumn
from lib.elements import Stroke as StrokeElement
from lib.stitch_plan.lock_stitch import LockStitch
from lib.stitch_plan.stitch import Stitch
from lib.stitch_plan.stitch_group import StitchGroup
from lib.stitches.running_stitch import even_running_stitch
from lib.svg import PIXELS_PER_MM
from lib.svg.tags import INKSTITCH_ATTRIBS
from lib.utils.geometry import Point as EnginePoint
from lib.utils.threading import ExitThread
from shapely import GEOSException, make_valid, union_all
from shapely.affinity import affine_transform
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points

from .digitize.words import is_rough
from .fabrics import Fabric, get_fabric
from .fonts import CIRCLE_FONT, FONTS, FontInfo
from .glyphs import Curves, Glyph, Stroke, font_file, sample_curves
from .hand_stitches import THREAD_MM, WIDTH_MM, hand_stitches
from .model import TextSettings
from .units import listed

logger = logging.getLogger(__name__)

# All fonts with one color use the same one, so the chosen thread stays when the font is changed
TEXT_COLOR = "#000000"
# looks the same, but can have its own thread
FRAME_COLOR = "#000001"

# A thread on top of the fabric between two letters is cut if it is longer than this
VISIBLE_THREAD_MM = 0.6
TRAVEL_STITCH_MM = 2.0
# Satin of a normal font is stitched with the density for the fabric.  Everything else is decoration and stays as it is.
NORMAL_SATIN_SPACING = (0.2, 0.46)
# Lines thinner than this disappear in the fabric
MIN_SATIN_MM = 0.9
# How wide single lines are at the size of the font (mm)
LINE_WIDTH_MM = 0.5
# Letters of this height are readable on every fabric
BIG_LETTERS_MM = 30
# half a megabyte each
KEPT_LETTERS = 250

# punctuation which a font doesn't have comes from these
COMPANIONS = {True: "montecarlo", False: "venezia"}
PUNCTUATION = "&.,-'!?()/@+#:;\"*%="
# Letters with thick lines would run into these signs, because the font only has room for thin ones
SEPARATE_SIGNS = ".,!?:;'\"…’‘´`“”„"
SIGN_GAP_MM = 0.5

REPLACEMENTS = {"ß": "ss", "ẞ": "SS", "ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D",
                "ð": "d", "Ð": "D", "þ": "th", "Þ": "Th", "ı": "i", "’": "'", "‘": "'", "´": "'", "`": "'", "“": '"', "”": '"', "„": '"',
                "–": "-", "—": "-", "…": "...", "·": ".", "•": "."}

# Letters whose dots are drawn in one go with the letter.  Only thin lines look right like this, for thick ones the dots of another letter are used.
JOINED_DOTS = {"sacramarif": "ëö"}

MONOGRAMS: List[Dict[str, Any]] = [
    {"id": "none", "name": "Name or text", "letters": 0, "help": ""},
    {"id": "classic", "name": "Classic, big last name", "letters": 3, "example": "ESM",
     "help": "The traditional order is first name, LAST name, middle name. The big letter in the middle is the last name: "
             "Emma Marie Smith becomes E S M. For a couple: her first name, the last name, his first name."},
    {"id": "same", "name": "Three letters, same size", "letters": 3, "example": "EMS",
     "help": "All letters have the same size, so they stay in the order of the name: Emma Marie Smith becomes E M S."},
    {"id": "single", "name": "One letter", "letters": 1, "example": "S",
     "help": "One big letter, usually of the last name on things for the home and of the first name for a child."},
    {"id": "pair", "name": "Two letters with &", "letters": 2, "example": "EL",
     "help": "For couples, with both first names: Emma and Liam become E & L."},
    {"id": "circle", "name": "Three letters in a circle", "letters": 3, "example": "ESM", "own_letters": True,
     "help": "The letters are shaped like a circle. The last name is in the middle: Emma Marie Smith becomes E S M. "
             "It has its own letters, so the font is not used."},
]
FRAMES: List[Dict[str, str]] = [
    {"id": "none", "name": "No frame"},
    {"id": "circle", "name": "Circle"},
    {"id": "double", "name": "Double circle"},
    {"id": "diamond", "name": "Diamond"},
    {"id": "laurel", "name": "Laurel wreath"},
    {"id": "scallop", "name": "Scalloped circle"},
]
# The letters next to the big one in the middle, compared to it
SIDE_LETTERS = 0.66
AMPERSAND = 0.6

Matrix = np.ndarray
Position = Tuple[float, float]
IDENTITY = np.eye(3)[:2]


@dataclass
class Letter:
    """A letter at its place.  The shape of the glyph is scaled first and then moved by the matrix."""
    glyph: Glyph
    info: FontInfo
    # where the glyph is from, together with its name it is unique
    source: str
    scale: float
    matrix: Matrix = field(default_factory=lambda: IDENTITY)
    frame: bool = False

    @property
    def shape(self) -> BaseGeometry:
        return _transformed(_letter_shape(self), self.full_matrix)

    def bold_width_mm(self) -> float:
        """Width of a hand-stitched line in mm.  It grows with the letter and never gets thinner than at the size of the font."""
        height = self.scale * self.info.capital
        return max(WIDTH_MM, WIDTH_MM * height / max(self.info.size, 1e-6))

    @property
    def line_width(self) -> float:
        """The width of single lines at the size of the font (mm)."""
        if self.info.bold:
            # rounded, so the shapes can be used for letters of nearly the same size
            return round(self.bold_width_mm() / self.scale, 2)
        # the letters of a small font are always made larger
        return min(LINE_WIDTH_MM, self.info.capital / 30) if self.info.bold_sizes else LINE_WIDTH_MM

    @property
    def width(self) -> float:
        return self.glyph.width * self.scale

    @property
    def full_matrix(self) -> Matrix:
        return np.hstack([self.matrix[:, :2] * self.scale, self.matrix[:, 2:]])

    def color(self, stroke: Stroke) -> str:
        if self.frame:
            return FRAME_COLOR
        if stroke.color == self.info.main_color or not self.info.main_color:
            return TEXT_COLOR
        # the black of a font is the color of the text too
        return dict(self.info.threads).get(stroke.color, stroke.color)


@dataclass
class Layer:
    """Everything which is stitched with one thread."""
    # the color of the layer in the item and the thread which is used for it, if the user doesn't choose one
    color: str
    thread: str
    shape: BaseGeometry
    groups: List[StitchGroup]


@dataclass
class StitchedText:
    layers: List[Layer] = field(default_factory=list)
    # mm
    width: float = 0.0
    height: float = 0.0
    notes: List[str] = field(default_factory=list)


# ------------------------------------------------------------------------------------------------------- the catalogue

def catalogue() -> List[Dict[str, Any]]:
    """The fonts for GET /api/fonts, the best ones first."""
    return [{"id": info.id, "name": info.name, "size": info.size, "min": info.min, "max": info.max, "styles": info.styles.split(),
             "monogram": info.monogram, "script": info.script, "capitals_only": info.capitals_only, "colors": info.colors,
             "note": info.note, "bold": _bold(info)} for info in FONTS]


def _bold(info: FontInfo) -> Optional[Dict[str, Any]]:
    """What is different with thick lines, None if the font can't have them."""
    bold = info.with_bold_lines()
    return {"size": bold.size, "min": bold.min, "max": bold.max, "note": bold.note} if bold.bold else None


def monogram_options() -> Dict[str, List[Dict[str, Any]]]:
    return {"monograms": MONOGRAMS, "frames": FRAMES}


def get_font(font_id: str) -> FontInfo:
    return next((info for info in FONTS if info.id == font_id), FONTS[0])


def _font_of(settings: TextSettings) -> FontInfo:
    """The font with the line which was chosen."""
    info = get_font(settings.font)
    return info.with_bold_lines() if settings.line == "bold" else info


def smallest_height(settings: TextSettings, fabric: Fabric) -> float:
    """The smallest height setting in mm with which this text is easy to read on the fabric."""
    info = CIRCLE_FONT if settings.monogram == "circle" else _font_of(settings)
    # the smaller letters of a classic monogram have to be readable too
    smaller = SIDE_LETTERS if settings.monogram == "classic" and len(initials(settings.text, "classic")) == 3 else 1.0
    on_cotton = info.min / smaller
    # fonts for big letters don't need more height on thick fabric, their smallest size comes from their decoration
    return round(max(on_cotton, min(on_cotton * fabric.min_letter_height / get_fabric("cotton").min_letter_height, BIG_LETTERS_MM)))


# -------------------------------------------------------------------------------------------------------------- layout

class Remarks:
    """Collects what the user should know about the letters."""

    def __init__(self) -> None:
        self.missing: List[str] = []
        self.replaced: Dict[str, str] = {}

    def texts(self) -> List[str]:
        result = []
        if self.replaced:
            letters = " and ".join(f"{character} is stitched as {replacement}" for character, replacement in self.replaced.items())
            result.append(f"This font doesn't have every accent: {letters}.")
        nowhere = [character for character in self.missing if not any(_has(info, character) for info in FONTS)]
        elsewhere = [character for character in self.missing if character not in nowhere]
        if elsewhere:
            them = "them" if len(elsewhere) > 1 else "it"
            other = next((info.name for info in FONTS if all(_has(info, character) for character in elsewhere)), "")
            advice = f"The font “{other}” has {them}." if other else f"Please choose another font if you need {them}."
            result.append(f"This font has no {listed(elsewhere)}. {advice}")
        if nowhere:
            other_script = any(character.isalpha() for character in nowhere)
            result.append(f"None of the fonts has {listed(nowhere)}, so {'they are' if len(nowhere) > 1 else 'it is'} left out."
                          + (" Please write it with the letters A to Z." if other_script else ""))
        return result


def _has(info: FontInfo, character: str) -> bool:
    return (character.upper() if info.capitals_only else character) in font_file(info.id).names


def layout(settings: TextSettings, fabric: Optional[Fabric] = None) -> Tuple[List[Letter], List[str]]:
    """The letters at their places around the origin, in stitching order, and remarks for the user."""
    remarks = Remarks()
    info = _font_of(settings)
    if settings.monogram not in ("none", ""):
        letters = _monogram(settings, info, remarks)
    else:
        letters = _text(settings, info, remarks)
    if not letters:
        return [], remarks.texts()
    if fabric and fabric.id == "cap" and not info.script and settings.monogram in ("none", ""):
        letters = _from_the_center(letters)
    if settings.frame not in ("none", ""):
        frame = _frame(settings.frame, letters, fabric or get_fabric("cotton"))
        letters = letters + ([frame] if frame else [])
    bounds = _union([letter.shape for letter in letters]).bounds
    return [_moved(letter, -(bounds[0] + bounds[2]) / 2, -(bounds[1] + bounds[3]) / 2) for letter in letters], remarks.texts()


def _text(settings: TextSettings, info: FontInfo, remarks: Remarks) -> List[Letter]:
    file = font_file(info.id)
    spacing = settings.letter_spacing * PIXELS_PER_MM
    lines = [_line(info, line.strip(), settings.height, spacing, remarks) for line in settings.text.splitlines() if line.strip()]
    lines = [line for line in lines if line]
    if not lines:
        return []

    # the horizontal extent of each line, and where it starts so that the lines are aligned
    extents = [(line[0].matrix[0, 2], max(letter.matrix[0, 2] + letter.width for letter in line)) for line in lines]
    widest = max(right - left for left, right in extents)
    starts = []
    for left, right in extents:
        free = widest - (right - left)
        starts.append(-widest / 2 - left + {"left": 0.0, "right": free}.get(settings.align, free / 2))

    leading = file.leading * settings.height / info.capital * settings.line_spacing
    if settings.curve in ("arch", "valley") and settings.curve_amount > 0.01:
        return _bent(lines, starts, widest, leading, settings)
    return [_moved(letter, start, index * leading) for index, (line, start) in enumerate(zip(lines, starts)) for letter in line]


def _line(info: FontInfo, text: str, height: float, spacing: float, remarks: Remarks) -> List[Letter]:
    """Letters next to each other with the spacing of the font."""
    letters: List[Letter] = []
    position = 0.0
    last: Optional[Letter] = None
    is_after_sign = False
    word_spacing = font_file(info.id).word_spacing * height / info.capital
    for character in normalize('NFC', text):
        if character.isspace():
            position += word_spacing + spacing
            last = None
            continue
        for letter in _letters(info, character, height, remarks):
            file = font_file(letter.source)
            if last is not None:
                kerning = file.kerning(last.glyph.spacing_name, letter.glyph.spacing_name) if last.source == letter.source else 0.0
                position += (letter.glyph.min_x - kerning) * letter.scale + spacing
            is_sign = character in SEPARATE_SIGNS
            if info.bold and last is not None and (is_sign or is_after_sign):
                position = _clear_of(last, letter, position)
            is_after_sign = is_sign
            last = _moved(letter, position, 0)
            letters.append(last)
            position += file.advance(letter.glyph) * letter.scale
    return letters


def _clear_of(last: Letter, letter: Letter, position: float) -> float:
    """The position of the letter, further to the right if it would touch the one before it."""
    for _repeat in range(12):
        missing = SIGN_GAP_MM * PIXELS_PER_MM - last.shape.distance(_moved(letter, position, 0).shape)
        if missing <= 0:
            break
        position += missing
    return position


def _letters(info: FontInfo, character: str, height: float, remarks: Remarks) -> List[Letter]:
    """The letter at the origin, or something similar if the font doesn't have it."""
    file = font_file(info.id)
    scale = height / info.capital

    def find(text: str) -> List[Letter]:
        glyphs = [file.glyph(part) for part in text]
        return [Letter(glyph, info, file.folder, scale) for glyph in glyphs if glyph] if all(glyphs) else []

    if info.capitals_only and len(character.upper()) == 1:
        character = character.upper()
    letters = [] if info.bold and character in JOINED_DOTS.get(info.id, "") else find(character)
    companion = info.companion or COMPANIONS[info.script]
    if not letters:
        glyph = file.accented(character, font_file(companion))
        letters = [Letter(glyph, info, file.folder, scale)] if glyph else []
    plain = normalize('NFD', character)[0]
    for replacement in (REPLACEMENTS.get(character, ""), plain, REPLACEMENTS.get(plain, ""), character.upper(), plain.upper()):
        if not letters and replacement:
            letters = find(replacement)
            # typographic quotes and dashes are not worth a remark
            if letters and character.isalpha() and replacement != character.upper():
                remarks.replaced[character] = replacement
    # Fonts with a companion of their own get “ and – from it too.  Other ones still leave them out, so that no old project changes.
    is_sign = plain in PUNCTUATION or bool(info.companion) and plain in REPLACEMENTS and not plain.isalpha()
    if not letters and is_sign and info.id != companion:
        other = get_font(companion)
        return _letters(other.with_bold_lines() if info.bold else other, plain, height, remarks)
    if not letters and character not in remarks.missing:
        remarks.missing.append(character)
    return letters


def _bent(lines: List[List[Letter]], starts: List[float], widest: float, leading: float, settings: TextSettings) -> List[Letter]:
    """Put the lines on circles with the same center.  Letters are turned, but they are never distorted."""
    upwards = settings.curve == "arch"
    height = settings.height * PIXELS_PER_MM
    radius = widest / (math.pi * min(settings.curve_amount, 1.0))
    # there has to be room for the lines which are closer to the center
    if upwards:
        radius = max(radius, (len(lines) - 1) * leading + 0.6 * height)
    else:
        radius = max(radius, 1.7 * height)
    result = []
    for index, (line, start) in enumerate(zip(lines, starts)):
        own_radius = radius - index * leading if upwards else radius + index * leading
        result += _bent_line(line, start, own_radius, upwards)
    return result


def _bent_line(line: List[Letter], start: float, radius: float, upwards: bool) -> List[Letter]:
    sign = 1 if upwards else -1

    def bend(letter: Letter, angle: float) -> Letter:
        middle = letter.width / 2
        place = _move(radius * math.sin(angle), -sign * radius * math.cos(angle)) if radius else IDENTITY
        return Letter(letter.glyph, letter.info, letter.source, letter.scale, _multiply(_multiply(place, _turn(sign * angle)), _move(-middle, 0)))

    middles = [letter.matrix[0, 2] + letter.width / 2 for letter in line]
    angles = [0.0]
    result = [bend(line[0], 0.0)]
    for index in range(1, len(line)):
        step = middles[index] - middles[index - 1]
        left, right = line[index - 1].shape, line[index].shape
        distance = left.distance(right)
        # joined letters have to meet at the same place as before
        touching = left.intersection(right) if distance == 0 else None
        level = -touching.centroid.y if touching is not None and not touching.is_empty else 0.0
        angle = angles[-1] + step / max(radius + sign * level, radius * 0.3)
        letter = bend(line[index], angle)
        if distance > 0 and step < 4 * distance + 2 * line[index].width:
            # letters lean towards each other or away from each other: keep the gap as it was
            for _repeat in range(12):
                missing = distance - result[-1].shape.distance(letter.shape)
                if abs(missing) < 0.05 * PIXELS_PER_MM:
                    break
                angle += missing / radius
                letter = bend(line[index], angle)
        angles.append(angle)
        result.append(letter)

    # the middle of the line has to stay where it was
    straight = start + (line[0].matrix[0, 2] + line[-1].matrix[0, 2] + line[-1].width) / 2
    first = angles[0] - line[0].width / 2 / radius
    last = angles[-1] + line[-1].width / 2 / radius
    shift = straight / radius - (first + last) / 2
    return [bend(letter, angle + shift) for letter, angle in zip(line, angles)]


def _from_the_center(letters: List[Letter]) -> List[Letter]:
    """Caps wrinkle if they are stitched from one side to the other."""
    middle = len(letters) // 2
    return letters[middle:] + letters[:middle][::-1]


# ----------------------------------------------------------------------------------------------------------- monograms

def initials(text: str, monogram: str = "same") -> List[str]:
    """The letters in the order in which they are shown.  text: "ESM", "E S M" or a whole name."""
    count = next((option["letters"] for option in MONOGRAMS if option["id"] == monogram), 3)
    words = [word for word in re.split(r"[\s&+.,/-]+", text) if any(character.isalnum() for character in word)]
    words = [re.sub(r"[^\w]|_", "", word) for word in words if word.lower() not in ("and", "und", "et")] or words
    if not words:
        return []
    if len(words) == 1 and len(words[0]) <= 3:
        letters = list(words[0])
    else:
        letters = [word[0] for word in words]
        is_name = any(len(word) > 1 for word in words)
        if is_name and count == 1:
            letters = letters[:1]
        elif is_name and len(letters) > 1:
            # the last name goes to the middle
            last_name_in_the_middle = monogram in ("classic", "circle") and len(letters) > 2
            if last_name_in_the_middle:
                letters = [letters[0], letters[-1], letters[1]]
            elif len(letters) > count:
                letters = letters[:count - 1] + letters[-1:]
    return [letter.upper()[0] for letter in letters[:count]]


def _monogram(settings: TextSettings, info: FontInfo, remarks: Remarks) -> List[Letter]:
    height = settings.height
    names = initials(settings.text, settings.monogram)
    if settings.monogram == "circle" and len(names) == 3:
        return _circle_letters(names, height)
    small = settings.small_letters and not info.capitals_only
    if small:
        names = [name.lower()[0] for name in names]
        if settings.monogram == "same":
            # joined like a word in the same handwriting
            return _line(info, "".join(names), height, settings.letter_spacing * PIXELS_PER_MM, remarks)
    sizes = [1.0] * len(names)
    if settings.monogram == "classic" and len(names) == 3:
        sizes = [SIDE_LETTERS, 1.0, SIDE_LETTERS]
    if settings.monogram == "pair" and len(names) == 2:
        names, sizes = [names[0], "&", names[1]], [1.0, AMPERSAND, 1.0]

    letters: List[Letter] = []
    for name, size in zip(names, sizes):
        # capital letters of different size share their middle, small ones stand on a line like in a word
        up = 0.0 if small else (1 - size) / 2 * height * PIXELS_PER_MM
        letters += [_moved(letter, 0, -up) for letter in _letters(info, name, height * size, remarks)[:1]]
    return _side_by_side(letters, (0.07 * height + settings.letter_spacing) * PIXELS_PER_MM)


def _side_by_side(letters: List[Letter], gap: float) -> List[Letter]:
    """Place letters so that the gaps between them look the same, which depends on their shapes."""
    result: List[Letter] = []
    for letter in letters:
        if result:
            last = result[-1].shape
            shape = letter.shape
            position = last.bounds[2] - shape.bounds[0] + gap
            # Letters like L and T may move closer together, but not into each other
            closest = position - 0.3 * min(last.bounds[2] - last.bounds[0], shape.bounds[2] - shape.bounds[0])
            for _repeat in range(12):
                missing = gap - last.distance(affine_transform(shape, [1, 0, 0, 1, position, 0]))
                position = max(position + missing, closest)
            letter = _moved(letter, position, 0)
        result.append(letter)
    return result


def _circle_letters(names: List[str], height: float) -> List[Letter]:
    """Letters which fill a circle: there are three versions of each letter in this font."""
    file = font_file(CIRCLE_FONT.id)
    scale = height / CIRCLE_FONT.capital
    letters: List[Letter] = []
    position = 0.0
    for name, place in zip(names, ("init", "medi", "fina")):
        glyph = file.glyph(f"{name}.{place}")
        if glyph is None:
            continue
        if letters:
            position += (glyph.min_x - file.kerning(letters[-1].glyph.name, glyph.name)) * scale
        letters.append(Letter(glyph, CIRCLE_FONT, file.folder, scale, _move(position, 0)))
        position += file.advance(glyph) * scale
    return letters


# -------------------------------------------------------------------------------------------------------------- frames

def _frame(kind: str, letters: List[Letter], fabric: Fabric) -> Optional[Letter]:
    """A line around the letters.  It is built like a letter of a font, so it is stitched in the same way."""
    shape = _union([letter.shape for letter in letters])
    left, top, right, bottom = shape.bounds
    # The smallest circle around the letters would have another middle: one swash which reaches out pushes them up or down
    center = np.array([(left + right) / 2, (top + bottom) / 2])
    corners = np.concatenate([np.array(polygon.exterior.coords) for polygon in _polygons(shape)])
    radius = float(np.hypot(*(corners - center).T).max())
    mm = PIXELS_PER_MM
    gap = max(2.5 * mm, 0.14 * radius)
    width = min(max(0.055 * radius, 1.2 * fabric.min_satin_width * mm, 1.5 * mm), 3.0 * mm)

    # a thin line disappears in a towel
    repeats = 1 if fabric.min_satin_width < 1.5 else 2
    if kind == "circle":
        strokes = [_ring(center, radius + gap, radius + gap + width)]
    elif kind == "double":
        line, ring = radius + gap, radius + gap + max(1.6 * mm, width * 0.7)
        strokes = [_run(_circle_points(center, line), repeats), _ring(center, ring, ring + width)]
    elif kind == "scallop":
        strokes = _scallops(center, radius + gap, width, repeats)
    elif kind == "laurel":
        strokes = _laurel(center, radius + gap, fabric)
    elif kind == "diamond":
        strokes = _diamond(shape, center, gap, width)
    else:
        return None
    outline = [round(float(value), 2) for value in (*center, radius, width)]
    glyph = Glyph(f"{kind} {outline} {[round(value, 2) for value in shape.bounds]}", strokes, 0.0, 2 * radius)
    return Letter(glyph, CIRCLE_FONT, "frame", 1.0, IDENTITY, frame=True)


def _curves(points: np.ndarray) -> Curves:
    start, end = points[:-1], points[1:]
    return np.stack([start, start + (end - start) / 3, start + (end - start) * 2 / 3, end], axis=1)


def _satin(first: np.ndarray, second: np.ndarray, **params: str) -> Stroke:
    """A satin column between two lines with the same number of points."""
    rungs = []
    for index in np.unique(np.linspace(1, len(first) - 2, min(max(len(first) // 4, 3), 40)).round().astype(int)):
        across = (second[index] - first[index]) * 0.1
        rungs.append(_curves(np.array([first[index] - across, second[index] + across])))
    return Stroke([_curves(first), _curves(second), *rungs], FRAME_COLOR, False, 1.0,
                  {'satin_column': "True", 'zigzag_spacing_mm': "0.4", 'reverse_rails': "none", 'start_at_nearest_point': "False",
                   'end_at_nearest_point': "False", **params})


def _run(points: np.ndarray, repeats: int = 1) -> Stroke:
    return Stroke([_curves(points)], FRAME_COLOR, False, 1.0, {
        'running_stitch_length_mm': "2", 'bean_stitch_repeats': str(repeats), 'running_stitch_tolerance_mm': "0.1"})


def _circle_points(center: np.ndarray, radius: float, start: float = 180.0, turn: float = 360.0) -> np.ndarray:
    """Angles are degrees, 0 is at the top and they grow clockwise.  A circle starts at the bottom, where nobody looks at the start."""
    angles = np.radians(np.linspace(start, start + turn, max(12, math.ceil(abs(turn) / 4)) + 1))
    return center + radius * np.stack([np.sin(angles), -np.cos(angles)], axis=1)


def _ring(center: np.ndarray, inner: float, outer: float) -> Stroke:
    # goes on for a moment after a full turn, so there is no gap where it closes
    turn = 360 + math.degrees(1.2 * PIXELS_PER_MM / outer)
    return _satin(_circle_points(center, inner, turn=turn), _circle_points(center, outer, turn=turn))


def _scallops(center: np.ndarray, inner: float, width: float, repeats: int) -> List[Stroke]:
    """Half round arcs around a circle, with a thin line inside."""
    mm = PIXELS_PER_MM
    base = inner + 2.2 * mm
    count = max(10, 2 * round(math.pi * base / (max(8.5 * mm, 0.42 * base))))
    half = math.pi / count
    strokes = [_run(_circle_points(center, inner), repeats)]
    # radius and center of an arc whose ends are on the base circle
    chord = base * math.sin(half)
    arc_center, arc_radius = base * math.cos(half), chord * 1.04
    lift = math.sqrt(arc_radius ** 2 - chord ** 2)
    for index in range(count):
        direction = math.pi + 2 * half * (index + 0.5)
        rails = []
        for radius in (arc_radius, arc_radius + width):
            # the ends lie on the line between two arcs, so the arcs meet without a gap or an overlap
            angles = np.linspace(-0.5, 0.5, 17) * 2 * _scallop_reach(arc_center + lift, radius, half)
            x, y = radius * np.sin(angles), arc_center + lift + radius * np.cos(angles)
            rails.append(center + np.stack([x * math.cos(direction) + y * math.sin(direction),
                                            x * math.sin(direction) - y * math.cos(direction)], axis=1))
        strokes.append(_satin(rails[0], rails[1]))
    return strokes


def _scallop_reach(distance: float, radius: float, half: float) -> float:
    """The angle at which a circle with this distance from the origin crosses the line with the angle half."""
    # x = r sin a, y = d + r cos a and x / y = tan(half)
    return half + math.asin(min(1.0, distance * math.sin(half) / radius))


def _diamond(shape: BaseGeometry, center: np.ndarray, gap: float, width: float) -> List[Stroke]:
    points = np.concatenate([np.array(polygon.exterior.coords) for polygon in _polygons(shape.convex_hull)]) - center
    extent = np.abs(points).max(axis=0)
    # wide text gets a wide diamond, but not a flat one
    stretch = min(max(extent[0] / extent[1], 1.0), 1.7) ** 0.7
    reach = (np.abs(points[:, 0]) / stretch + np.abs(points[:, 1])).max()
    slope = math.hypot(1, 1 / stretch)
    inner, outer = reach + gap * 0.7 * slope, reach + (gap * 0.7 + width) * slope
    corners = [np.array([[0, size], [-size * stretch, 0], [0, -size], [size * stretch, 0], [0, size]]) + center for size in (inner, outer)]
    return [_satin(np.linspace(corners[0][side], corners[0][side + 1], 12), np.linspace(corners[1][side], corners[1][side + 1], 12))
            for side in range(4)]


def _laurel(center: np.ndarray, inner: float, fabric: Fabric) -> List[Stroke]:
    """Two branches which start at the bottom and leave the top open."""
    mm = PIXELS_PER_MM
    leaf = min(max(0.24 * inner, 6.0 * mm), 14 * mm)
    leaf_width = max(leaf * 0.36, 1.5 * fabric.min_satin_width * mm)
    radius = inner + leaf * 0.52
    step = math.degrees(leaf * 0.66 / radius)
    reach = 146.0
    count = max(4, int(reach / step))
    step = reach / count
    strokes: List[Stroke] = []
    for side in (-1, 1):
        # from the bottom to the tip and with single stitches back, so the branch ends where it started
        def stem(first: float, last: float) -> np.ndarray:
            return _circle_points(center, radius, 180 + side * first, side * (last - first))
        position = -5.0
        for index in range(count):
            angle = index * step + 7.0
            strokes.append(_run(stem(position, angle)))
            position = angle
            size = leaf * (1 - 0.25 * index / count)
            root = stem(angle, angle + 0.1)[0]
            forward = math.radians(180 + side * (angle + 90 * 1))
            for lean in ((-1, 1) if index < count - 1 else (0,)):
                direction = forward - side * lean * math.radians(36)
                strokes += _leaf(root, direction, size, leaf_width * size / leaf)
    return strokes


def _leaf(root: np.ndarray, direction: float, length: float, width: float) -> List[Stroke]:
    """The line to the tip is also what lies below the satin, which is stitched back to the branch."""
    along, across = np.array([math.sin(direction), -math.cos(direction)]), np.array([math.cos(direction), math.sin(direction)])
    t = np.linspace(1, 0, 15)[:, None]
    profile = width / 2 * np.sin(np.pi * t ** 0.85) ** 0.8 + 0.12 * PIXELS_PER_MM
    spine = root + along * length * (0.08 + 0.92 * t)
    return [_run(np.array([root, root + along * length * 0.93]), 0),
            _satin(spine - across * profile, spine + across * profile, center_walk_underlay="False", contour_underlay="False",
                   zigzag_underlay="False", keep_underlay="True")]


# ---------------------------------------------------------------------------------------------------- shapes of letters

# the font, the letter, whether its lines are thick and how wide they are
ShapeKey = Tuple[str, str, bool, float]
_shapes: Dict[ShapeKey, List[Tuple[Stroke, BaseGeometry]]] = {}
_unions: Dict[ShapeKey, BaseGeometry] = {}


def _shape_key(letter: Letter) -> ShapeKey:
    return letter.source, letter.glyph.name, letter.info.bold, letter.line_width


def _keep(cache: Dict[ShapeKey, Any], key: ShapeKey, value: Any) -> Any:
    """Letters are kept, but there is a different frame for each size: only the last ones."""
    if key[0] == "frame":
        for old in [other for other in list(cache) if other[0] == "frame"][:-1]:
            cache.pop(old, None)
    cache[key] = value
    return value


def _stroke_shapes(letter: Letter) -> List[Tuple[Stroke, BaseGeometry]]:
    """The area of each stroke of a letter at the size of the font."""
    key = _shape_key(letter)
    known = _shapes.get(key)
    if known is not None:
        return known
    shapes: List[Tuple[Stroke, BaseGeometry]] = []
    for stroke in letter.glyph.strokes:
        try:
            shapes.append((stroke, _stroke_shape(stroke, letter.line_width)))
        except (GEOSException, ValueError, IndexError):
            logger.warning("no shape for %s %s", *key[:2])
    return _keep(_shapes, key, shapes)


def _stroke_shape(stroke: Stroke, line_width: float = LINE_WIDTH_MM) -> BaseGeometry:
    if stroke.is_satin:
        rails = _GlyphSatin(stroke, 1.0).line_string_rails
        return make_valid(Polygon([*rails[0].coords, *reversed(rails[1].coords)]))
    lines = [_flatten(curves) for curves in stroke.curves]
    if stroke.filled:
        shape: BaseGeometry = Polygon()
        for line in lines:
            if len(line) > 2:
                shape = shape.symmetric_difference(make_valid(Polygon(line)))
        return shape
    if stroke.params.get('stroke_method') == 'zigzag_stitch':
        line_width = max(stroke.width / PIXELS_PER_MM, line_width)
    return _union([LineString(line).buffer(line_width * PIXELS_PER_MM / 2, quad_segs=3) for line in lines])


def _letter_shape(letter: Letter) -> BaseGeometry:
    key = _shape_key(letter)
    known = _unions.get(key)
    if known is not None:
        return known
    return _keep(_unions, key, _union([make_valid(shape) for _stroke, shape in _stroke_shapes(letter)]).simplify(0.4))


def _longer(path: List[List[float]], length: float) -> List[List[float]]:
    """The path with a bit more at both ends."""
    points = np.array(path)
    ends = []
    for end, neighbour in ((points[0], points[1]), (points[-1], points[-2])):
        direction = end - neighbour
        ends.append((end + direction * length / max(float(np.hypot(*direction)), 1e-6)).tolist())
    return [ends[0], *path[1:-1], ends[1]]


def _flatten(curves: Curves, scale: float = 1.0, tolerance: float = 0.12) -> List[List[float]]:
    """Straight lines which are close enough to the curves."""
    curves = curves * scale
    bend = np.abs(np.diff(curves, 2, axis=1)).sum(axis=2).max(axis=1)
    counts = np.ceil(np.sqrt(0.75 * bend / tolerance)).clip(1, 64).astype(int)
    parts: List[np.ndarray] = [np.empty((0, 2))] * len(curves)
    for count in np.unique(counts):
        # curves with the same number of steps are calculated together
        chosen = np.flatnonzero(counts == count)
        for index, sampled in zip(chosen, sample_curves(curves[chosen], int(count))):
            parts[index] = sampled[1:]
    return np.concatenate([curves[0, :1], *parts]).tolist()


# ------------------------------------------------------------------------------------------------------------ stitching

def stitch(settings: TextSettings, fabric: Fabric, placement: Optional[inkex.Transform] = None) -> StitchedText:
    """The stitches of the text around the origin.  placement: how it is turned or mirrored, the size is measured before."""
    letters, notes = layout(settings, fabric)
    result = StitchedText(notes=notes)
    if not letters:
        return result
    if is_rough(fabric):
        notes += _notes_about_lines(letters, fabric)
    shapes = [letter.shape for letter in letters]
    left, top, right, bottom = _union([shape.envelope for shape in shapes]).bounds
    result.width, result.height = (right - left) / PIXELS_PER_MM, (bottom - top) / PIXELS_PER_MM
    if placement:
        letters = [replace(letter, matrix=_multiply(np.array(placement.matrix), letter.matrix)) for letter in letters]

    # one thread after the other through the whole text: {(order, color): [(letter, part)]}
    threads: Dict[Tuple[int, str], List[Tuple[Letter, Part]]] = {}
    joints = [None, *(_joint(letter, following) for letter, following in zip(letters, letters[1:])), None]
    for letter, start, end in zip(letters, joints, joints[1:]):
        for part in _stitched_letter(letter, fabric, _seen_from(letter, start), _seen_from(letter, end)):
            threads.setdefault((part.order, part.color), []).append((letter, part))
    layers: List[Tuple[str, List[Tuple[Letter, Part]]]] = []
    for (_order, color), parts in sorted(threads.items(), key=lambda thread: thread[0][0]):
        if layers and layers[-1][0] == color:
            layers[-1][1].extend(parts)
        else:
            layers.append((color, parts))
    stitched = [_stitched_layer(color, parts) for color, parts in layers]
    result.layers += [layer for layer in stitched if layer.groups]
    return result


def _notes_about_lines(letters: Sequence[Letter], fabric: Fabric) -> List[str]:
    """For fonts which are made of single lines"""
    if any(letter.info.bold for letter in letters):
        return [f"The loops or the pile of this fabric ({fabric.name}) hide a part of the line. Fonts with thick letters are easier to see."]
    if any(letter.info.bold_sizes for letter in letters):
        return [f"This thin line sinks into the loops or the pile of this fabric ({fabric.name}). "
                "The line “Hand-stitched” is easier to see, and fonts with thick letters even more."]
    return []


def _stitched_layer(color: str, parts: "List[Tuple[Letter, Part]]") -> Layer:
    """Everything which is stitched with this thread, one letter after the other."""
    groups: List[StitchGroup] = []
    shapes = []
    for letter, part in parts:
        shape = _transformed(part.shape, letter.matrix)
        moved = [_moved_group(group, letter.matrix) for group in part.groups]
        if groups and moved:
            _connect(groups[-1], moved[0], [shape])
        groups += moved
        shapes.append(shape)
    thread = parts[0][0].info.thread if color in (TEXT_COLOR, FRAME_COLOR) else color
    return Layer(color, thread, _union(shapes), groups)


@dataclass
class Part:
    """The stitches of one letter in one color at the origin."""
    order: int
    color: str
    shape: BaseGeometry
    groups: List[StitchGroup]


_stitched: "OrderedDict[Tuple[str, str, bool, float, str, Optional[Position], Optional[Position]], List[Part]]" = OrderedDict()
_lock = RLock()


def _joint(letter: Letter, following: Letter) -> Optional[Position]:
    """Where the thread goes from one letter to the next one."""
    strokes, next_strokes = _stroke_shapes(letter), _stroke_shapes(following)
    if not strokes or not next_strokes or letter.frame or following.frame:
        return None
    stroke, shape = next_strokes[0]
    if stroke.starts_anywhere:
        point = nearest_points(_transformed(shape, following.full_matrix), _transformed(strokes[-1][1], letter.full_matrix))[0]
        return point.x, point.y
    x, y = following.full_matrix[:, :2] @ stroke.start + following.full_matrix[:, 2]
    return float(x), float(y)


def _seen_from(letter: Letter, position: Optional[Position]) -> Optional[Position]:
    """The position before the letter was moved to its place.  It is rounded, so letters can be used again."""
    if position is None:
        return None
    x, y = np.linalg.solve(letter.matrix[:, :2], np.array(position) - letter.matrix[:, 2])
    return round(x / PIXELS_PER_MM) * PIXELS_PER_MM, round(y / PIXELS_PER_MM) * PIXELS_PER_MM


def _stitched_letter(letter: Letter, fabric: Fabric, start: Optional[Position], end: Optional[Position]) -> List[Part]:
    key = (letter.source, letter.glyph.name, letter.info.bold, round(letter.scale, 4), fabric.id, start, end)
    with _lock:
        parts = _stitched.pop(key, None)
    if parts is None:
        parts = _stitch_letter(letter, fabric, start, end)
    with _lock:
        _stitched[key] = parts
        while len(_stitched) > KEPT_LETTERS:
            _stitched.popitem(last=False)
    return parts


def _stitch_letter(letter: Letter, fabric: Fabric, start: Optional[Position], end: Optional[Position]) -> List[Part]:
    by_thread: Dict[Tuple[int, str], List[Tuple[Stroke, BaseGeometry]]] = {}
    for stroke, shape in _stroke_shapes(letter):
        order = 10 ** 6 if letter.frame else stroke.order if letter.info.main_color else 0
        shape = affine_transform(shape, [letter.scale, 0, 0, letter.scale, 0, 0])
        by_thread.setdefault((order, letter.color(stroke)), []).append((stroke, shape))

    parts = []
    for (order, color), strokes in by_thread.items():
        groups: List[StitchGroup] = []
        last_group = StitchGroup(stitches=[Stitch(*start)]) if start else None
        # what follows after each stroke
        targets: List[Optional[BaseGeometry]] = [shape if stroke.starts_anywhere else Point(stroke.start * letter.scale)
                                                 for stroke, shape in strokes[1:]]
        targets.append(Point(end) if end else None)
        thick_lines = _thick_lines([stroke for stroke, _shape in strokes], letter) if letter.info.bold else {}
        # The shape of a thick line is longer than its stitches, and it can have a bar where only two dots are stitched
        covered = [_threads(thick_lines[index]) if index in thick_lines else shape for index, (_stroke, shape) in enumerate(strokes)]
        for index, ((stroke, shape), target) in enumerate(zip(strokes, targets)):
            new_groups = thick_lines.get(index) or _stitch_stroke(stroke, shape, letter.scale, fabric, last_group, target)
            # also inside of a stroke: the line below an i and its dot can be one
            for group, next_group in zip([*groups[-1:], *new_groups], new_groups if groups else new_groups[1:]):
                _connect(group, next_group, covered[index:], 0.0 if letter.info.bold else 0.2)
            groups += new_groups
            last_group = groups[-1] if groups else last_group
        parts.append(Part(order, color, _union([shape for _stroke, shape in strokes]), groups))
    return parts


def _union(shapes: Sequence[BaseGeometry]) -> BaseGeometry:
    try:
        return union_all(shapes)
    except GEOSException:
        # lines which nearly touch
        return union_all([make_valid(shape).buffer(0.05, quad_segs=1) for shape in shapes])


def _stitch_stroke(stroke: Stroke, shape: BaseGeometry, scale: float, fabric: Fabric, last_group: Optional[StitchGroup],
                   target: Optional[BaseGeometry]) -> List[StitchGroup]:
    element: EmbroideryElement
    params = _params(stroke, shape, scale, fabric)
    if stroke.is_satin:
        end = nearest_points(target, shape)[1] if target else None
        element = _GlyphSatin(stroke, scale, params, end)
        if not element.flattened_sections:
            # a rung lies exactly at the end of the column: it works without rungs
            element = _GlyphSatin(replace(stroke, curves=[stroke.curves[index] for index in element.rail_indices]), scale, params, end)
    elif stroke.filled:
        element = FillStitch(_node(stroke, scale, params, with_path=True))
    else:
        element = _GlyphLine(stroke, scale, params)
    try:
        groups = [group for group in element.to_stitch_groups(last_group) if len(group.stitches) > 1]
    except ExitThread:
        raise
    except Exception as error:
        # one broken stroke of a rare character is no reason to stitch nothing
        logger.warning("stroke of a letter: %s", error)
        return []
    return _finished(groups, stroke, float(params.get('min_stitch_length_mm', 0.3)))


LOCK_STITCHES = (LockStitch('start', 'half_stitch', 100, 0.7), LockStitch('end', 'half_stitch', 100, 0.7))


def _finished(groups: List[StitchGroup], stroke: Stroke, shortest: float) -> List[StitchGroup]:
    for group in groups:
        group.lock_stitches = LOCK_STITCHES
        group.force_lock_stitches = False
        group.trim_after = stroke.params.get('trim_after') == "True"
        group.set_minimum_stitch_length(shortest * PIXELS_PER_MM)
    return groups


def _thick_lines(strokes: Sequence[Stroke], letter: Letter) -> Dict[int, List[StitchGroup]]:
    """The strokes which are lines, stitched as if by hand: {index of the stroke: groups}."""
    lines: List[np.ndarray] = []
    indices: List[int] = []
    for index, stroke in enumerate(strokes):
        if stroke.is_satin or stroke.filled:
            continue
        for curves in stroke.curves:
            line = np.array(_flatten(curves, letter.scale)) / PIXELS_PER_MM
            # with an even number of repeats the line ends where it started, and the letter goes on from there
            ways = [line, line[::-1]] if _number(stroke.params, 'repeats', 1) % 2 == 0 else [line]
            lines += ways
            indices += [index] * len(ways)
    result: Dict[int, List[StitchGroup]] = {}
    if lines:
        for index, parts in zip(indices, hand_stitches(lines, letter.scale * letter.info.capital, letter.bold_width_mm())):
            result.setdefault(index, []).extend(StitchGroup(stitches=[Stitch(x, y) for x, y in (part * PIXELS_PER_MM).tolist()]) for part in parts)
    return {index: _finished(groups, strokes[index], 0.3) for index, groups in result.items()}


def _threads(groups: Sequence[StitchGroup]) -> BaseGeometry:
    """The area which these stitches cover."""
    lines = [LineString([(stitch.x, stitch.y) for stitch in group.stitches]) for group in groups]
    return _union([line.buffer(THREAD_MM * PIXELS_PER_MM / 2, quad_segs=2) for line in lines])


def _params(stroke: Stroke, shape: BaseGeometry, scale: float, fabric: Fabric) -> Dict[str, str]:
    """The settings of the font, adapted to the fabric and to the size of the letters."""
    params = {name: value for name, value in stroke.params.items() if name in INKSTITCH_ATTRIBS}
    params['min_stitch_length_mm'] = f"{min(_number(params, 'min_stitch_length_mm', 0.3), 0.4):g}"
    # without this the engine looks for a setting of the document
    params['min_jump_stitch_length_mm'] = "1"
    if not stroke.is_satin:
        if not stroke.filled:
            length = _number(params, 'running_stitch_length_mm', 2.0)
            params['running_stitch_length_mm'] = f"{min(length, 1.6):g}"
        return params

    spacing = _number(params, 'zigzag_spacing_mm', 0.4)
    if not NORMAL_SATIN_SPACING[0] <= spacing <= NORMAL_SATIN_SPACING[1]:
        return params
    pull = params.get('pull_compensation_mm', "0").split()
    # what the font adds is made for cotton
    extra = min(max(float(pull[0]) if pull else 0.0, 0.1), 0.25) + fabric.pull_compensation - get_fabric("cotton").pull_compensation
    length = max(sum(_rail_lengths(stroke)) * scale / 2, 1e-3)
    width = shape.area / length / PIXELS_PER_MM
    extra = max(extra, min((max(MIN_SATIN_MM, 0.75 * fabric.min_satin_width) - width) / 2, extra + 0.2), 0.05)
    width += 2 * extra
    params.update({
        'zigzag_spacing_mm': f"{fabric.satin_spacing:g}",
        'pull_compensation_mm': f"{extra:.2f}",
        'max_stitch_length_mm': f"{min(_number(params, 'max_stitch_length_mm', 7), fabric.max_satin_width):g}",
        'running_stitch_tolerance_mm': "0.2",
    })
    if stroke.params.get('keep_underlay') is None:
        for name in ('center_walk_underlay', 'contour_underlay', 'zigzag_underlay'):
            params[name] = str(name in _underlay(width, fabric))
        params['center_walk_underlay_stitch_length_mm'] = params['contour_underlay_stitch_length_mm'] = "2"
        params['contour_underlay_inset_mm'] = "0.4" if width > 2 else "0.3"
        params['zigzag_underlay_max_stitch_length_mm'] = "4"
    return params


def _underlay(width: float, fabric: Fabric) -> Tuple[str, ...]:
    """What lies below satin of this width in mm: narrow satin has only room for one line."""
    if width < 1.6:
        return ('center_walk_underlay',)
    if fabric.satin_underlay == "center":
        return ('center_walk_underlay',) if width < 2.6 else ('center_walk_underlay', 'zigzag_underlay')
    if width < 2.6 or fabric.satin_underlay == "contour":
        return ('contour_underlay',)
    return ('contour_underlay', 'zigzag_underlay')


def _rail_lengths(stroke: Stroke) -> List[float]:
    return sorted(float(np.hypot(*np.diff(sample_curves(curves, 8).reshape(-1, 2), axis=0).T).sum()) for curves in stroke.curves)[-2:]


def _number(params: Dict[str, str], name: str, default: float) -> float:
    try:
        return float(params[name].split()[0])
    except (KeyError, ValueError, IndexError):
        return default


def _connect(group: StitchGroup, next_group: StitchGroup, covered: Sequence[BaseGeometry], margin_mm: float = 0.2) -> None:
    """Decide how the thread gets to the next stitches: cut it, unless it is short or will be covered.  margin_mm: how exact these areas are"""
    if group.trim_after:
        return
    start, end = group.stitches[-1], next_group.stitches[0]
    distance = (end - start).length()
    if distance < 0.5 * PIXELS_PER_MM:
        return
    line = LineString([(start.x, start.y), (end.x, end.y)])
    margin = margin_mm * PIXELS_PER_MM
    near = _union([shape for shape in covered if shape.distance(line) <= margin])
    if line.difference(near.buffer(margin, quad_segs=1)).length > VISIBLE_THREAD_MM * PIXELS_PER_MM:
        group.trim_after = True
        return
    steps = math.ceil(distance / (TRAVEL_STITCH_MM * PIXELS_PER_MM))
    for step in range(1, steps):
        group.stitches.append(Stitch(start.x + (end.x - start.x) * step / steps, start.y + (end.y - start.y) * step / steps))


def _moved_group(group: StitchGroup, matrix: Matrix) -> StitchGroup:
    result = copy(group)
    points = np.array([(stitch.x, stitch.y) for stitch in group.stitches]) @ matrix[:, :2].T + matrix[:, 2]
    stitches = []
    for stitch, (x, y) in zip(group.stitches, points.tolist()):
        moved = copy(stitch)
        moved.x, moved.y = x, y
        stitches.append(moved)
    result.stitches = stitches
    return result


def _node(stroke: Stroke, scale: float, params: Dict[str, str], with_path: bool = False) -> inkex.PathElement:
    node = inkex.PathElement()
    node.set('id', "letter")
    if with_path:
        node.set('d', str(inkex.CubicSuperPath(_superpath(stroke, scale)).to_path()))
        node.style = inkex.Style({'fill': stroke.color, 'stroke': 'none', 'fill-rule': 'evenodd'})
        inkex.load_svg('<svg xmlns="http://www.w3.org/2000/svg"/>').getroot().append(node)
    for name, value in params.items():
        node.set(INKSTITCH_ATTRIBS[name], value)
    return node


def _superpath(stroke: Stroke, scale: float) -> List[List[List[List[float]]]]:
    """Each point as [control point before, point, control point after]."""
    result = []
    for curves in stroke.curves:
        points = curves * scale
        before = np.concatenate([points[:1, 0], points[:, 2]])
        on_line = np.concatenate([points[:1, 0], points[:, 3]])
        after = np.concatenate([points[:, 1], points[-1:, 3]])
        result.append(np.stack([before, on_line, after], axis=1).tolist())
    return result


BLACK = inkex.Color("black")
CENTER_LINE_STEP = 0.5 * PIXELS_PER_MM


class _GlyphElement(EmbroideryElement):
    """An element of the stitch engine without SVG document: looking up styles there takes longer than stitching a letter."""

    def __init__(self, stroke: Stroke, scale: float, params: Optional[Dict[str, str]] = None, target: Optional[Point] = None):
        super().__init__(_node(stroke, scale, stroke_params(stroke) if params is None else params))
        self._stroke = stroke
        self._scale = scale
        self._target = target
        self._flattened: Optional[List[List[List[float]]]] = None

    @property
    def paths(self) -> Any:
        if self._flattened is None:
            paths = [_flatten(curves, self._scale) for curves in self._stroke.curves]
            if self._stroke.is_satin and len(paths) > 2:
                # Rungs may end exactly at the rails, but they have to cross them
                lengths = [LineString(path).length for path in paths]
                shortest_rail = sorted(lengths)[-2]
                paths = [path if length >= shortest_rail else _longer(path, 0.4) for path, length in zip(paths, lengths)]
            self._flattened = paths
        return self._flattened

    def parse_path(self) -> Any:
        return inkex.CubicSuperPath(_superpath(self._stroke, self._scale))

    def next_stitch(self, next_element: Optional[EmbroideryElement]) -> Optional[Point]:
        return self._target if self.uses_next_element() else None

    @property
    def commands(self) -> Any:
        return [_Command(name, inkex.Vector2d(x * self._scale, y * self._scale)) for name, (x, y) in self._stroke.commands.items()]

    @property
    def is_closed_path(self) -> bool:
        return bool(np.allclose(self._stroke.curves[-1][0, 0], self._stroke.curves[-1][-1, 3]))

    clip_shape = None
    color = BLACK  # type: ignore[assignment]
    stroke_color = BLACK
    fill_color = None

    @property
    def stroke_width(self) -> float:
        return self._stroke.width * self._scale


def _along(line: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Points on a line, 0 is its start and 1 its end."""
    lengths = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    return np.stack([np.interp(steps * lengths[-1], lengths, line[:, axis]) for axis in (0, 1)], axis=1)


@dataclass
class _Command:
    command: str
    target_point: inkex.Vector2d


class _GlyphSatin(_GlyphElement, SatinColumn):
    def get_center_line_stitches(self, position: float, stitch_length: Optional[float] = None) -> List[Any]:
        """Like in the engine, which needs a third of the time of a whole letter only for this line."""
        parts = []
        for first, second in self.flattened_sections:
            rails = [np.array([(point[0], point[1]) for point in rail], dtype=float) for rail in (first, second)]
            longer = max(np.hypot(*np.diff(rail, axis=0).T).sum() for rail in rails)
            steps = np.linspace(0, 1, max(math.ceil(longer / CENTER_LINE_STEP), 1) + 1)
            start, end = (_along(rail, steps) for rail in rails)
            parts.append(start + (end - start) * position / 100)
        points = [EnginePoint(x, y) for x, y in np.concatenate(parts).tolist()]
        length = self.running_stitch_length if stitch_length is None else stitch_length
        stitches = even_running_stitch(points, [length], self.running_stitch_tolerance)
        return stitches if len(stitches) > 1 else [stitches[0], stitches[0]]


class _GlyphLine(_GlyphElement, StrokeElement):
    pass


def stroke_params(stroke: Stroke) -> Dict[str, str]:
    return {name: value for name, value in stroke.params.items() if name in INKSTITCH_ATTRIBS}


# ------------------------------------------------------------------------------------------------------------- samples

SAMPLE_SUPERSAMPLING = 4
# softer than black
SAMPLE_COLOR = "#333333"


def sample(font_id: str, text: str, height_px: int = 120, color: str = "", max_width_px: int = 1600, line: str = "thin") -> bytes:
    """A PNG with transparent background which is exactly height_px high.  Ask for twice the size on the page for a Retina display."""
    settings = TextSettings(text=" ".join(text.split()) or "Abc", font=font_id, line=line)
    settings.height = _font_of(settings).size
    return draw(settings, height_px, color, max_width_px)


def draw(settings: TextSettings, height_px: int, color: str = "", max_width_px: int = 1600) -> bytes:
    """A quick drawing of a text or monogram without stitching it.  color: of the text, or the one which fits the font."""
    letters, _notes = layout(settings)
    thread = get_font(settings.font).thread
    color = color or (thread if thread != TEXT_COLOR else SAMPLE_COLOR)
    height_px = min(max(int(height_px), 8), 1000)
    if not letters:
        return _png(np.zeros((height_px, height_px, 4), dtype=np.uint8))
    bounds = np.array([letter.shape.bounds for letter in letters])
    (left, top), (right, bottom) = bounds[:, :2].min(axis=0), bounds[:, 2:].max(axis=0)
    padding = max(1.0, height_px * 0.04)
    # Fonts with long loops would look tiny if they had to fit, and fonts without them huge: capital letters have the same size
    scale = min((height_px - 2 * padding) / (bottom - top), 0.62 * height_px / (settings.height * PIXELS_PER_MM),
                (max_width_px - 2 * padding) / (right - left))
    if settings.monogram != "none" or settings.frame != "none" or settings.curve != "straight" or len(settings.text.splitlines()) > 1:
        scale = min((height_px - 2 * padding) / (bottom - top), (max_width_px - 2 * padding) / (right - left))
    width_px = math.ceil((right - left) * scale + 2 * padding)

    fine = scale * SAMPLE_SUPERSAMPLING
    offset = np.array([width_px / 2, height_px / 2]) * SAMPLE_SUPERSAMPLING - np.array([left + right, top + bottom]) / 2 * fine
    size = (height_px * SAMPLE_SUPERSAMPLING, width_px * SAMPLE_SUPERSAMPLING)
    image = np.zeros((height_px, width_px, 4), dtype=np.float32)
    layers: Dict[Tuple[int, str], np.ndarray] = {}
    for letter in letters:
        matrix, threads_matrix = letter.full_matrix * fine, letter.matrix * fine
        matrix[:, 2] += offset
        threads_matrix[:, 2] += offset
        shapes = _stroke_shapes(letter)
        thick_lines = _thick_lines([stroke for stroke, _shape in shapes], letter) if letter.info.bold else {}
        for index, (stroke, shape) in enumerate(shapes):
            own_color = letter.color(stroke)
            key = (stroke.order if letter.info.main_color else 0, own_color)
            if key not in layers:
                layers[key] = np.zeros(size, dtype=np.uint8)
            if index in thick_lines:
                _draw_threads(layers[key], thick_lines[index], threads_matrix, max(1, round(THREAD_MM * PIXELS_PER_MM * fine)))
            else:
                _fill(layers[key], shape, matrix, max(1, round(0.3 * PIXELS_PER_MM * fine)) if stroke.is_satin else 0)
    for (_order, own_color), mask in sorted(layers.items(), key=lambda item: item[0][0]):
        alpha = cv2.resize(mask, (width_px, height_px), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
        shown = color if own_color in (TEXT_COLOR, FRAME_COLOR) else own_color
        paint = np.array([int(shown[index:index + 2], 16) for index in (5, 3, 1)] + [255], dtype=np.float32)
        image = image * (1 - alpha) + paint * alpha
    # the colors must not get darker at the edges
    covered = np.maximum(image[..., 3:], 1e-3) / 255
    image[..., :3] = image[..., :3] / covered
    return _png(np.clip(image + 0.5, 0, 255).astype(np.uint8))


def _fill(mask: np.ndarray, shape: BaseGeometry, matrix: Matrix, outline: int) -> None:
    for polygon in _polygons(shape):
        rings = [np.round((np.array(ring.coords) @ matrix[:, :2].T + matrix[:, 2]) * 16).astype(np.int32)
                 for ring in (polygon.exterior, *polygon.interiors)]
        cv2.fillPoly(mask, rings, 255, cv2.LINE_8, 4)
        if outline:
            # satin gets a bit wider than its shape
            cv2.polylines(mask, rings, True, 255, outline, cv2.LINE_8, 4)


def _draw_threads(mask: np.ndarray, groups: Sequence[StitchGroup], matrix: Matrix, width: int) -> None:
    lines = [np.array([(stitch.x, stitch.y) for stitch in group.stitches]) @ matrix[:, :2].T + matrix[:, 2] for group in groups]
    cv2.polylines(mask, [np.round(line * 16).astype(np.int32) for line in lines], False, 255, width, cv2.LINE_8, 4)


def _polygons(shape: BaseGeometry) -> Iterable[Polygon]:
    if isinstance(shape, Polygon):
        return [shape] if not shape.is_empty else []
    if isinstance(shape, MultiPolygon) or hasattr(shape, 'geoms'):
        return [polygon for part in shape.geoms for polygon in _polygons(part)]
    return []


def _png(image: np.ndarray) -> bytes:
    return cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 4])[1].tobytes()


# ------------------------------------------------------------------------------------------------------------ geometry

def _move(x: float, y: float) -> Matrix:
    return np.array([[1.0, 0.0, x], [0.0, 1.0, y]])


def _turn(angle: float) -> Matrix:
    return np.array([[math.cos(angle), -math.sin(angle), 0.0], [math.sin(angle), math.cos(angle), 0.0]])


def _multiply(first: Matrix, second: Matrix) -> Matrix:
    return np.hstack([first[:, :2] @ second[:, :2], (first[:, :2] @ second[:, 2] + first[:, 2])[:, None]])


def _moved(letter: Letter, x: float, y: float) -> Letter:
    return Letter(letter.glyph, letter.info, letter.source, letter.scale, _multiply(_move(x, y), letter.matrix), letter.frame)


def _transformed(shape: BaseGeometry, matrix: Matrix) -> BaseGeometry:
    (a, b, x), (c, d, y) = matrix.tolist()
    return affine_transform(shape, [a, b, c, d, x, y])
