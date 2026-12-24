# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""From a picture to shapes in stitching order."""

import logging
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..artwork import Artwork
from ..fabrics import Fabric
from ..machine import HOOP_MM
from ..model import PictureSettings
from . import areas, background, drawing, flat, grade, lines, outline, photo, remarks, sketch, subject, words
from .color import to_hex
from .masks import NOTHING, opened, parts_of
from .picture import HIGHEST, Picture, read_picture
from .shapes import NEARLY_RIGHT, Maker, box_around, place
from .words import SmallWords, Words


logger = logging.getLogger("stitchwell")

# A small part of a picture isn't looked at together with all of the rest.  That would need minutes and a lot of memory.
LARGEST_PASS = 2.2
# see shapes.NEARLY_RIGHT
LINES_NEARLY_RIGHT = 0.8, 1.25
# A photo which is as wide as this (mm) shows what is in it
CLEAR_WIDTH = 100.0


# Inkscape's library lets numpy raise errors for things which are harmless here
@np.errstate(invalid="ignore", divide="ignore", over="ignore")
def digitize(path: str, width: float, settings: PictureSettings, fabric: Fabric) -> Artwork:
    """width: of the embroidery in mm, without the empty margin of the picture.  0: the natural size."""
    # the border lies around the picture, and both together have the size which was asked for
    edge = min(outline.BORDER_OUTSIDE, 0.1 * width) if settings.border else 0.0
    tried = [(edge, _digitize(path, width, edge, settings, fabric))]
    # how much room the border needs depends on what it finds at the edge
    slope = -2.0
    while settings.border and width and tried[-1][1].shapes and len(tried) < 4 and abs(tried[-1][1].width - width) >= 0.02 * width:
        edge, last = tried[-1]
        if len(tried) > 1 and (edge - tried[-2][0]) * (last.width - tried[-2][1].width) < 0:
            slope = (last.width - tried[-2][1].width) / (edge - tried[-2][0])
        edge = float(np.clip(edge + (width - last.width) / slope, 0, 0.35 * width))
        tried.append((edge, _digitize(path, width, edge, settings, fabric)))
    return min((result for _edge, result in tried), key=lambda result: abs(result.width - width) if result.shapes else np.inf)


def _digitize(path: str, width: float, edge: float, settings: PictureSettings, fabric: Fabric) -> Artwork:
    """edge: what the border needs on each side."""
    try:
        picture = read_picture(path, width - 2 * edge, settings.crop)
        if picture.crayons and settings.style == "outline":
            # there is a line around every stroke otherwise
            picture.kind = "photo"
        if _is_empty(picture, settings):
            return Artwork(picture.width_mm, picture.height_mm, [], [*picture.notes, remarks.EMPTY], [remarks.EMPTY], "poor", remarks.EMPTY)
        # the corners of a picture which fills everything don't show the background any more
        picture.plain = _plain_color(picture, settings)
        picture, settings = _without_margin(picture, path, settings)
    except (OSError, ValueError, SyntaxError, MemoryError) as error:
        logger.warning("can't read %s: %s", path, error)
        return Artwork(width, width, [], [remarks.UNREADABLE], [remarks.UNREADABLE], "poor", remarks.UNREADABLE)
    wanted = width or picture.width_mm
    if picture.height_mm > HIGHEST:
        wanted *= HIGHEST / picture.height_mm
        picture = read_picture(path, picture.width_mm * HIGHEST / picture.height_mm, settings.crop, picture)
    result = _convert(picture, path, settings, fabric)
    if picture.kind == "photo" and wanted < CLEAR_WIDTH and _is_mostly_lost(result, wanted):
        picture, settings, result = _seen_larger(picture, result, path, settings, fabric)
    if result.shapes:
        wanted = min(wanted, HIGHEST / _steepness(result))
        picture, result = _with_full_width(picture, result, path, settings, fabric, wanted - 2 * edge)
        wanted = min(wanted, HIGHEST / _steepness(result))
    # the border is not a part of the picture
    grade.judge(picture, result, settings, fabric)
    if settings.border and result.shapes:
        result.shapes += outline.border_of(result.shapes, Maker(picture, fabric), fabric)
    place(result, picture, wanted, _nearly_right(picture, settings))
    return result


def _convert(picture: Picture, path: str, settings: PictureSettings, fabric: Fabric) -> Artwork:
    result = Artwork(picture.width_mm, picture.height_mm, [], notes=list(picture.notes))
    if settings.style == "sketch" or (picture.kind == "photo" and settings.style == "outline"):
        if picture.plain is not None:
            picture.opaque = ~background.outside_of(background.is_like(picture, picture.plain), picture.pixels_per_mm)
        if picture.opaque is not None:
            # without it the subject has no edge where it touches the one of the picture
            background.add_margin(picture, picture.plain)
        sketch.convert(picture, path, settings, fabric, result, hatching=settings.style == "sketch")
    elif picture.kind == "photo":
        photo.convert(picture, path, settings, fabric, _limits(settings, fabric, picture), result)
    else:
        background.add_margin(picture, picture.plain)
        _convert_flat(picture, settings, fabric, result)
    return result


def _is_mostly_lost(result: Artwork, width: float) -> bool:
    return not result.shapes or _width_of(result) < 0.5 * width


def _seen_larger(picture: Picture, result: Artwork, path: str, settings: PictureSettings,
                 fabric: Fabric) -> Tuple[Picture, PictureSettings, Artwork]:
    """A tall subject is only a few mm wide in a small photo, and nothing is left of it.  In a large one it can be found."""
    larger = read_picture(path, CLEAR_WIDTH, settings.crop, picture)
    found = _convert(larger, path, settings, fabric)
    if not found.shapes or not _is_mostly_lost(found, CLEAR_WIDTH):
        return picture, settings, result
    closer = replace(settings, crop=_inside(settings.crop, _box_of(found, larger)))
    part = read_picture(path, picture.width_mm, closer.crop, picture)
    converted = _convert(part, path, closer, fabric)
    return (part, closer, converted) if converted.shapes else (picture, settings, result)


def _box_of(artwork: Artwork, picture: Picture) -> Tuple[float, float, float, float]:
    """The part of the picture (0...1) which has stitches."""
    left, top, right, bottom = box_around(artwork.shapes)
    width, height = picture.width_mm, picture.height_mm
    return left / width + 0.5, top / height + 0.5, right / width + 0.5, bottom / height + 0.5


def _with_full_width(picture: Picture, result: Artwork, path: str, settings: PictureSettings, fabric: Fabric,
                     width: float) -> Tuple[Picture, Artwork]:
    """Once more, if the stitches are much narrower than the picture because the background or words were left out."""
    nearly = 1 - 1 / NEARLY_RIGHT[1]
    if _off(result, width) < nearly or _width_of(result) > width:
        return picture, result
    box = _box_of(result, picture)
    larger = (width * width / _width_of(result), settings.crop)
    closer = (width, _inside(settings.crop, box))
    # What the subject is depends on what is around it, paper is only known where it is empty, and nothing should be cut into halves
    whole = picture.kind != "flat" or settings.style == "sketch" or background.cuts_through(picture, box)
    ways: List[Tuple[float, Optional[List[float]]]] = [larger, closer] if whole and larger[0] < LARGEST_PASS * width else [closer]
    if picture.kind == "photo":
        # an own outline is much better than a frame
        ways = [closer] if photo.ROUND_FRAME in result.notes and _stands_out(picture, path, *closer, settings) else ways[:1]
    best, best_crop = (picture, result), settings.crop
    enough = 1 - 1 / _nearly_right(picture, settings)[1]
    for attempt in range(len(ways) + 1):
        # a sketch has other lines in every size
        picture_width, crop = ways[attempt] if attempt < len(ways) else (best[0].width_mm * width / _width_of(best[1]), best_crop)
        if picture_width > LARGEST_PASS * width:
            break
        again = read_picture(path, picture_width, crop, picture)
        converted = _convert(again, path, replace(settings, crop=crop), fabric)
        if converted.shapes and _off(converted, width) < _off(best[1], width):
            best, best_crop = (again, converted), crop
        if _off(best[1], width) < enough or _is_far_too_high(best[1], width):
            break
    if best[1] is not result:
        remarks.keep_words(result, best[1])
    return best


def _nearly_right(picture: Picture, settings: PictureSettings) -> Tuple[float, float]:
    """The distance of single lines matters less than the width of areas."""
    return LINES_NEARLY_RIGHT if picture.kind == "photo" and settings.style != "filled" else NEARLY_RIGHT


def _stands_out(whole: Picture, path: str, width: float, crop: Optional[List[float]], settings: PictureSettings) -> bool:
    """Whether this part of the photo has a clear subject."""
    return subject.find(read_picture(path, width, crop, whole), path, replace(settings, crop=crop)).kind == "cut"


def _is_far_too_high(artwork: Artwork, width: float) -> bool:
    """Nobody can stitch this in any hoop.  Only its size is interesting, and that is known already."""
    return _steepness(artwork) * width > 2 * max(HOOP_MM)


def _steepness(artwork: Artwork) -> float:
    """How often the width fits into the height."""
    left, top, right, bottom = box_around(artwork.shapes)
    return max(bottom - top, 1e-6) / max(right - left, 1e-6)


def _width_of(artwork: Artwork) -> float:
    left, _top, right, _bottom = box_around(artwork.shapes)
    return right - left


def _off(artwork: Artwork, width: float) -> float:
    """How far this is from the width.  Something which is too wide doesn't fit into the hoop."""
    share = _width_of(artwork) / width
    return 1 - share if share < 1 else 3 * (share - 1)


def _is_empty(picture: Picture, settings: PictureSettings) -> bool:
    if picture.opaque is not None:
        return not picture.opaque.any()
    return bool(settings.background != "keep" and np.ptp(picture.rgb, axis=(0, 1)).max() < 6)


def _plain_color(picture: Picture, settings: PictureSettings) -> Optional[np.ndarray]:
    """The color of the background which is not stitched."""
    if picture.opaque is not None or settings.background == "keep" or picture.kind != "flat":
        return None
    return background.plain_color(picture, settings.background == "remove")


def _without_margin(picture: Picture, path: str, settings: PictureSettings) -> Tuple[Picture, PictureSettings]:
    """The picture again, but only what isn't empty, and as wide as the whole picture was.  The settings have the crop for it."""
    if settings.background == "keep":
        return picture, settings
    if picture.kind == "drawing":
        box = drawing.content_box(picture)
    else:
        box = background.content_box(picture, picture.plain)
    if box is None:
        return picture, settings
    crop = _inside(settings.crop, box)
    closer = read_picture(path, picture.width_mm, crop, picture)
    return closer, replace(settings, crop=crop)


def _inside(crop: Optional[List[float]], box: Tuple[float, float, float, float]) -> List[float]:
    """The crop of the whole picture for a part of what was cropped already.  All numbers are 0...1."""
    left, top, right, bottom = crop if crop and len(crop) == 4 else (0.0, 0.0, 1.0, 1.0)
    left, right, top, bottom = min(left, right), max(left, right), min(top, bottom), max(top, bottom)
    x1, y1, x2, y2 = (min(max(value, 0.0), 1.0) for value in box)
    return [left + x1 * (right - left), top + y1 * (bottom - top), left + x2 * (right - left), top + y2 * (bottom - top)]


def _limits(settings: PictureSettings, fabric: Fabric, picture: Picture) -> areas.Limits:
    factor = 4 ** (0.5 - min(max(settings.detail, 0.0), 1.0))
    if picture.kind == "photo":
        return areas.Limits(speck=9 * factor, contrast_speck=2.5 * factor, narrow=1.5 * factor ** 0.5,
                            satin_max=min(6.2, fabric.max_satin_width - 0.3), smooth=0.8, contrast=32)
    # the outline of a small picture is only known as exactly as its pixels
    return areas.Limits(speck=5 * factor, contrast_speck=(3.0 if picture.kind == "drawing" else 1.2) * factor, narrow=1.0 * factor ** 0.5,
                        hole=0.2 if picture.kind == "drawing" else 0.5, bold_pen=5.0 if picture.kind == "drawing" else 2.6,
                        line_max=min(5.0, fabric.max_satin_width - 0.5), satin_max=min(6.2, fabric.max_satin_width - 0.3),
                        smooth=float(np.clip(1.3 * picture.grain, 0.3, 1.0)), tolerance=float(np.clip(1.2 * picture.grain, 0.12, 0.4)))


@dataclass
class _ColorMap:
    """Which thread belongs to which pixel."""
    colors: np.ndarray
    labels: np.ndarray
    # for each color the pixels of its lines
    lines: Dict[int, np.ndarray]
    # number of details which are too small
    lost: int
    words: List[Words]
    small_words: SmallWords
    # white gaps which are not stitched could be a part of the subject
    unsure_gaps: bool

    def used(self) -> int:
        return len({int(label) for label in np.unique(self.labels) if label != NOTHING} | set(self.lines) | set(self.small_words.thin))


def _convert_flat(picture: Picture, settings: PictureSettings, fabric: Fabric, result: Artwork) -> None:
    ppm = picture.pixels_per_mm
    limits = _limits(settings, fabric, picture)
    hand_drawn = picture.kind == "drawing"
    thin = np.zeros(picture.size, dtype=bool) if hand_drawn else flat.thicken_hairlines(picture)
    on_paper = hand_drawn and settings.background != "keep"
    plain = picture.plain
    result.background_removed = on_paper or plain is not None or picture.opaque is not None
    # The background needs no thread, except if there is the same color inside
    found = _find_colors(picture, settings.color_count + (plain is not None), plain, on_paper, limits, fabric)
    if found.used() > max(settings.color_count, 2):
        found = _find_colors(picture, max(settings.color_count, 2), plain, on_paper, limits, fabric, found.labels == NOTHING)
    remarks.about_words(result, found.words, thin, found.small_words.left_out, fabric, ppm)
    remarks.about_nothing(result, found.labels, plain is not None)
    if found.unsure_gaps:
        remarks.add(result, remarks.WHITE_IS_FABRIC)
    if found.lost > 2:
        remarks.add(result, remarks.DETAILS_LOST, count=found.lost)

    if settings.style == "outline":
        _only_lines(found.labels, found.colors, found.lines, fabric, ppm)
    maker = Maker(picture, fabric)
    names = [to_hex(color) for color in found.colors]
    art = {index: lines.find_line_art(mask, maker, solid=found.labels == index, hand_drawn=hand_drawn)
           for index, mask in reversed(found.lines.items())}
    # thin lines sink into rough fabrics
    satin_from = 0.0 if words.is_rough(fabric) else 0.65 * fabric.min_satin_width * ppm
    lines.choose_kinds([part for parts in art.values() for part in parts], satin_from, hand_drawn)
    thin_letters = {index: lines.find_line_art(mask, maker) for index, mask in found.small_words.thin.items()}
    lines.choose_kinds([part for parts in thin_letters.values() for part in parts], np.inf)
    line_shapes = [shape for group in (art, thin_letters) for index, parts in group.items() for part in parts
                   for shape in lines.stitch_lines(part, names[index], maker)]
    area_shapes = areas.shapes_of(found.labels, found.lines, names, limits, maker, maker.covered(line_shapes))
    lines.without_double_underlay(line_shapes, area_shapes)
    result.shapes = area_shapes + line_shapes


def _find_colors(picture: Picture, count: int, plain: Optional[np.ndarray], on_paper: bool, limits: areas.Limits,
                 fabric: Fabric, known_gaps: Optional[np.ndarray] = None) -> _ColorMap:
    """plain: the color of the background.  on_paper: only the lines of a drawing are wanted.

    known_gaps: where the fabric shows.  With fewer colors it is harder to see what is between two parts and what belongs to one of them.
    """
    ppm = picture.pixels_per_mm
    if on_paper:
        colors, labels = drawing.find_colors(picture, count)
    else:
        visible = np.ones(picture.size, dtype=bool) if picture.opaque is None else picture.opaque
        colors, labels = flat.find_colors(picture, visible, count, plain)
        if picture.paper is not None and plain is not None:
            drawing.one_color_for_each_pen(colors, labels, ppm)
            labels = drawing.fill_between_strokes(labels, len(colors) - 1, ppm)
    letters = words.find_words(labels, len(colors), ppm)
    words.add_hairlines(letters, labels, colors, picture.lab, ppm)
    small_words = words.take_out(labels, letters, fabric, ppm, NOTHING if plain is None else len(colors) - 1)
    labels, lost = areas.absorb_specks(labels, colors, limits, ppm)
    if plain is not None:
        white = labels == len(colors) - 1
        # With few colors a part of the subject can become white too, and that is stitched
        subject = opened(white & ~background.is_like(picture, plain), picture.pixels(max(0.4, 3 * picture.grain)))
        # paper is only paper, also in the middle of a drawing
        labels[white if picture.paper is not None else background.outside_of(white & ~subject, ppm, labels)] = NOTHING
        labels, _lost = areas.absorb_specks(labels, colors, limits, ppm, whiskers=False)
    elif picture.opaque is not None:
        areas.close_gaps(labels, colors, ppm)
    line_masks = areas.find_line_masks(labels, colors, limits, ppm, picture.kind == "drawing")
    unsure = False
    if plain is not None:
        gaps, unsure = background.gaps_between_parts(labels, len(colors) - 1, _all_pixels(line_masks, labels), ppm)
        if known_gaps is not None:
            gaps |= known_gaps & (labels == len(colors) - 1)
        gaps &= ~subject
        if gaps.any():
            labels[gaps] = NOTHING
            line_masks = areas.find_line_masks(labels, colors, limits, ppm)
        _open_line_drawings(labels, (labels == len(colors) - 1) & ~subject, line_masks)
    return _ColorMap(colors, labels, line_masks, lost, letters, small_words, unsure)


def _all_pixels(line_masks: Dict[int, np.ndarray], labels: np.ndarray) -> np.ndarray:
    result = np.zeros(labels.shape, dtype=bool)
    for mask in line_masks.values():
        result |= mask
    return result


def _open_line_drawings(labels: np.ndarray, white: np.ndarray, line_masks: Dict[int, np.ndarray]) -> None:
    """The white inside of letters and simple line drawings is the fabric.  It is only stitched where there are other colors too."""
    all_lines = _all_pixels(line_masks, labels)
    pens = [index for index, mask in line_masks.items() if mask.any()]
    for box, part, area in parts_of(labels != NOTHING, margin=1):
        painted = part & ~all_lines[box] & ~white[box]
        # eyes and noses which were drawn with the pen of the lines
        dots = painted & np.isin(labels[box], pens)
        if (painted & ~dots).sum() < 0.005 * area and dots.sum() < 0.12 * area:
            labels[box][part & white[box]] = NOTHING


def _only_lines(labels: np.ndarray, colors: np.ndarray, line_masks: Dict[int, np.ndarray], fabric: Fabric, ppm: float) -> None:
    """Lines where areas end, and no areas except for small dark ones like eyes."""
    if not (labels != NOTHING).any():
        return
    main, solid = outline.add_edges(labels, colors, line_masks, max(0.6, 0.7 * fabric.min_satin_width), ppm)
    labels[~solid & ~line_masks[main]] = NOTHING
