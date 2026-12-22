# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""From a picture to shapes in stitching order."""

from typing import Dict, List

import cv2
import numpy as np

from ..artwork import ArtShape, Artwork
from ..fabrics import Fabric
from ..model import PictureSettings
from . import areas, background, drawing, flat, lines, photo, sketch
from .color import to_hex
from .curves import lengths
from .masks import NOTHING, grow, parts_of
from .picture import Picture, read_picture
from .shapes import Maker


def digitize(path: str, width: float, settings: PictureSettings, fabric: Fabric) -> Artwork:
    picture = read_picture(path, width, settings.crop)
    result = Artwork(picture.width_mm, picture.height_mm, [], notes=picture.notes)
    if settings.style == "sketch":
        _convert_sketch(picture, path, settings, fabric, result)
    elif picture.kind == "photo" and settings.style == "outline":
        _convert_sketch(picture, path, settings, fabric, result, hatching=False)
    elif picture.kind == "photo":
        _convert_photo(picture, path, settings, fabric, result)
    else:
        _convert_flat(picture, settings, fabric, result)
    return result


def _limits(settings: PictureSettings, fabric: Fabric, picture: Picture) -> areas.Limits:
    factor = 4 ** (0.5 - min(max(settings.detail, 0.0), 1.0))
    if picture.kind == "photo":
        return areas.Limits(speck=9 * factor, contrast_speck=2.5 * factor, narrow=1.5 * factor ** 0.5,
                            satin_max=min(6.2, fabric.max_satin_width - 0.3), smooth=0.8, contrast=32)
    # the outline of a small picture is only known as exactly as its pixels
    pixel = max(picture.width_mm, picture.height_mm) / picture.original_size
    return areas.Limits(speck=5 * factor, contrast_speck=(3.0 if picture.kind == "drawing" else 1.2) * factor, narrow=1.0 * factor ** 0.5, line_max=min(5.0, fabric.max_satin_width - 0.5),
                        satin_max=min(6.2, fabric.max_satin_width - 0.3), smooth=float(np.clip(1.3 * pixel, 0.3, 1.0)))


def _visible_part(picture: Picture, path: str, settings: PictureSettings, result: Artwork) -> np.ndarray:
    """What will be stitched of a photo."""
    visible = picture.opaque
    if visible is None and settings.background != "keep":
        visible = background.photo_subject(picture, path, settings.crop, settings.background == "remove")
    result.background_removed = visible is not None
    return np.ones(picture.size, dtype=bool) if visible is None else visible


def _convert_photo(picture: Picture, path: str, settings: PictureSettings, fabric: Fabric, result: Artwork) -> None:
    limits = _limits(settings, fabric, picture)
    visible = _visible_part(picture, path, settings, result)
    colors, labels = photo.find_colors(picture, visible, settings.color_count)
    labels, _lost = areas.absorb_specks(labels, colors, limits, picture.pixels_per_mm)
    result.shapes = _area_shapes(labels, {}, [to_hex(color) for color in colors], limits, Maker(picture, fabric))


def _convert_sketch(picture: Picture, path: str, settings: PictureSettings, fabric: Fabric, result: Artwork, hatching: bool = True) -> None:
    visible = _visible_part(picture, path, settings, result)
    sheet = sketch.prepare(picture, visible)
    maker = Maker(picture, fabric)
    colors, labels = photo.find_colors(picture, visible, min(settings.color_count, 4))
    height, width = sheet.tone.shape
    labels = cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)
    order = np.argsort(-colors[:, 0])
    names = [to_hex(color) for color in colors]
    if hatching:
        taken = grow(sketch.contour_mask(sheet, settings.detail), 0.4 * sheet.ppm)
        pieces = sketch.hatch(sheet, sheet.seen & ~taken, settings.detail)
        for index in order:
            mine = [part for line in pieces for part in _parts_with(line, labels, int(index), 3 * sheet.ppm)]
            for line in sketch.chain(mine, labels == index, 2.6 * sheet.ppm):
                shape = maker.run(names[index], line * picture.pixels_per_mm / sheet.ppm, stitch_length=2.4)
                if shape is not None:
                    result.shapes.append(shape)
    mask = sketch.contour_mask(sheet, settings.detail) | sketch.frame_of(sheet.seen, sheet.ppm)
    full = cv2.resize(mask.astype(np.float32), (picture.size[1], picture.size[0]), interpolation=cv2.INTER_CUBIC) > 0.5
    for art in lines.find_line_art(full, maker, min_length_mm=4.0, satin_from=1.2):
        result.shapes += lines.stitch_lines(art, names[order[-1]], maker)


def _parts_with(line: np.ndarray, labels: np.ndarray, index: int, shortest: float) -> List[np.ndarray]:
    """The pieces of a line where the picture has this color."""
    height, width = labels.shape
    x, y = np.clip(line[:, 0].astype(int), 0, width - 1), np.clip(line[:, 1].astype(int), 0, height - 1)
    mine = np.concatenate([[False], labels[y, x] == index, [False]])
    changes = np.flatnonzero(np.diff(mine.astype(int)))
    return [line[start:end] for start, end in zip(changes[::2], changes[1::2]) if end - start > 1 and lengths(line[start:end])[-1] > shortest]


def _convert_flat(picture: Picture, settings: PictureSettings, fabric: Fabric, result: Artwork) -> None:
    ppm = picture.pixels_per_mm
    limits = _limits(settings, fabric, picture)
    visible = np.ones(picture.size, dtype=bool) if picture.opaque is None else picture.opaque
    plain = None
    if picture.kind == "drawing" and settings.background != "keep":
        colors, labels = drawing.find_colors(picture, settings.color_count)
        result.background_removed = True
    else:
        if picture.opaque is None and settings.background != "keep":
            plain = background.plain_color(picture, settings.background == "remove")
        colors, labels = flat.find_colors(picture, visible, settings.color_count, plain)
        result.background_removed = plain is not None or picture.opaque is not None
    if plain is not None:
        labels[background.outside_of(labels == len(colors) - 1, ppm)] = NOTHING
    labels, _lost = areas.absorb_specks(labels, colors, limits, ppm)
    line_masks = areas.find_line_masks(labels, colors, limits, ppm)
    if plain is not None:
        _open_line_drawings(labels, len(colors) - 1, line_masks)
    maker = Maker(picture, fabric)
    names = [to_hex(color) for color in colors]
    result.shapes = _area_shapes(labels, line_masks, names, limits, maker)
    for index, mask in reversed(line_masks.items()):
        for art in lines.find_line_art(mask, maker, satin_from=0.3 if picture.kind == "drawing" else 0.55):
            result.shapes += lines.stitch_lines(art, names[index], maker)


def _open_line_drawings(labels: np.ndarray, white: int, line_masks: Dict[int, np.ndarray]) -> None:
    """The white inside of letters and simple line drawings is the fabric.  It is only stitched where there are other colors too."""
    all_lines = np.zeros(labels.shape, dtype=bool)
    for mask in line_masks.values():
        all_lines |= mask
    for box, part, _area in parts_of(labels != NOTHING, margin=1):
        content = labels[box][part & ~all_lines[box]]
        if not len(content) or (content == white).mean() > 0.995:
            region = labels[box]
            region[part & (region == white)] = NOTHING


def _area_shapes(labels: np.ndarray, line_masks: Dict[int, np.ndarray], names: List[str], limits: areas.Limits, maker: Maker) -> List[ArtShape]:
    below = areas.area_map(labels, line_masks, maker.picture.pixels_per_mm)
    found, counts = np.unique(below[below >= 0], return_counts=True)
    order = [int(label) for label in found[np.argsort(-counts)]]
    # the color of the outlines comes last, together with the lines
    order = [label for label in order if label not in line_masks] + [label for label in reversed(line_masks) if label in order]
    area_maker = areas.AreaMaker(maker, limits, names)
    area_maker.add_all(below, labels, order)
    return area_maker.shapes()
