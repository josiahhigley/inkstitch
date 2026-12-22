# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""From a picture to shapes in stitching order."""

from typing import Dict, List

import numpy as np

from ..artwork import ArtShape, Artwork
from ..fabrics import Fabric
from ..model import PictureSettings
from . import areas, background, drawing, flat, lines, photo
from .color import to_hex
from .masks import NOTHING, parts_of
from .picture import Picture, read_picture
from .shapes import Maker


def digitize(path: str, width: float, settings: PictureSettings, fabric: Fabric) -> Artwork:
    picture = read_picture(path, width, settings.crop)
    result = Artwork(picture.width_mm, picture.height_mm, [], notes=picture.notes)
    if picture.kind == "photo":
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
    return areas.Limits(speck=5 * factor, contrast_speck=1.2 * factor, narrow=1.0 * factor ** 0.5, line_max=min(5.0, fabric.max_satin_width - 0.5),
                        satin_max=min(6.2, fabric.max_satin_width - 0.3), smooth=float(np.clip(1.3 * pixel, 0.3, 1.0)))


def _convert_photo(picture: Picture, path: str, settings: PictureSettings, fabric: Fabric, result: Artwork) -> None:
    limits = _limits(settings, fabric, picture)
    visible = picture.opaque
    if visible is None and settings.background != "keep":
        visible = background.photo_subject(picture, path, settings.crop, settings.background == "remove")
    result.background_removed = visible is not None
    if visible is None:
        visible = np.ones(picture.size, dtype=bool)
    colors, labels = photo.find_colors(picture, visible, settings.color_count)
    labels, _lost = areas.absorb_specks(labels, colors, limits, picture.pixels_per_mm)
    result.shapes = _area_shapes(labels, {}, [to_hex(color) for color in colors], limits, Maker(picture, fabric))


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
        for art in lines.find_line_art(mask, maker):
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
