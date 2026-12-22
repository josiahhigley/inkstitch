# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Names and monograms with the embroidery fonts of Ink/Stitch."""

from functools import lru_cache
from typing import Dict, List, Optional

import inkex
from lib.lettering import Font, get_font_list
from lib.svg import PIXELS_PER_MM

from .model import TextSettings

DEFAULT_FONT = "geneva_simple"


@lru_cache(maxsize=1)
def fonts() -> Dict[str, Font]:
    return {font.id: font for font in get_font_list(False)}


def get_font(font_id: str) -> Font:
    available = fonts()
    return available.get(font_id) or available.get(DEFAULT_FONT) or next(iter(available.values()))


def render(settings: TextSettings, parent: inkex.Group) -> Optional[inkex.Group]:
    """Add the text to the parent, centered on its origin.  The parent has to use pixels as unit."""
    font = get_font(settings.font)
    lines = [line for line in settings.text.splitlines() if line.strip()]
    if not lines:
        return None

    placement = inkex.Group()
    parent.append(placement)
    group = inkex.Group()
    placement.append(group)
    scale = settings.height / font.size
    font.render_text("\n".join(lines), group, back_and_forth=False, trim_option=0, text_align=1,
                     letter_spacing=settings.letter_spacing)
    group.transform = inkex.Transform(scale=scale) @ group.transform

    box = group.bounding_box()
    if box is None:
        placement.delete()
        return None
    placement.transform = inkex.Transform(translate=(-box.center.x, -box.center.y))
    return placement


def missing_characters(settings: TextSettings) -> List[str]:
    font = get_font(settings.font)
    glyphs = font.get_variant(font.default_variant).glyphs
    return sorted({character for character in settings.text if not character.isspace() and character not in glyphs})


def recommended_height(font: Font) -> Dict[str, float]:
    return {"size": font.size, "min": round(font.size * font.min_scale, 1), "max": round(font.size * font.max_scale, 1)}


def to_mm(pixels: float) -> float:
    return pixels / PIXELS_PER_MM
