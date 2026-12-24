# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""What somebody who wants to sew this should know."""

from typing import List

import numpy as np

from ..artwork import Artwork
from ..fabrics import Fabric
from ..machine import HOOP_MM
from .masks import NOTHING
from .words import Words, find_words, is_rough, is_written, readable_height

# Artwork.remarks has these texts as they are here, so that others can look for them
UNREADABLE = "This picture couldn't be opened. Please save it again as PNG or JPG and add it once more."
EMPTY = "There is nothing to stitch in this picture: it is empty or has only one color."
ALL_BACKGROUND = "Everything here looked like background. Choose \"Keep the background\" to stitch the whole picture."
DETAILS_LOST = "{count} tiny details were left out, because thread is too thick for them."
WORDS_LEFT_OUT = "The words were left out. They would be only {height} mm high, and nobody could read them."
WORDS_UNREADABLE = "The words are only {height} mm high, too small to be read in thread."
WORDS_THIN = "The words are {height} mm high and stitched with thin lines."
WORDS_SMALL = "The words are {height} mm high, which is small for this fabric."
# all of them say something about the words of the picture
ABOUT_WORDS = (WORDS_LEFT_OUT, WORDS_UNREADABLE, WORDS_THIN, WORDS_SMALL)
WHITE_IS_FABRIC = "White gaps between the parts of this picture stay open, so your fabric shows there."


def add(result: Artwork, text: str, **values: object) -> None:
    result.remarks.append(text)
    result.notes.append(text.format(**values))


def keep_words(first: Artwork, again: Artwork) -> None:
    """The words were left out, and what is left was converted once more.  It doesn't know them any more."""
    if WORDS_LEFT_OUT in first.remarks:
        again.notes[:] = [note for note in again.notes if not any(_is(note, text) for text in ABOUT_WORDS)]
        again.remarks[:] = [text for text in again.remarks if text not in ABOUT_WORDS]
        again.notes += [note for note in first.notes if _is(note, WORDS_LEFT_OUT)]
        again.remarks.append(WORDS_LEFT_OUT)


def _is(note: str, text: str) -> bool:
    return note.startswith(text.split("{")[0])


def about_words(result: Artwork, words: List[Words], thin: np.ndarray, left_out: bool, fabric: Fabric, ppm: float) -> None:
    """thin: what is thinner than thread, because tiny letters have no color of their own.  left_out: the small ones were not stitched."""
    tiny = [row for row in find_words(np.where(thin, 0, NOTHING), 1, ppm) if is_written(row, ppm)]
    heights = [row.height for row in words + tiny]
    if not heights or min(heights) >= fabric.min_letter_height:
        return
    height, readable = min(heights), readable_height(fabric)
    good = fabric.min_letter_height if height >= readable else readable
    if height < readable:
        text = WORDS_LEFT_OUT if left_out else WORDS_UNREADABLE
    else:
        text = WORDS_SMALL if is_rough(fabric) else WORDS_THIN
    width = 5 * int(np.ceil(result.width * good / height / 5))
    size = width, width * result.height / result.width
    if min(size) <= min(HOOP_MM) and max(size) <= max(HOOP_MM):
        hint = f"They {'will be readable' if height < readable else 'look better'} from {width} mm wide on. Or type them with \"Add a name\"."
    else:
        hint = "Type them with \"Add a name\" instead."
    add(result, text, height=f"{height:.0f}" if height >= 1.5 else "1")
    result.notes[-1] += " " + hint


def about_nothing(result: Artwork, labels: np.ndarray, removed: bool) -> None:
    if not (labels != NOTHING).any():
        add(result, ALL_BACKGROUND if removed else EMPTY)
