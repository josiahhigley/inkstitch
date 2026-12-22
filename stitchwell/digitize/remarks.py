# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""What somebody who wants to sew this should know."""

from typing import List

import numpy as np

from ..artwork import Artwork
from ..fabrics import Fabric
from .masks import NOTHING
from .words import Words, find_words, readable_height

# Artwork.remarks has these texts as they are here, so that others can look for them
UNREADABLE = "This picture couldn't be opened. Please save it again as PNG or JPG and add it once more."
EMPTY = "There is nothing to stitch in this picture: it is empty or has only one color."
ALL_BACKGROUND = "Everything here looked like background. Choose \"Keep the background\" to stitch the whole picture."
DETAILS_LOST = "{count} tiny details were left out, because thread is too thick for them."
WORDS_LEFT_OUT = ("The words were left out. They would be only {height} mm high, and nobody could read them. The words will be readable from "
                  "{width} mm wide on. Or type them with \"Add a name\".")
WORDS_UNREADABLE = ("The words are only {height} mm high, too small to be read in thread. They will be readable from {width} mm wide on. "
                    "Or type them with \"Add a name\".")
WORDS_THIN = "The words are {height} mm high and stitched with thin lines. They look better from {width} mm wide on, or typed with \"Add a name\"."
WHITE_IS_FABRIC = "White gaps between the parts of this picture stay open, so your fabric shows there."


def add(result: Artwork, text: str, **values: object) -> None:
    result.remarks.append(text)
    result.notes.append(text.format(**values))


def keep_words(first: Artwork, again: Artwork) -> None:
    """The words were left out, and what is left was converted once more.  It doesn't know them any more."""
    if WORDS_LEFT_OUT in first.remarks:
        again.notes[:] = [note for note in again.notes if not any(_is(note, text) for text in (WORDS_LEFT_OUT, WORDS_UNREADABLE, WORDS_THIN))]
        again.remarks[:] = [text for text in again.remarks if text not in (WORDS_LEFT_OUT, WORDS_UNREADABLE, WORDS_THIN)]
        again.notes += [note for note in first.notes if _is(note, WORDS_LEFT_OUT)]
        again.remarks.append(WORDS_LEFT_OUT)


def _is(note: str, text: str) -> bool:
    return note.startswith(text.split("{")[0])


def about_words(result: Artwork, words: List[Words], thin: np.ndarray, left_out: bool, fabric: Fabric, ppm: float) -> None:
    """thin: what is thinner than thread, because tiny letters have no color of their own.  left_out: the small ones were not stitched."""
    heights = [row.height for row in words + find_words(np.where(thin, 0, NOTHING), 1, ppm)]
    if not heights or min(heights) >= fabric.min_letter_height:
        return
    height, readable = min(heights), readable_height(fabric)
    good = fabric.min_letter_height if height >= readable else readable
    text = WORDS_THIN if height >= readable else WORDS_LEFT_OUT if left_out else WORDS_UNREADABLE
    add(result, text, height=f"{height:.0f}" if height >= 1.5 else "1", width=5 * int(np.ceil(result.width * good / height / 5)))


def about_nothing(result: Artwork, labels: np.ndarray, removed: bool) -> None:
    if not (labels != NOTHING).any():
        add(result, ALL_BACKGROUND if removed else EMPTY)
