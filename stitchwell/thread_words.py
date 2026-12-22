# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""What to say about a thread when the name on the machine isn't enough.

The machine knows 61 threads.  It calls brown skin "Amber Red", and two grays can both be "Dark Gray".  Whoever only reads the names
puts the wrong thread on the needle.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Sequence

from lib.threads.similar import color_distance

from .machine import RGB, MachineBlock, block_threads, rgb

# With more than this between a color and the thread of the machine (CIEDE2000) nobody would buy that thread for it
OTHER_THREAD = 14.0
# words everybody uses, and what they look like
WORDS = {
    "white": "#f6f6f4", "light gray": "#c4c4c4", "gray": "#8a8a8a", "dark gray": "#4a4a4a", "black": "#141414",
    "beige": "#dcc8a4", "light brown": "#b48a62", "brown": "#84583a", "dark brown": "#42291a", "gray brown": "#8a7868", "reddish brown": "#96482e",
    "red": "#d02028", "dark red": "#7c141c", "pink": "#f080a4", "light pink": "#f6ccd4", "dusty pink": "#c08c94", "peach": "#f4c0a0",
    "orange": "#f08224", "yellow": "#f4d820", "light yellow": "#f6eea4", "mustard yellow": "#b89a28",
    "olive green": "#6c7030", "light green": "#a0d484", "green": "#2e9a40", "dark green": "#1c4a2a", "gray green": "#8c9c84",
    "turquoise": "#30b0ac", "light blue": "#a4cce8", "blue": "#2a68c4", "dark blue": "#1c2c5c", "gray blue": "#74889c",
    "light purple": "#c4a8dc", "purple": "#7c3c9c", "dark purple": "#44205c",
}


@dataclass(frozen=True)
class ThreadWords:
    # "brown" if the machine calls this thread something else, or ""
    looks: str
    # "lighter" or "darker" than the thread before it which has the same name, or ""
    shade: str
    # on the spool from Brother, or "" if that has another color
    number: str


@lru_cache(maxsize=500)
def color_word(color: RGB) -> str:
    return min(WORDS, key=lambda word: color_distance(color, rgb(WORDS[word])))


def thread_words(blocks: Sequence[MachineBlock]) -> List[ThreadWords]:
    """For every block what somebody has to know besides the name."""
    result = []
    first_with_name: Dict[str, str] = {}
    for block, thread in zip(blocks, block_threads(blocks)):
        color = rgb(block.color)
        if block.applique:
            result.append(ThreadWords("", "", ""))
            continue
        is_other = color_distance(color, thread.rgb) > OTHER_THREAD
        word = color_word(color)
        looks = word if is_other and word != color_word(thread.rgb) else ""
        first = first_with_name.setdefault(thread.name, block.color)
        shade = "" if looks or first == block.color else "lighter" if sum(color) > sum(rgb(first)) else "darker"
        result.append(ThreadWords(looks, shade, "" if is_other or shade else thread.number))
    return result
