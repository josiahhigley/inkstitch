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

from .machine import RGB, MachineBlock, MachineThread, block_threads, rgb

# Up to this distance between a color and the thread of the machine (CIEDE2000) the spool from Brother is right for it
RIGHT_SPOOL = 7.0
# With more than the first one something brown isn't red any more, with more than the second one a light blue is no blue
OTHER_COLOR, OTHER_THREAD = 10.0, 14.0
# In something darker than this nobody sees whether it is brown or gray (0...255)
NEARLY_BLACK = 50
# Words everybody uses, and what they look like.  Each group has the words which can mean the same thread: nobody argues about pink and peach.
FAMILIES: List[Dict[str, str]] = [
    {"white": "#f6f6f4 #ececec", "light gray": "#c4c4c4 #d2ccc8", "gray": "#8a8a8a #9aa4a6", "dark gray": "#4a4a4a #565060 #504450 #302c34",
     "black": "#141414"},
    {"beige": "#dcc8a4 #f0e2c4", "light brown": "#b48a62 #c89070", "brown": "#84583a #96644c #8c6458", "dark brown": "#42291a #5a3a3c",
     "gray brown": "#8a7868", "reddish brown": "#96482e #a4604c #6c3c38"},
    {"red": "#d02028 #ff3018", "dark red": "#7c141c #a00808 #8c2440"},
    {"pink": "#f080a4 #ff4c90", "light pink": "#f6ccd4", "dusty pink": "#c08c94", "peach": "#f4c0a0 #e8b49a", "dark pink": "#c8186a #b84c6c"},
    {"orange": "#f08224 #d85c08 #f87850"},
    {"yellow": "#f4d820 #ffc030", "light yellow": "#f6eea4", "mustard yellow": "#b89a28 #dca010"},
    {"olive green": "#6c7030 #a4a468", "light green": "#a0d484 #c8f0dc", "green": "#2e9a40 #30e030", "dark green": "#1c4a2a",
     "gray green": "#8c9c84 #58706a"},
    {"turquoise": "#30b0ac #00e0e0 #0c7c8c"},
    {"light blue": "#a4cce8 #60c0f0", "blue": "#2a68c4 #1890e0 #3050f0 #6090f0 #1058a8 #4c68a0 #0808f0",
     "dark blue": "#1c2c5c #101880 #204870 #1010b8", "gray blue": "#74889c #54788c #70789c"},
    {"light purple": "#c4a8dc #d8cce4 #b080f8 #b0b0d8", "purple": "#7c3c9c #9040d0 #6c64b0 #5428a0", "dark purple": "#44205c #38186c"},
]
GRAYS, BROWNS = 0, 1


@dataclass(frozen=True)
class ThreadWords:
    # "brown" if the machine calls this thread something else, or ""
    looks: str
    # "the lighter one of two" if another thread has the same name, or ""
    shade: str
    # on the spool from Brother, or "" if that has another color
    number: str


@lru_cache(maxsize=1)
def _samples() -> List[tuple[int, str, RGB]]:
    return [(number, word, rgb(color)) for number, family in enumerate(FAMILIES) for word, colors in family.items() for color in colors.split()]


@lru_cache(maxsize=500)
def _family_and_word(color: RGB) -> tuple[int, str]:
    return min(_samples(), key=lambda sample: color_distance(color, sample[2]))[:2]


def color_word(color: RGB) -> str:
    return _family_and_word(color)[1]


def _means_another_color(color: RGB, thread: MachineThread) -> bool:
    (family, word), (family_there, word_there) = _family_and_word(color), _family_and_word(thread.rgb)
    distance = color_distance(color, thread.rgb)
    looks_the_same = {family, family_there} == {GRAYS, BROWNS} and max(_brightness(color), _brightness(thread.rgb)) < NEARLY_BLACK
    if family != family_there and distance > OTHER_COLOR and not looks_the_same or word != word_there and distance > OTHER_THREAD:
        return True
    # for Brother "Reddish Brown" is orange, "Russet Brown" olive green and "Cream Brown" light yellow
    return "Brown" in thread.name and all("brown" not in FAMILIES[number] for number in (family, family_there))


def thread_words(blocks: Sequence[MachineBlock]) -> List[ThreadWords]:
    """For every block what somebody has to know besides the name."""
    threads = {rgb(block.color): thread for block, thread in zip(blocks, block_threads(blocks)) if not block.applique}
    looks = {color: color_word(color) if _means_another_color(color, thread) else "" for color, thread in threads.items()}
    shades: Dict[RGB, str] = {}
    numbers: Dict[RGB, str] = {}
    # what she reads must not be the same for two threads
    names: Dict[str, List[RGB]] = {}
    for color, thread in threads.items():
        names.setdefault(looks[color] or thread.name.lower(), []).append(color)
    for same in names.values():
        if len(same) > 1:
            shades.update(zip(sorted(same, key=_brightness), _shades(len(same))))
    # and one spool can't be two threads
    for color, thread in sorted(threads.items(), key=lambda entry: color_distance(entry[0], entry[1].rgb)):
        if color_distance(color, thread.rgb) <= RIGHT_SPOOL and thread.number not in numbers.values():
            numbers[color] = thread.number
    return [ThreadWords("", "", "") if block.applique else ThreadWords(looks[color], shades.get(color, ""), numbers.get(color, ""))
            for block in blocks for color in [rgb(block.color)]]


def _brightness(color: RGB) -> float:
    return color[0] * 0.3 + color[1] * 0.59 + color[2] * 0.11


def _shades(count: int) -> List[str]:
    """For threads with the same name, from dark to light."""
    if count == 2:
        return ["the darker one of two", "the lighter one of two"]
    between = ["the one in the middle"] if count == 3 else [f"number {number} of {count} from dark to light" for number in range(2, count)]
    return [f"the darkest of {count}", *between, f"the lightest of {count}"]
