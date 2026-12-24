# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Find thread colors which are so similar that they can be stitched with the same spool.

Every digitizer picks slightly different values for the same red.  When designs from several sources are combined, this
leads to thread changes nobody needs.
"""

from collections import defaultdict
from typing import Dict, Hashable, Iterable, List, Set, Tuple

from colormath2.color_conversions import convert_color
from colormath2.color_diff import delta_e_cie2000
from colormath2.color_objects import LabColor, sRGBColor

RGB = Tuple[int, int, int]

# Color distances (CIEDE2000).  Below 5 most people need to see the threads side by side to tell them apart.
CLOSE_COLORS = 6.0
SIMILAR_COLORS = 12.0


def color_distance(color1: RGB, color2: RGB) -> float:
    """How different two colors look (CIEDE2000)."""
    lab1, lab2 = (convert_color(sRGBColor(*color, is_upscaled=True), LabColor) for color in (color1, color2))
    return float(delta_e_cie2000(lab1, lab2))


def shared_threads(uses: Iterable[Tuple[RGB, Hashable]], max_distance: float) -> Dict[RGB, RGB]:
    """Find out which threads can be replaced by a similar one.

    uses: the color and the design of every object

    Returns the colors which should be replaced and their replacement.  The thread which is used most stays.

    Two colors of the same design are never merged: a digitizer who uses two similar greens in a leaf wants to see both.
    """
    designs: Dict[RGB, Set[Hashable]] = defaultdict(set)
    counts: Dict[RGB, int] = defaultdict(int)
    for color, design in uses:
        designs[color].add(design)
        counts[color] += 1

    replacements: Dict[RGB, RGB] = {}
    designs_of_thread: Dict[RGB, Set[Hashable]] = {}
    threads: List[RGB] = []
    for color in sorted(counts, key=lambda color: (-counts[color], color)):
        candidates = [(color_distance(color, thread), thread) for thread in threads
                      if not designs_of_thread[thread] & designs[color]]
        distance, thread = min(candidates, default=(max_distance + 1, color))
        if distance <= max_distance:
            replacements[color] = thread
            designs_of_thread[thread] |= designs[color]
        else:
            threads.append(color)
            designs_of_thread[color] = set(designs[color])
    return replacements
