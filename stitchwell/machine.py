# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""What the embroidery machine understands: its thread colors, its limits and the files it reads.

The machine shows one of 61 thread colors for each color block.  Three more entries of its table aren't threads: they mean
steps of an applique.  Pystitch uses them for oranges, creams and pinks, and a few of its colors are wrong, so the choice
is made here.
"""

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock
from typing import Dict, List, Sequence, Tuple

import pystitch
from lib.output import write_embroidery_file
from lib.stitch_plan import StitchPlan
from lib.threads.similar import color_distance
from pystitch import PecWriter
from pystitch.EmbThreadPec import get_thread_set

RGB = Tuple[int, int, int]

# Limits of the Brother PE900.  More than MAX_STITCHES may be refused, it is not clear from the manuals.
MAX_STITCHES = 50000
HARD_MAX_STITCHES = 200000
MAX_COLOR_BLOCKS = 63

# https://github.com/frno7/libpes/wiki/PEC-thread-palette
CORRECTED: Dict[int, Tuple[RGB, str]] = {38: ((19, 74, 118), "Peacock Blue"), 42: ((254, 227, 197), "Linen")}
APPLIQUE_ENTRIES = (62, 63, 64)


@dataclass(frozen=True)
class MachineThread:
    # index in the table of the machine
    index: int
    name: str
    rgb: RGB

    @property
    def color(self) -> str:
        return "#%02x%02x%02x" % self.rgb


@lru_cache(maxsize=1)
def machine_threads() -> Tuple[MachineThread, ...]:
    threads = []
    for index, thread in enumerate(get_thread_set()):
        if thread is None or index in APPLIQUE_ENTRIES:
            continue
        rgb = (thread.get_red(), thread.get_green(), thread.get_blue())
        name = thread.description
        if index in CORRECTED:
            rgb, name = CORRECTED[index]
        threads.append(MachineThread(index, name, rgb))
    return tuple(threads)


def assign_machine_threads(colors: Sequence[RGB]) -> Dict[RGB, MachineThread]:
    """Find the best entry for each color.  Different colors get different entries, so the steps can be told apart."""
    unique = list(dict.fromkeys(colors))
    pairs = sorted(((color_distance(color, thread.rgb), order, thread.index, color, thread)
                    for order, color in enumerate(unique) for thread in machine_threads()), key=lambda pair: pair[:3])
    result: Dict[RGB, MachineThread] = {}
    used = set()
    for _distance, _order, index, color, thread in pairs:
        if color not in result and index not in used:
            result[color] = thread
            used.add(index)
    for _distance, _order, _index, color, thread in pairs:
        # more colors than the machine has threads
        result.setdefault(color, thread)
    return result


def _pec_indexes(_palette: Sequence[object], threads: Sequence[pystitch.EmbThread]) -> List[int]:
    colors = [(thread.get_red(), thread.get_green(), thread.get_blue()) for thread in threads]
    assigned = assign_machine_threads(colors)
    return [assigned[color].index for color in colors]


_write_lock = Lock()


def write_pes(path: str, plan: StitchPlan, svg, name: str = "") -> None:
    # Version 6 keeps the exact colors of the threads.  The machine reads the part which all versions have in common.
    with _write_lock:
        original = PecWriter.build_unique_palette
        PecWriter.build_unique_palette = _pec_indexes
        try:
            write_embroidery_file(path, plan, svg, {"version": 6})
        finally:
            PecWriter.build_unique_palette = original


def file_name(name: str) -> str:
    """Machines only show simple names: letters, digits, hyphens and underscores."""
    plain = unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode()
    plain = re.sub(r"['’`\"]", "", plain)
    plain = re.sub(r"[^A-Za-z0-9_]+", "-", plain).strip("-_")
    return plain[:24].rstrip("-_") or "Design"
