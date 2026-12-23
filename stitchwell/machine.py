# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""What the embroidery machine understands: its thread colors, its limits and the files it reads.

The machine shows one of 61 thread colors for each color block.  Three more entries of its table aren't threads: they mean
steps of an applique.  Pystitch uses them for oranges, creams and pinks, and a few of its colors are wrong, so the choice
is made here.

A PES file has two halves.  The first one is for software and knows the exact colors.  The second one, PEC, is what the machine
stitches and shows.  It is written here in the same way as Brother's own software does it (compared byte by byte with files of
PE-Design): the needle moves to a new place with "trim" within a color and with "jump" after a thread change, a stop is a change
to the same color.
"""

import re
import unicodedata
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from io import BytesIO
from typing import BinaryIO, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pystitch
from lib.stitch_plan import Stitch, StitchPlan
from lib.svg import PIXELS_PER_MM
from lib.threads.similar import color_distance
from pystitch import PesWriter
from pystitch.EmbThreadPec import get_thread_set
from pystitch.PecGraphics import get_blank

RGB = Tuple[int, int, int]

# Limits of the Brother PE900.  More than MAX_STITCHES may be refused, it is not clear from the manuals.
MAX_STITCHES = 50000
HARD_MAX_STITCHES = 200000
MAX_COLOR_BLOCKS = 63
# The hoop which is written into the file: designs for another hoop don't show up on some machines
HOOP_MM = (130, 180)
# The machine counts in tenths of a millimeter
UNITS_PER_MM = 10
# Longer stitches are split
MAX_STITCH_UNITS = 121
# Shorter stitches make knots, except where the thread is locked
MIN_STITCH_UNITS = 3
# So many stitches at both ends of a run hold the thread
LOCK_STITCHES = 6
ICON_SIZE = (48, 38)
# The machine slows down in curves and wide satin
AVERAGE_SPEED = 0.8
SECONDS_PER_TRIM = 8
# Millimeters of thread for each stitch (through the fabric and back) and for each millimeter of its length (the upper thread
# is pulled to the back).  With the usual stitches of 3 to 4 mm this gives 5 to 6 m and 2.3 m for 1000 stitches, like the
# tables of Coats, Madeira and Bernina.
TOP_THREAD = (0.8, 1.3)
BOBBIN_THREAD = (0.5, 0.5)
# what is cut off or hangs loose at both ends together
THREAD_END_MM = 100
# Brother's prewound bobbins for the PE900 have 100 yards
BOBBIN_M = 91.4
# how the machine gets to the next place: just move, or cut the thread before
JUMP, TRIM = 0x9000, 0xa000

# A color only gets another thread than the closest one if that looks nearly as much like it (CIEDE2000)
NEARLY_AS_CLOSE = 4.0

# https://github.com/frno7/libpes/wiki/PEC-thread-palette
CORRECTED: Dict[int, Tuple[RGB, str]] = {38: ((19, 74, 118), "Peacock Blue"), 42: ((254, 227, 197), "Linen")}
# What the machine shows for the steps of an applique instead of a thread
APPLIQUE_ENTRIES: Dict[int, str] = {62: "Applique material", 63: "Applique position", 64: "Applique"}
# In a plan the stitches of such a step have a tag with its entry
APPLIQUE_TAG = "applique:"
# the numbers on the spools of Brother's embroidery thread, from the first entry of the table to the last
SPOOL_NUMBERS = ("007 405 534 070 800 337 620 810 612 502 214 208 205 513 328 005 330 010 704 900 406 869 707 058 086 323 079 030 001 613 542 "
                 "019 126 812 348 339 509 415 817 399 517 307 085 808 804 607 843 807 333 519 107 209 017 507 614 515 124 206 420 202 027").split()


@dataclass(frozen=True)
class MachineThread:
    # index in the table of the machine
    index: int
    name: str
    rgb: RGB
    # on the spool of the same color from Brother
    number: str

    @property
    def color(self) -> str:
        return "#%02x%02x%02x" % self.rgb


@lru_cache(maxsize=1)
def machine_table() -> Dict[int, MachineThread]:
    """Everything the machine can show for a block: threads and the steps of an applique."""
    table = {}
    for index, thread in enumerate(get_thread_set()):
        if thread is not None:
            rgb = (thread.get_red(), thread.get_green(), thread.get_blue())
            rgb, name = CORRECTED.get(index, (rgb, APPLIQUE_ENTRIES.get(index, thread.description)))
            table[index] = MachineThread(index, name, rgb, "" if index in APPLIQUE_ENTRIES else SPOOL_NUMBERS[index - 1])
    return table


@lru_cache(maxsize=1)
def machine_threads() -> Tuple[MachineThread, ...]:
    return tuple(thread for index, thread in machine_table().items() if index not in APPLIQUE_ENTRIES)


def assign_machine_threads(colors: Sequence[RGB]) -> Dict[RGB, MachineThread]:
    """Find the best entry for each color.

    Different colors get different entries, so the steps can be told apart, but never a wrong name: two whites are both white.
    """
    unique = list(dict.fromkeys(colors))
    pairs = sorted(((color_distance(color, thread.rgb), order, thread.index, color, thread)
                    for order, color in enumerate(unique) for thread in machine_threads()), key=lambda pair: pair[:3])
    closest: Dict[RGB, Tuple[float, MachineThread]] = {}
    for distance, _order, _index, color, thread in pairs:
        closest.setdefault(color, (distance, thread))
    result: Dict[RGB, MachineThread] = {}
    used = set()
    for distance, _order, index, color, thread in pairs:
        if color not in result and index not in used and distance <= closest[color][0] + NEARLY_AS_CLOSE:
            result[color] = thread
            used.add(index)
    return {color: result.get(color, closest[color][1]) for color in unique}


@dataclass
class MachineRun:
    """Stitches without cutting the thread."""
    # (n, 2) whole tenths of a millimeter
    points: np.ndarray
    # what each stitch belongs to, "" if unknown
    owners: List[str]

    def pieces(self) -> Iterator[Tuple[str, np.ndarray]]:
        """The parts which belong to different owners.  Each one starts where the one before has ended."""
        start = 0
        for index in range(1, len(self.owners) + 1):
            if index == len(self.owners) or self.owners[index] != self.owners[start]:
                yield self.owners[start], self.points[max(start - 1, 0):index]
                start = index


@dataclass
class MachineBlock:
    """What is stitched until the machine stops for another thread, or for a step of an applique."""
    color: str
    runs: List[MachineRun] = field(default_factory=list)
    # the next block has the same thread
    stop: bool = False
    # the entry of this step of an applique, see APPLIQUE_ENTRIES.  0: stitched with a thread like everything else
    applique: int = 0

    @property
    def stitches(self) -> int:
        return sum(len(run.points) for run in self.runs)

    @property
    def trims(self) -> int:
        return max(len(self.runs) - 1, 0)

    def minutes(self, speed: float) -> float:
        """How long the machine works on this at so many stitches per minute."""
        return self.stitches / (speed * AVERAGE_SPEED) + self.trims * SECONDS_PER_TRIM / 60

    @cached_property
    def thread_lengths(self) -> Tuple[float, float]:
        """About how many meters of thread this needs from the spool and from the bobbin."""
        path = sum(float(np.hypot(*np.diff(run.points, axis=0).T).sum()) for run in self.runs) / UNITS_PER_MM
        top, bobbin = (self.stitches * per_stitch + path * per_mm for per_stitch, per_mm in (TOP_THREAD, BOBBIN_THREAD))
        return (top + len(self.runs) * THREAD_END_MM) / 1000, (bobbin + len(self.runs) * THREAD_END_MM) / 1000


def machine_blocks(plan: Optional[StitchPlan], tag: str = "") -> List[MachineBlock]:
    """Exactly what the machine does.  The preview, the checks and the file are all made of this.

    tag: stitches belong to what follows this text in one of their tags
    """
    def tagged(stitch: Stitch, start: str) -> str:
        return next((text[len(start):] for text in stitch.tags if text.startswith(start)), "")

    blocks: List[MachineBlock] = []
    for color_block in plan or []:
        color = color_block.color.to_hex_str().lower()
        blocks.append(MachineBlock(color))
        positions: List[Tuple[float, float]] = []
        owners: List[str] = []
        stopped_at: Optional[Tuple[float, float]] = None
        for stitch in color_block:
            if stitch.jump or stitch.trim or stitch.stop or stitch.color_change:
                # after a jump the first stitch is at the same place, so the jump itself isn't needed
                _finish_run(blocks[-1], positions, owners)
                stopped_at = (stitch.x, stitch.y) if stitch.stop else None
                if stitch.stop:
                    blocks[-1].stop = True
                    blocks.append(MachineBlock(color))
            else:
                if not positions:
                    blocks[-1].applique = int(tagged(stitch, APPLIQUE_TAG) or 0)
                    if stopped_at not in (None, (stitch.x, stitch.y)):
                        # it goes on where the needle is already, and the stitch plan leaves out the stitch at this place
                        positions.append(stopped_at)
                        owners.append(tagged(stitch, tag) if tag else "")
                positions.append((stitch.x, stitch.y))
                owners.append(tagged(stitch, tag) if tag else "")
        _finish_run(blocks[-1], positions, owners)
    blocks = [block for block in blocks if block.runs]
    for block, next_block in zip(blocks, blocks[1:] + [MachineBlock("")]):
        block.stop = block.stop and block.color == next_block.color
    return blocks


def _finish_run(block: MachineBlock, positions: List[Tuple[float, float]], owners: List[str]) -> None:
    if len(positions) > 1:
        run = MachineRun(np.round(np.array(positions) * (UNITS_PER_MM / PIXELS_PER_MM)).astype(int), _fill_gaps(owners))
        _split_long_stitches(_drop_tiny_stitches(run))
        block.runs.append(run)
    positions.clear()
    owners.clear()


def _fill_gaps(owners: List[str]) -> List[str]:
    """Stitches which lock the thread belong to what is next to them."""
    result = list(owners)
    for order in (range(1, len(result)), range(len(result) - 2, -1, -1)):
        for index in order:
            result[index] = result[index] or result[index - order.step]
    return result


def _drop_tiny_stitches(run: MachineRun) -> MachineRun:
    points = run.points
    count = len(points)
    if count > 2 * LOCK_STITCHES:
        steps = np.hypot(*np.diff(points, axis=0).T)
        if (steps[LOCK_STITCHES:-LOCK_STITCHES] < MIN_STITCH_UNITS).any():
            keep = list(range(LOCK_STITCHES + 1))
            for index in range(LOCK_STITCHES + 1, count):
                # the last stitches before the end lock the thread
                if index >= count - LOCK_STITCHES or np.hypot(*(points[index] - points[keep[-1]])) >= MIN_STITCH_UNITS:
                    keep.append(index)
            run.points = points[keep]
            run.owners = [run.owners[index] for index in keep]
    return run


def _split_long_stitches(run: MachineRun) -> None:
    lengths = np.hypot(*np.diff(run.points, axis=0).T)
    if not (lengths > MAX_STITCH_UNITS).any():
        return
    points, owners = [run.points[:1]], run.owners[:1]
    for start, end, length, owner in zip(run.points[:-1], run.points[1:], lengths, run.owners[1:]):
        parts = int(np.ceil(length / MAX_STITCH_UNITS))
        points.append(np.round(start + (end - start) * np.arange(1, parts + 1)[:, None] / parts).astype(int))
        owners += [owner] * parts
    run.points, run.owners = np.concatenate(points), owners


def bounds(blocks: Sequence[MachineBlock]) -> Tuple[int, int, int, int]:
    """left, top, right, bottom in tenths of a millimeter"""
    points = np.concatenate([run.points for block in blocks for run in block.runs])
    left, top = points.min(axis=0)
    right, bottom = points.max(axis=0)
    return int(left), int(top), int(right), int(bottom)


def turned(blocks: Sequence[MachineBlock]) -> List[MachineBlock]:
    """The same design turned by 90 degrees to the right."""
    return [replace(block, runs=[MachineRun(np.stack([-run.points[:, 1], run.points[:, 0]], axis=1), run.owners) for run in block.runs])
            for block in blocks]


def block_threads(blocks: Sequence[MachineBlock]) -> List[MachineThread]:
    """What the machine shows for each block."""
    assigned = assign_machine_threads([rgb(block.color) for block in blocks if not block.applique])
    return [machine_table()[block.applique] if block.applique else assigned[rgb(block.color)] for block in blocks]


# --------------------------------------------------------------------------------------------------------- the file

def write_pes(path: str, blocks: Sequence[MachineBlock], name: str = "") -> None:
    """Write a file for the machine.  Version 6 keeps the exact colors of the threads."""
    with open(path, "wb") as file:
        file.write(pes_bytes(blocks, name))


def pes_bytes(blocks: Sequence[MachineBlock], name: str = "") -> bytes:
    if not blocks:
        raise ValueError("There is nothing to stitch yet.")
    file = BytesIO()
    pattern = _pattern(blocks)
    name = name.strip()

    file.write(b"#PES0060" + bytes(4))
    header = BytesIO()
    PesWriter.write_pes_header_v6(pattern, header, pattern.threadlist, 1)
    # The strings of the header are empty here, so the hoop is always at the same place.
    empty_strings = 4
    hoop = empty_strings + 5 + 4
    content = bytearray(header.getvalue())
    content[hoop:hoop + 4] = HOOP_MM[0].to_bytes(2, "little") + HOOP_MM[1].to_bytes(2, "little")
    file.write(content[:empty_strings])
    PesWriter.write_pes_string_8(file, name.encode("ascii", "ignore").decode()[:60])
    file.write(content[empty_strings + 1:])
    file.write(b"\xff\xff\x00\x00")
    left, top, right, bottom = bounds(blocks)
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    colors = PesWriter.write_pes_blocks(file, pattern, pattern.threadlist, left - center_x, top - center_y, right - center_x, bottom - center_y,
                                        center_x, center_y)
    file.write(bytes(8))
    for index in range(len(colors)):
        file.write(index.to_bytes(4, "little") + bytes(4))

    pec_position = file.tell()
    indexes = _write_pec(file, blocks, name)
    PesWriter.write_pes_addendum(file, ([len(indexes) - 1] + indexes, [thread.color for thread in pattern.threadlist]))
    file.write(bytes(2))
    file.seek(8)
    file.write(pec_position.to_bytes(4, "little"))
    return file.getvalue()


def _pattern(blocks: Sequence[MachineBlock]) -> pystitch.EmbPattern:
    pattern = pystitch.EmbPattern()
    position = [0, 0]
    for index, (block, thread) in enumerate(zip(blocks, block_threads(blocks))):
        pattern.add_thread({"color": block.color, "name": thread.name, "catalog": str(thread.index), "brand": "Brother"})
        if index:
            pattern.add_stitch_absolute(pystitch.COLOR_CHANGE, *position)
        for run in block.runs:
            points = run.points.tolist()
            pattern.add_stitch_absolute(pystitch.JUMP, *points[0])
            for position in points:
                pattern.add_stitch_absolute(pystitch.STITCH, *position)
    pattern.add_stitch_absolute(pystitch.END, *position)
    return pattern


def _write_pec(file: BinaryIO, blocks: Sequence[MachineBlock], name: str) -> List[int]:
    indexes = [thread.index for thread in block_threads(blocks)]
    file.write(b"LA:" + file_name(name)[:16].ljust(16).encode() + b"\r" + b" " * 11 + b"\xff\xff\x00")
    file.write(bytes([ICON_SIZE[0] // 8, ICON_SIZE[1]]))
    file.write(b"    d \x00 \x00   " + bytes([len(indexes) - 1] + indexes))
    file.write(b" " * (463 - len(indexes)))

    left, top, right, bottom = bounds(blocks)
    stitches = _pec_stitches(blocks, left, top)
    file.write(bytes(2) + (len(stitches) + 16).to_bytes(3, "little") + b"\x31\xff\xf0")
    for value in (right - left, bottom - top, 0x1e0, 0x1b0):
        file.write(value.to_bytes(2, "little"))
    file.write(stitches)
    file.write(_icons(blocks))
    return indexes


def _icons(blocks: Sequence[MachineBlock]) -> bytes:
    """The small black and white pictures: outlines of the whole design first, then the stitches of each thread."""
    left, top, right, bottom = bounds(blocks)
    frame = np.unpackbits(np.array(get_blank(), dtype=np.uint8).reshape(ICON_SIZE[1], -1), axis=1, bitorder="little")
    scale = min((size - 10) / max(length, 1) for size, length in zip(ICON_SIZE, (right - left, bottom - top)))
    offset = np.array(ICON_SIZE) / 2 - np.array([left + right, top + bottom]) * scale / 2
    everything = np.zeros_like(frame)
    icons = []
    for block in blocks:
        icon = np.zeros_like(frame)
        lines = [np.floor(run.points * scale + offset).astype(np.int32).reshape(-1, 1, 2) for run in block.runs]
        cv2.polylines(icon, lines, False, 1)
        inside = cv2.erode(icon, np.ones((3, 3), np.uint8))
        everything = np.where(icon, 1 - inside, everything)
        icons.append(icon)
    return b"".join(np.packbits(icon | frame, axis=1, bitorder="little").tobytes() for icon in [everything] + icons)


def _pec_stitches(blocks: Sequence[MachineBlock], left: int, top: int) -> bytes:
    result = bytearray()
    position = np.array([left, top])
    for number, block in enumerate(blocks):
        if number:
            result += bytes([0xfe, 0xb0, 2 if number % 2 else 1])
        for index, run in enumerate(block.runs):
            for value in run.points[0] - position:
                value = int(value) & 0xfff | (TRIM if index else JUMP)
                result += bytes([value >> 8, value & 0xff])
            # the needle goes down where the jump has ended
            result += b"\x00\x00"
            for step in np.diff(run.points, axis=0).tolist():
                for value in step:
                    if -64 < value < 63:
                        result.append(value & 0x7f)
                    else:
                        value = value & 0xfff | 0x8000
                        result += bytes([value >> 8, value & 0xff])
            position = run.points[-1]
    result.append(0xff)
    return bytes(result)


def rgb(color: str) -> RGB:
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)


def file_name(name: str) -> str:
    """Machines only show simple names: letters, digits, hyphens and underscores."""
    plain = unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode()
    plain = re.sub(r"['’`\"]", "", plain)
    plain = re.sub(r"[^A-Za-z0-9_]+", "-", plain).strip("-_")
    return plain[:24].rstrip("-_") or "Design"
