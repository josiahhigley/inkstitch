# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Embroidery files, for example purchased designs."""

import os
import struct
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from io import BytesIO
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pystitch
import shapely
from lib.threads.similar import color_distance
from pystitch import PesReader
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from .machine import APPLIQUE_ENTRIES, RGB, machine_table, machine_threads

# pystitch counts in tenths of a millimeter
UNITS_PER_MM = 10.0
# Machines like those which use DST files can't make longer stitches than 12.1 mm.  Their files move the needle in between.
LONG_STITCH_UNITS = 160
# Otherwise what has been read isn't a design
MIN_SIZE_MM, MAX_SIZE_MM = 0.5, 1500

# The line which shows where a piece of fabric goes is at least so long from one end to the other.  The stitches which hold the
# fabric or cover its edge go along this line: they come back so close to it, and stay so close to it.
MIN_PLACEMENT_LINE_MM = 15
SAME_LINE_MM = 2.0
ALONG_LINE_MM = 4.0
FOLLOWED = 0.95
# more pieces of fabric than anybody lays down in one step
MAX_PLACEMENT_LINES = 60

# How exact stitches are drawn to find out what they cover, and to find lines which follow each other.  Designs which are too large
# for any machine don't need more than so many pixels.
PIXEL_MM, COARSE_PIXEL_MM, MAX_PIXELS = 0.1, 0.25, 2500
# the space between two rows of a fill is covered too
COVERED_MM = 0.4

# These are read by pystitch, but nobody embroiders with them
OTHER_FILES = {"csv", "json", "edr", "col", "inf", "gcode", "g-code", "ngc", "nc", ".g", "plt", "iqp", "qcc"}

# Colors for files without colors: different from each other, in this order.  Indexes of the threads of the machine.
DISTINCT_COLORS = (5, 59, 58, 56, 30, 33, 32, 25, 20, 26, 10, 3, 27, 39, 45, 24, 13, 51, 31, 1)


class DesignError(Exception):
    """This file can't be used.  The message is for the user."""


class StitchMap:
    """Knows for every place how far it is to the closest stitch.

    buffer() and union_all() of shapely need minutes and gigabytes for a design with many stitches on top of each other.
    """

    def __init__(self, runs: Sequence[np.ndarray], margin: float, pixel: float = PIXEL_MM):
        """margin: distances are known so far (mm) from the stitches"""
        low = np.min([points.min(axis=0) for points in runs], axis=0) - margin
        size = np.max([points.max(axis=0) for points in runs], axis=0) + margin - low
        self.pixel = max(pixel, float(size.max()) / MAX_PIXELS)
        self.origin = low - self.pixel
        columns, rows = np.ceil(size / self.pixel).astype(int) + 3
        image = np.ones((rows, columns), dtype=np.uint8)
        # cv2 takes sixteenths of a pixel
        lines = [np.round((points - self.origin) / self.pixel * 16).astype(np.int32) for points in runs]
        cv2.polylines(image, lines, False, 0, 1, cv2.LINE_8, 4)
        self._distances = cv2.distanceTransform(image, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * self.pixel

    def distances(self, points: np.ndarray) -> np.ndarray:
        """How far these points are from the closest stitch.  Far away: infinite"""
        x, y = np.round((points - self.origin) / self.pixel).astype(int).T
        rows, columns = self._distances.shape
        inside = (x >= 0) & (y >= 0) & (x < columns) & (y < rows)
        return np.where(inside, self._distances[np.where(inside, y, 0), np.where(inside, x, 0)], np.inf)

    def covered(self, distance: float) -> np.ndarray:
        """An image with 1 where a stitch is so close."""
        return (self._distances <= distance).astype(np.uint8)

    def area(self, distance: float) -> BaseGeometry:
        """The shape of everything which is so close to a stitch."""
        # the outlines go through the middle of the outermost pixels
        contours, tree = cv2.findContours(self.covered(distance + self.pixel / 2), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        rings = [cv2.approxPolyDP(contour, 0.5, True)[:, 0] * self.pixel + self.origin for contour in contours]
        parents = [int(parent) for _next, _previous, _child, parent in tree[0]]
        holes: Dict[int, List[np.ndarray]] = defaultdict(list)
        for ring, parent in zip(rings, parents):
            if len(ring) > 2:
                holes[parent].append(ring)
        polygons = [Polygon(ring, holes[index]) for index, (ring, parent) in enumerate(zip(rings, parents)) if parent < 0 and len(ring) > 2]
        return shapely.make_valid(MultiPolygon(polygons), method="structure", keep_collapsed=False)


@dataclass
class Run:
    """Stitches without a jump."""
    # (n, 2) array in mm, relative to the center of the design
    points: np.ndarray
    # cut the thread after this run
    trim: bool = False


@dataclass
class DesignBlock:
    """Everything between two thread changes."""
    color: str
    name: str = ""
    runs: List[Run] = field(default_factory=list)
    # The machine has to stop here although the thread stays the same.  Applique designs do this.
    stop: bool = False
    # what the machine shows for this step of an applique instead of a thread, see APPLIQUE_ENTRIES
    applique: int = 0

    @cached_property
    def area(self) -> BaseGeometry:
        """What the stitches cover, in mm relative to the center of the design"""
        return StitchMap([run.points for run in self.runs], COVERED_MM).area(COVERED_MM)


@dataclass
class Design:
    width: float
    height: float
    blocks: List[DesignBlock]
    # False: the file has no colors and these have been invented
    has_colors: bool = True
    # Between the steps a piece of fabric is laid down or cut.  This only works in the original order and with all stops.
    applique: bool = False

    @property
    def stitches(self) -> int:
        return sum(len(run.points) for block in self.blocks for run in block.runs)

    @property
    def colors(self) -> List[str]:
        return list(dict.fromkeys(block.color for block in self.blocks))


def readable_extensions() -> List[str]:
    extensions = set()
    for file_format in pystitch.supported_formats():
        if "reader" in file_format and file_format.get("category") in ("embroidery", "stitch"):
            names = file_format["extensions"]
            extensions |= {names} if isinstance(names, str) else set(names)
    return sorted({extension.lower() for extension in extensions} - OTHER_FILES)


def load_design(path: str) -> Design:
    # the same file is read again for every preview
    return _load_design(path, os.stat(path).st_mtime_ns)


@lru_cache(maxsize=32)
def _load_design(path: str, _modified: int) -> Design:
    with open(path, "rb") as file:
        content = file.read()
    is_pes = content[:4] in (b"#PES", b"#PEC")
    if is_pes and _pec_colors(content) == []:
        raise DesignError("There are no stitches in this file.")
    pattern = _read_pattern(path, content if is_pes else None)
    reader = _StepReader(count_stops=is_pes)
    reader.read(pattern.stitches)
    if not reader.steps:
        raise DesignError("There are no stitches in this file.")

    threads = _pes_threads(content) if is_pes else [(thread.hex_color().lower()[:7], thread.description or "") for thread in pattern.threadlist]
    count = max(number for number, _block in reader.steps) + 1
    has_colors = count <= len(threads)
    if not has_colors:
        threads = _distinct_threads(count, threads)
    blocks = []
    for number, block in reader.steps:
        block.color, block.name = threads[number]
        blocks.append(block)
    # Two blocks of the same color after another: the designer wants the machine to stop in between.
    for block, next_block in zip(blocks, blocks[1:]):
        block.stop = block.color == next_block.color
    design = _centered(blocks, has_colors)
    design.applique = any(block.stop for block in blocks) or _has_placement_line(blocks)
    if design.applique and is_pes and has_colors:
        _find_applique_steps(reader.steps, _pec_colors(content) or [])
    return design


def _read_pattern(path: str, pes: Optional[bytes]) -> pystitch.EmbPattern:
    try:
        # the extension of the file can be wrong
        pattern = pystitch.read(path) if pes is None else pystitch.read_pes(BytesIO(pes))
    except Exception as error:
        raise DesignError("This file is damaged or is not an embroidery design.") from error
    if pattern is None:
        raise DesignError("This is not an embroidery design this app can read.")
    return pattern


def _centered(blocks: List[DesignBlock], has_colors: bool) -> Design:
    everything = np.concatenate([run.points for block in blocks for run in block.runs])
    low, high = everything.min(axis=0), everything.max(axis=0)
    width, height = high - low
    if not np.isfinite(everything).all() or not MIN_SIZE_MM < max(width, height) < MAX_SIZE_MM:
        raise DesignError("This file is damaged or is not an embroidery design.")
    for block in blocks:
        for run in block.runs:
            run.points -= (low + high) / 2
    return Design(float(width), float(height), blocks, has_colors)


# ---------------------------------------------------------------------------------------------------------- applique

def _has_placement_line(blocks: Sequence[DesignBlock]) -> bool:
    """An applique starts with a line which shows where the piece of fabric goes.  A later step follows the same line to hold it.

    Most designers give each step its own color, so the machine stops.
    """
    # the same line is compared with every later step
    is_thin = lru_cache(maxsize=None)(_is_thin)
    lines: List[LineString] = []
    for block, later_block in zip(blocks, blocks[1:]):
        lines += [line for line in (LineString(run.points) for run in block.runs) if _can_be_thin(line)]
        if not lines:
            continue
        points, owners = shapely.get_coordinates(lines, return_index=True)
        near = StitchMap([run.points for run in later_block.runs], SAME_LINE_MM, COARSE_PIXEL_MM).distances(points) <= SAME_LINE_MM
        followed = np.flatnonzero(np.bincount(owners, near) > FOLLOWED * np.bincount(owners))
        longest = sorted((lines[index] for index in followed), key=_size, reverse=True)[:MAX_PLACEMENT_LINES]
        if any(is_thin(line) and _follows(later_block, line) for line in longest):
            return True
    return False


def _follows(block: DesignBlock, line: LineString) -> bool:
    """Whether stitches go along the whole line.  An area which covers the line doesn't follow it."""
    points = shapely.get_coordinates(line)
    low, high = points.min(axis=0) - ALONG_LINE_MM, points.max(axis=0) + ALONG_LINE_MM
    runs = [run.points for run in block.runs if (run.points.min(axis=0) >= low).all() and (run.points.max(axis=0) <= high).all()]
    if not runs:
        return False
    around = StitchMap([points], ALONG_LINE_MM, COARSE_PIXEL_MM)
    along = [run for run in runs if (around.distances(_with_middles(run)) <= ALONG_LINE_MM).all()]
    return bool(along) and bool(np.mean(StitchMap(along, SAME_LINE_MM, COARSE_PIXEL_MM).distances(points) <= SAME_LINE_MM) > FOLLOWED)


def _with_middles(points: np.ndarray) -> np.ndarray:
    """Long stitches can leave a line although they start and end there."""
    steps = np.diff(points, axis=0)
    return np.concatenate([points] + [points[:-1] + steps * part / 4 for part in (1, 2, 3)])


def _size(line: LineString) -> float:
    left, top, right, bottom = line.bounds
    return max(right - left, bottom - top)


def _can_be_thin(line: LineString) -> bool:
    """Most areas have so many stitches that they don't need a closer look."""
    return _size(line) >= MIN_PLACEMENT_LINE_MM and line.length <= 40 * _size(line)


def _is_thin(line: LineString) -> bool:
    """Only a line, no satin and no area."""
    if not _can_be_thin(line):
        return False
    stitches = StitchMap([shapely.get_coordinates(line)], 1.0)
    covered = stitches.covered(0.5)
    inside = cv2.distanceTransform(covered, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * stitches.pixel > 0.8
    return bool(np.count_nonzero(inside) < 0.05 * np.count_nonzero(covered))


def _find_applique_steps(steps: Sequence[Tuple[int, DesignBlock]], indexes: Sequence[int]) -> None:
    """Other software uses the entries of Brother's applique steps for orange, cream and pink areas.  Real ones start with lines."""
    marked = [(indexes[number], block) for number, block in steps if indexes[number] in APPLIQUE_ENTRIES]
    lines = [run for index, block in marked if APPLIQUE_ENTRIES[index] != "Applique" for run in block.runs]
    if lines and len(lines) <= MAX_PLACEMENT_LINES and all(_is_thin(LineString(run.points)) for run in lines):
        for index, block in marked:
            block.applique = index


class _StepReader:
    """Splits the commands of a file into blocks."""

    CHANGES = (pystitch.COLOR_CHANGE, pystitch.COLOR_BREAK, pystitch.NEEDLE_SET)

    def __init__(self, count_stops: bool):
        # a stop has its own entry in the list of threads
        self.count_stops = count_stops
        # the blocks and the number of their thread
        self.steps: List[Tuple[int, DesignBlock]] = []
        self.number = 0
        self.block = DesignBlock("")
        self.points: List[Tuple[float, float]] = []
        self.jumps = 0

    def read(self, stitches: Sequence[Tuple[float, float, int]]) -> None:
        position = (0.0, 0.0)
        for index, (x, y, command) in enumerate(stitches):
            command &= pystitch.COMMAND_MASK
            if command == pystitch.STITCH:
                if self.jumps and self.points and not _is_long_stitch(self.points[-1], position, (x, y), self.jumps):
                    self.finish_run(False)
                self.points.append((x, y))
                self.jumps = 0
            elif command == pystitch.JUMP:
                self.jumps += 1
            elif command == pystitch.TRIM:
                self.finish_run(True)
            elif command == pystitch.STOP or command in self.CHANGES:
                # choosing the first needle isn't a change
                self.finish_block(next_thread=self.count_stops if command == pystitch.STOP else index > 0 or command != pystitch.NEEDLE_SET)
            elif command == pystitch.END:
                break
            position = (x, y)
        self.finish_block(next_thread=False)

    def finish_run(self, trim: bool) -> None:
        if len(self.points) > 1:
            self.block.runs.append(Run(np.array(self.points, dtype=float) / UNITS_PER_MM, trim))
        elif trim and self.block.runs:
            self.block.runs[-1].trim = True
        self.points.clear()

    def finish_block(self, next_thread: bool) -> None:
        self.finish_run(True)
        if self.block.runs:
            self.steps.append((self.number, self.block))
        self.block = DesignBlock("")
        self.number += next_thread


def _is_long_stitch(start: Tuple[float, float], last_jump: Tuple[float, float], end: Tuple[float, float], jumps: int) -> bool:
    """A long stitch is written as jumps with a stitch at the end, all of the same length.  To go somewhere else, the needle jumps
    all the way."""
    length = np.hypot(end[0] - start[0], end[1] - start[1])
    step = np.hypot(end[0] - last_jump[0], end[1] - last_jump[1])
    return bool(length <= LONG_STITCH_UNITS and step >= 0.6 * length / (jumps + 1))


# ------------------------------------------------------------------------------------------------------------ colors

def _distinct_threads(count: int, used: Sequence[Tuple[str, str]] = ()) -> List[Tuple[str, str]]:
    """Every step gets its own color, so none of them are stitched with the same thread by accident."""
    threads = {thread.index: thread for thread in machine_threads()}
    order = [index for index in DISTINCT_COLORS] + [index for index in sorted(threads) if index not in DISTINCT_COLORS]
    colors = [(threads[index].color, threads[index].name) for index in order]
    colors = list(used) + [color for color in colors if color[0] not in {color for color, _name in used}]
    while len(colors) < count:
        value = (len(colors) * 0x35a7c1) & 0xffffff
        colors.append((f"#{value:06x}", ""))
    return colors[:count]


def _pec_position(content: bytes) -> int:
    return 8 if content[:4] == b"#PEC" else struct.unpack_from("<I", content, 8)[0]


def _pec_colors(content: bytes) -> Optional[List[int]]:
    """The colors for the machine: one for each step.  None if the file is too short."""
    try:
        start = _pec_position(content) + 48
        # one less than the number of colors, 255 means that there are none
        count = (content[start] + 1) % 256
    except (IndexError, struct.error):
        return None
    colors = content[start + 1:start + 1 + count]
    return list(colors) if len(colors) == count else None


def _pes_threads(content: bytes) -> List[Tuple[str, str]]:
    """The color for each step.

    Newer files have a list of exact colors.  It either has one entry for each step, or one for each different thread in any order,
    even with threads which aren't used.  The colors for the machine tell which one is meant.
    """
    indexes = _pec_colors(content) or []
    table = machine_table()
    threads = [table.get(index % (len(table) + 1)) for index in indexes]
    pec = [(thread.rgb, thread.name) if thread else ((0, 0, 0), "Unknown") for thread in threads]
    chart = _pes_chart(content)
    colors = pec
    if chart and pec:
        # most colors are used several times
        distance = lru_cache(maxsize=None)(color_distance)
        distances = np.array([[distance(rgb, exact) for exact, _name in chart] for rgb, _name in pec])
        matched = _match_threads(indexes, distances)
        cost = distances[range(len(pec)), matched]
        if len(chart) >= len(pec) and np.trace(distances) / len(pec) <= cost.mean() + 8:
            matched, cost = list(range(len(pec))), np.diagonal(distances)
        # if nothing is similar it isn't really a list of colors
        if cost.min() <= 30:
            colors = [(chart[number][0], chart[number][1] or name) for number, (_rgb, name) in zip(matched, pec)]
    return [("#%02x%02x%02x" % rgb, name) for rgb, name in colors]


def _match_threads(indexes: Sequence[int], distances: np.ndarray) -> List[int]:
    """The best entry of the list for each step.  Different colors of the machine get different entries as long as there are any."""
    order = [divmod(int(position), distances.shape[1]) for position in np.argsort(distances, axis=None, kind="stable")]
    matches: Dict[int, int] = {}
    for step, number in order:
        if indexes[step] not in matches and number not in matches.values():
            matches[indexes[step]] = number
    for step, number in order:
        matches.setdefault(indexes[step], number)
    return [matches[index] for index in indexes]


def _pes_chart(content: bytes) -> List[Tuple[RGB, str]]:
    # "0060" is version 6, newer versions than 10 may look the same
    version = min(int(content[4:7]), 10) if content[:4] == b"#PES" and content[4:7].isdigit() else 0
    reader = getattr(PesReader, f"read_pes_header_version_{version}", None)
    if reader is None or version < 5:
        return []
    file = BytesIO(content)
    file.seek(12)
    threads: List[pystitch.EmbThread] = []
    try:
        reader(file, pystitch.EmbPattern(), threads)
    except Exception:
        # the header of files which are written by other software isn't always complete
        return []
    # Brother's names are only numbers
    return [((thread.get_red(), thread.get_green(), thread.get_blue()),
             "" if (thread.description or "").isdigit() else thread.description or "") for thread in threads if thread.color is not None]
