# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Embroidery files, for example purchased designs."""

import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import List

import numpy as np
import pystitch

# pystitch counts in tenths of a millimeter
UNITS_PER_MM = 10.0


class DesignError(Exception):
    """This file can't be used.  The message is for the user."""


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


@dataclass
class Design:
    width: float
    height: float
    blocks: List[DesignBlock]


def readable_extensions() -> List[str]:
    skip = {"csv", "json", "edr", "col", "inf"}
    return sorted({extension.lower() for file_format in pystitch.supported_formats()
                   if "reader" in file_format and file_format.get("category") in ("embroidery", "stitch", "quilting")
                   for extension in file_format["extensions"]} - skip)


def load_design(path: str) -> Design:
    # the same file is read again for every preview
    return _load_design(path, os.stat(path).st_mtime_ns)


@lru_cache(maxsize=32)
def _load_design(path: str, _modified: int) -> Design:
    try:
        pattern = pystitch.read(path)
    except Exception as error:
        raise DesignError("This file is damaged or is not an embroidery design.") from error
    if pattern is None:
        raise DesignError("This is not an embroidery design this app can read.")

    blocks: List[DesignBlock] = []
    for stitches, thread in pattern.get_as_colorblocks():
        color = thread.hex_color().lower()[:7]
        block = DesignBlock(color, thread.description or "")
        points: List[List[float]] = []

        def finish_run(trim: bool) -> None:
            if len(points) > 1:
                block.runs.append(Run(np.array(points, dtype=float) / UNITS_PER_MM, trim))
            elif trim and block.runs:
                block.runs[-1].trim = True
            points.clear()

        for x, y, command in stitches:
            command &= pystitch.COMMAND_MASK
            if command == pystitch.STITCH:
                points.append([x, y])
            elif command == pystitch.TRIM:
                finish_run(True)
            elif command == pystitch.JUMP:
                finish_run(False)
            elif command == pystitch.STOP:
                finish_run(True)
                if block.runs:
                    block.stop = True
                    blocks.append(block)
                    block = DesignBlock(color, thread.description or "")
        finish_run(True)
        if block.runs:
            blocks.append(block)

    if not blocks:
        raise DesignError("There are no stitches in this file.")

    # Two blocks of the same color after another: the designer wants the machine to stop in between.
    for block, next_block in zip(blocks, blocks[1:]):
        if block.color == next_block.color:
            block.stop = True
    blocks[-1].stop = False

    everything = np.concatenate([run.points for block in blocks for run in block.runs])
    low, high = everything.min(axis=0), everything.max(axis=0)
    center = (low + high) / 2
    for block in blocks:
        for run in block.runs:
            run.points -= center
    width, height = high - low
    return Design(float(width), float(height), blocks)
