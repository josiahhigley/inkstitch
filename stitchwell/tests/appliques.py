# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Designs like those which are sold as appliques, for tests."""

import tempfile
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pystitch


def circle(radius: float, x: float = 0.0, y: float = 0.0, stitch: float = 2.5) -> np.ndarray:
    angles = np.linspace(0, 2 * np.pi, max(8, round(2 * np.pi * radius / stitch)))
    return np.stack([x + radius * np.cos(angles), y + radius * np.sin(angles)], axis=1)


def satin_circle(radius: float, x: float = 0.0, y: float = 0.0, width: float = 3.0) -> np.ndarray:
    center = np.array([x, y])
    points = circle(radius, stitch=0.4)
    sides = np.where(np.arange(len(points)) % 2, 1, -1)
    return center + points * (1 + sides * width / 2 / radius)[:, None]


def oval(width: float, height: float, stitch: float = 2.0) -> np.ndarray:
    return circle(1, stitch=4 * stitch / (width + height)) * [width / 2, height / 2]


# A tag which is made in the hoop: where the fabric goes, what holds it, a decoration, what holds the fabric for the back, the edge of lace and
# a line inside of it
TAG: List[Tuple[str, List[np.ndarray]]] = [
    ("#0a55a3", [oval(70, 46)]), ("#0e1f7c", [oval(69, 45)]), ("#878787", [oval(56, 34)]), ("#00673e", [np.concatenate([oval(70, 46)] * 2)]),
    ("#ffd911", [np.concatenate([oval(70 + size, 46 + size, 1.0) for size in range(0, 12, 2)])]), ("#e49acb", [oval(62, 38, 1.0)])]


# The same without a decoration, but with batting below the fabric, which is held by a step of its own
TAG_WITH_BATTING = [*TAG[:2], ("#878787", [oval(69, 45)]), *TAG[3:]]


def steps_bytes(steps: List[Tuple[str, List[np.ndarray]]], indexes: Sequence[int] = ()) -> bytes:
    """A PES file.  steps: the color and the lines of stitches in mm, indexes: the entries in the table of the machine"""
    pattern = pystitch.EmbPattern()
    for number, (color, lines) in enumerate(steps):
        if number:
            pattern.color_change()
        pattern.add_thread({"color": color})
        for line in lines:
            pattern.add_stitch_absolute(pystitch.JUMP, *line[0] * 10)
            for point in line:
                pattern.add_stitch_absolute(pystitch.STITCH, *point * 10)
            pattern.trim()
    pattern.end()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "design.pes"
        pystitch.write(pattern, str(path), {"version": 6 if not indexes else 1})
        content = bytearray(path.read_bytes())
    if indexes:
        start = int.from_bytes(content[8:12], "little") + 49
        content[start:start + len(indexes)] = bytes(indexes)
    return bytes(content)
