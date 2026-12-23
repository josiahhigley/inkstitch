# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Lengths, times and lists as somebody reads them.

All sentences of the server have their lengths in millimeters, written as "13 mm" or "60 × 80 mm".  Whoever shows them to the user
changes that to the unit she has chosen: the page with inUnits in util.js, the printed sheet with in_unit.  Both do the same.
"""

import re
from typing import Sequence

MM_PER_INCH = 25.4
LENGTH = re.compile(r"(?:(\d+(?:\.\d+)?) × )?(\d+(?:\.\d+)?) mm\b")


def inches(millimeters: float) -> str:
    return re.sub("0$", "", f"{millimeters / MM_PER_INCH:.2f}")


def in_unit(text: str, unit: str) -> str:
    """unit: "mm" or "in" """
    if unit == "mm":
        return text
    return LENGTH.sub(lambda found: " × ".join(inches(float(number)) for number in found.groups() if number) + " in", text)


def duration(minutes: int) -> str:
    """Rounded like in the app"""
    if minutes < 60:
        return f"{minutes} minute{'' if minutes == 1 else 's'}"
    hours, rest = divmod(round(minutes / 5) * 5, 60)
    return f"{hours} hour{'' if hours == 1 else 's'}" + (f" {rest} minutes" if rest else "")


def listed(words: Sequence[str]) -> str:
    """a, b and c"""
    return ", ".join(words[:-1]) + " and " + words[-1] if len(words) > 1 else words[0]
