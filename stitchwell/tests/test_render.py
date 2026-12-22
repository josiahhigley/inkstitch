# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from typing import Any, Dict, List, Optional
from unittest import TestCase

import numpy as np

from stitchwell.render import render_stitches

# rows of a fill from the left to the right
ROWS = np.arange(100)


def rows(order: np.ndarray, color: str = "#e27022") -> Dict[str, Any]:
    """An area of 20 x 20 mm with rows from the top to the bottom, 0.2 mm apart"""
    points = [(number * 0.2, y) for index, number in enumerate(order) for y in ((0, 20) if index % 2 else (20, 0))]
    return {"color": color, "runs": [{"points": np.array(points).ravel()}]}


def picture(blocks: List[Dict[str, Any]], last_stitch: Optional[int] = None) -> np.ndarray:
    return render_stitches(blocks, (0, 0, 20, 20), 8, margin_mm=1, last_stitch=last_stitch).astype(float)


class RenderTest(TestCase):
    def test_parts_of_an_area_meet_without_a_scratch(self) -> None:
        # The first part grows to the right, the second one to the left.  Nothing covers the last row.
        whole = picture([rows(ROWS)])[80, 16:160, 2]
        parts = picture([rows(np.concatenate([ROWS[:50], ROWS[:49:-1]]))])[80, 16:160, 2]
        brightness = [np.convolve(line, np.ones(8) / 8, "valid") for line in (whole, parts)]
        self.assertGreater(brightness[1].min(), brightness[0].min() - 5)
        self.assertLess(brightness[1].max(), brightness[0].max() + 5)

    def test_single_threads_keep_their_light(self) -> None:
        line = [{"color": "#e27022", "runs": [{"points": [10, 0, 10, 20]}]}]
        self.assertGreater(picture(line)[80, 84:92, 2].max(), 215)

    def test_only_the_first_stitches(self) -> None:
        blocks = [rows(ROWS[:50]), rows(ROWS[50:], "#0a55a3")]
        fabric = picture([])
        for last_stitch, left, right in ((0, False, False), (60, True, False), (150, True, True), (None, True, True)):
            with self.subTest(last_stitch=last_stitch):
                changed = np.abs(picture(blocks, last_stitch) - fabric).sum(axis=2) > 60
                self.assertEqual((changed[80, 16:40].all(), changed[80, 96:110].all()), (left, right))
