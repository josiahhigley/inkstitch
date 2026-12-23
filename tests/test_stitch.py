# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.
import pickle
from copy import copy
from unittest import TestCase

from lib.stitch_plan.stitch import Stitch


class StitchTest(TestCase):
    def test_stitches_from_the_cache(self) -> None:
        """They are pickled there, with a sorted list of tags, and have to work like all others."""
        stitch = Stitch(1, 2, color="red", trim=True, tags=("travel", "border"))
        for again in (pickle.loads(pickle.dumps(stitch)), copy(stitch), Stitch(pickle.loads(pickle.dumps(stitch)))):
            again.add_tag("lock_stitch")
            self.assertEqual(again.tags, {"travel", "border", "lock_stitch"})
            self.assertEqual((again.x, again.y, again.color, again.trim, again.jump), (1, 2, "red", True, False))
        self.assertEqual(stitch.tags, {"travel", "border"})
        self.assertEqual(pickle.dumps(stitch), pickle.dumps(pickle.loads(pickle.dumps(stitch))))
