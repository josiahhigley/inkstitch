# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from typing import List
from unittest import TestCase

import numpy as np

from stitchwell.machine import MachineBlock, MachineRun
from stitchwell.thread_words import ThreadWords, color_word, thread_words


def words_for(*colors: str) -> List[ThreadWords]:
    return thread_words([MachineBlock(color, [MachineRun(np.array([[0, 0], [20, 0]]), ["", ""])]) for color in colors])


class ThreadWordsTest(TestCase):
    def test_words(self) -> None:
        for color, word in (("#896157", "brown"), ("#ffffff", "white"), ("#101010", "black"), ("#ed171f", "red"), ("#fff200", "yellow")):
            with self.subTest(word):
                self.assertIn(word, color_word(tuple(int(color[index:index + 2], 16) for index in (1, 3, 5))))

    def test_name_which_means_another_color(self) -> None:
        # the machine calls the brown one "Amber Red"
        brown, red = words_for("#896157", "#ed171f")
        self.assertEqual((brown.looks, brown.number), ("brown", ""))
        self.assertEqual(red.looks, "")
        self.assertTrue(red.number)

    def test_two_threads_with_the_same_name(self) -> None:
        first, second = words_for("#000000", "#141414")
        self.assertEqual((first.shade, first.number), ("", "900"))
        # two spools with the same number would be the same thread
        self.assertEqual((second.shade, second.number), ("lighter", ""))
        # the same thread again is no other one
        self.assertEqual({words.shade for words in words_for("#000000", "#ed171f", "#000000")}, {""})
