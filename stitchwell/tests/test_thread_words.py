# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from typing import List
from unittest import TestCase

import numpy as np

from stitchwell.machine import MachineBlock, MachineRun, block_threads, rgb
from stitchwell.thread_words import ThreadWords, color_word, thread_words


def words_for(*colors: str) -> List[ThreadWords]:
    return thread_words([MachineBlock(color, [MachineRun(np.array([[0, 0], [20, 0]]), ["", ""])]) for color in colors])


class ThreadWordsTest(TestCase):
    def test_words(self) -> None:
        for color, word in (("#896157", "brown"), ("#ffffff", "white"), ("#101010", "black"), ("#ed171f", "red"), ("#fff200", "yellow"),
                            ("#1e88f0", "blue"), ("#0000ff", "blue"), ("#101070", "dark blue"), ("#a40000", "dark red"), ("#e2b79c", "peach")):
            with self.subTest(word):
                self.assertIn(word, color_word(rgb(color)))

    def test_name_which_means_another_color(self) -> None:
        # the machine calls the brown one "Amber Red"
        brown, red = words_for("#896157", "#ed171f")
        self.assertEqual((brown.looks, brown.number), ("brown", ""))
        self.assertEqual(red.looks, "")
        self.assertTrue(red.number)

    def test_brown_is_not_red(self) -> None:
        # skin and the wing of an owl, which are not far from "Amber Red" when everything is measured together
        for color in ("#9f6865", "#7e4f53", "#855453"):
            with self.subTest(color):
                [words] = words_for(color)
                self.assertIn("brown", words.looks)
                self.assertEqual(words.number, "")

    def test_ordinary_colors_need_no_words(self) -> None:
        for color in ("#ff0000", "#ffd800", "#1060b0", "#f8f8f8", "#66b84a", "#b07028", "#f590b8", "#42a5f5", "#c98a55"):
            with self.subTest(color):
                self.assertEqual(words_for(color)[0].looks, "")

    def test_brown_which_is_orange(self) -> None:
        # Brother's own names: the spool is right, but nobody would look for something orange below "Reddish Brown"
        self.assertEqual(words_for("#d15c00"), [ThreadWords("orange", "", "337")])
        self.assertEqual(words_for("#ffffb3"), [ThreadWords("light yellow", "", "010")])
        self.assertEqual(words_for("#b27624"), [ThreadWords("", "", "323")])

    def test_number_only_for_the_right_spool(self) -> None:
        # light gray isn't white, and a pale yellow isn't gold
        for color in ("#c9d1d3", "#ffde76", "#9b84ac"):
            with self.subTest(color):
                self.assertEqual(words_for(color)[0].number, "")

    def test_two_threads_with_the_same_name(self) -> None:
        first, second = words_for("#000000", "#141414")
        self.assertEqual((first.shade, first.number), ("the darker one of two", "900"))
        # two spools with the same number would be the same thread
        self.assertEqual((second.shade, second.number), ("the lighter one of two", ""))
        # the same thread again is no other one
        self.assertEqual({words.shade for words in words_for("#000000", "#ed171f", "#000000")}, {""})

    def test_what_she_reads_is_compared(self) -> None:
        # the machine calls only one of them "Dark Brown", and nobody sees that the other one is a little less brown
        light, dark = words_for("#473536", "#302526")
        self.assertEqual((light.looks, light.shade), ("dark brown", "the lighter one of two"))
        self.assertEqual((dark.looks, dark.shade), ("", "the darker one of two"))

    def test_two_threads_never_have_the_same_words(self) -> None:
        colors = [f"#{red:02x}{green:02x}{blue:02x}" for red in range(20, 256, 60) for green in range(20, 256, 60) for blue in range(20, 256, 60)]
        for start in range(8):
            blocks = [MachineBlock(color, [MachineRun(np.array([[0, 0], [20, 0]]), ["", ""])]) for color in colors[start::8]]
            read = [(words.looks or thread.name.lower(), words.shade) for words, thread in zip(thread_words(blocks), block_threads(blocks))]
            self.assertEqual(len(set(read)), len(blocks))
