# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import os
import tempfile
from pathlib import Path
from typing import Any, List, Optional
from unittest import TestCase

import numpy as np

from stitchwell.digitize.memory import Memory


class MemoryTest(TestCase):
    def setUp(self) -> None:
        self.memory: Memory[Any] = Memory(2)
        self.asked: List[Any] = []

    def find(self, answer: Optional[str]) -> Any:
        self.asked.append(answer)
        return answer

    def test_everything_is_asked_once(self) -> None:
        image = np.zeros((4, 6), dtype=np.uint8)
        for _again in range(3):
            self.assertEqual("a", self.memory.ask(image.copy(), 1, lambda: self.find("a")))
        self.assertEqual(["a"], self.asked)
        # another question, another image, and one with the same bytes
        self.assertEqual("b", self.memory.ask(image, 2, lambda: self.find("b")))
        self.assertEqual("c", self.memory.ask(image + 1, 1, lambda: self.find("c")))
        self.assertEqual("d", self.memory.ask(image.reshape(6, 4), 1, lambda: self.find("d")))

    def test_only_the_last_ones(self) -> None:
        images = [np.full(3, value) for value in range(3)]
        for index in (0, 1, 0, 2, 0, 1):
            self.assertEqual(str(index), self.memory.ask(images[index], None, lambda name=str(index): self.find(name)))
        self.assertEqual(["0", "1", "2", "1"], self.asked)

    def test_nothing_found_is_tried_again(self) -> None:
        image = np.zeros(3)
        self.assertIsNone(self.memory.ask(image, None, lambda: self.find(None)))
        self.assertEqual("a", self.memory.ask(image, None, lambda: self.find("a")))

    def test_parts_of_an_image(self) -> None:
        image = np.arange(24).reshape(4, 6)
        self.assertEqual("a", self.memory.ask(image[:, 1:3], None, lambda: self.find("a")))
        self.assertEqual("a", self.memory.ask(image[:, 1:3].copy(), None, lambda: self.find("b")))

    def test_changed_file(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "picture.svg"
            path.write_text("first")
            for _again in range(2):
                self.assertEqual("a", self.memory.ask_about_file(str(path), None, lambda: self.find("a")))
            path.write_text("other")
            os.utime(path, (1, 1))
            self.assertEqual("b", self.memory.ask_about_file(str(path), None, lambda: self.find("b")))
