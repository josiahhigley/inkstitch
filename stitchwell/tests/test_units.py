# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import ast
import re
from pathlib import Path
from typing import Iterator, Tuple
from unittest import TestCase

from stitchwell.units import duration, in_unit, listed

PACKAGE = Path(__file__).parents[1]


class UnitsTest(TestCase):
    def test_lengths_in_sentences(self) -> None:
        # the same as in page.test.mjs
        for before, after in (("It is 130.4 × 170 mm, the hoop has 130 × 180 mm.", "It is 5.13 × 6.69 in, the hoop has 5.12 × 7.09 in."),
                              ("Make it 25.4 mm", "Make it 1.0 in"), ("Only 13 mm high", "Only 0.51 in high"), ("5 mmm, 5 hoops", "5 mmm, 5 hoops")):
            self.assertEqual(in_unit(before, "in"), after)
            self.assertEqual(in_unit(before, "mm"), before)

    def test_every_sentence_can_be_changed(self) -> None:
        """A length like "5mm" or "5-6 mm" would stay in millimeters, although she has chosen inches."""
        seen = 0
        for path in sorted([*PACKAGE.glob("*.py"), *PACKAGE.glob("digitize/*.py")]):
            for line, text in sentences(path):
                if re.search(r"\bmm\b|\dmm|\bcm\b|millimeter", text):
                    seen += 1
                    with self.subTest(f"{path.name}:{line}", text=text):
                        self.assertNotRegex(in_unit(text, "in"), r"mm\b|\bcm\b|millimeter")
        self.assertGreater(seen, 5)

    def test_listed(self) -> None:
        for words, text in ((["a"], "a"), (["a", "b"], "a and b"), (["a", "b", "c"], "a, b and c")):
            self.assertEqual(listed(words), text)

    def test_duration(self) -> None:
        for minutes, text in ((1, "1 minute"), (59, "59 minutes"), (62, "1 hour"), (104, "1 hour 45 minutes"), (120, "2 hours")):
            self.assertEqual(duration(minutes), text)


def sentences(path: Path) -> Iterator[Tuple[int, str]]:
    """All sentences for the user: they begin with a capital letter.  Every value in them is 5."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    comments = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
    parts = {id(part) for node in ast.walk(tree) if isinstance(node, ast.JoinedStr) for part in node.values}
    for node in ast.walk(tree):
        if id(node) in comments or id(node) in parts:
            continue
        if isinstance(node, ast.JoinedStr):
            text = "".join(str(part.value) if isinstance(part, ast.Constant) else "5" for part in node.values)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
        else:
            continue
        text = re.sub(r"\{[^{}]*\}|%[sd]", "5", text)
        if re.match(r"[A-Z“].* .* ", text):
            yield node.lineno, text
