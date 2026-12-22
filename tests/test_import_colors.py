import os
from tempfile import TemporaryDirectory
from unittest import TestCase

import pystitch

from lib.stitch_plan import generate_stitch_plan
from lib.svg.tags import EMBROIDERABLE_TAGS


def write_pes(path: str, *colors: int) -> None:
    pattern = pystitch.EmbPattern()
    for index, color in enumerate(colors):
        pattern.add_thread({"color": color})
        for x, y in ((0, 0), (50, 0), (50, 50), (0, 50)):
            pattern.add_stitch_absolute(pystitch.STITCH, x + index * 100, y)
        if index < len(colors) - 1:
            pattern.color_change()
    pattern.end()
    # version 6 stores the exact colors, version 1 only knows Brother's palette
    pystitch.write(pattern, path, {"version": 6})


class ImportColorsTest(TestCase):
    def _import(self, *colors: int):
        with TemporaryDirectory() as directory:
            path = os.path.join(directory, "design.pes")
            write_pes(path, *colors)
            return generate_stitch_plan(path)

    def test_thread_colors_stay_the_same(self) -> None:
        svg = self._import(0xffffff, 0x0e1f7c, 0xf0f0f0)
        colors = [str(path.style['stroke']).lower() for path in svg.iterdescendants(EMBROIDERABLE_TAGS)]
        # these are the threads as pystitch reads them: white has to stay white
        self.assertEqual(colors, ['#ffffff', '#0e1f7c', '#f0f0f0'])

    def test_white_thread_is_visible_on_the_page(self) -> None:
        self.assertNotIn(self._import(0xffffff).namedview.get('pagecolor'), (None, '#ffffff'))
        self.assertIsNone(self._import(0x0e1f7c).namedview.get('pagecolor'))
