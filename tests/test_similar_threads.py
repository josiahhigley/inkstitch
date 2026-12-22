from unittest import TestCase

from lib.threads.similar import (CLOSE_COLORS, SIMILAR_COLORS, color_distance,
                                 shared_threads)

RED = (0xed, 0x17, 0x1f)
OTHER_RED = (0xe3, 0x31, 0x1f)
VERMILION = (0xfe, 0x37, 0x0f)
WHITE = (0xff, 0xff, 0xff)
BROTHER_WHITE = (0xf0, 0xf0, 0xf0)
BLUE = (0x0e, 0x1f, 0x7c)


class SimilarThreadsTest(TestCase):
    def test_distance(self) -> None:
        self.assertAlmostEqual(color_distance(RED, RED), 0)
        self.assertLess(color_distance(RED, OTHER_RED), CLOSE_COLORS)
        self.assertLess(color_distance(WHITE, BROTHER_WHITE), CLOSE_COLORS)
        self.assertGreater(color_distance(RED, VERMILION), CLOSE_COLORS)
        self.assertGreater(color_distance(RED, BLUE), SIMILAR_COLORS)

    def test_similar_colors_of_two_designs_share_a_thread(self) -> None:
        uses = [(RED, "flower"), (RED, "flower"), (BLUE, "flower"), (OTHER_RED, "bow"), (WHITE, "bow")]
        self.assertEqual(shared_threads(uses, CLOSE_COLORS), {OTHER_RED: RED})

    def test_shades_within_a_design_are_kept(self) -> None:
        uses = [(RED, "flower"), (OTHER_RED, "flower")]
        self.assertEqual(shared_threads(uses, SIMILAR_COLORS), {})
        # not even through the thread of an other design
        third_red = (0xe8, 0x24, 0x1f)
        replacements = shared_threads(uses + [(third_red, "bow"), (third_red, "bow")], SIMILAR_COLORS)
        self.assertNotEqual(replacements.get(RED, RED), replacements.get(OTHER_RED, OTHER_RED))

    def test_nothing_to_share(self) -> None:
        self.assertEqual(shared_threads([], CLOSE_COLORS), {})
        self.assertEqual(shared_threads([(RED, "a"), (BLUE, "b")], CLOSE_COLORS), {})
        self.assertEqual(shared_threads([(RED, "a"), (RED, "b")], CLOSE_COLORS), {})
