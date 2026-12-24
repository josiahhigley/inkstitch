import subprocess
import sys
from textwrap import dedent
from unittest import TestCase


class NoGuiTest(TestCase):
    """The stitch engine is also used by an app which comes without wxPython.  Importing it must not need the GUI toolkit."""

    def test_engine_works_without_wx(self) -> None:
        code = dedent("""
            import sys

            class NoWx:
                def find_spec(self, name, path=None, target=None):
                    if name.split(".")[0] in ("wx", "gi"):
                        raise ImportError(name)

            sys.meta_path.insert(0, NoWx())

            import inkex
            from lib.elements import nodes_to_elements
            from lib.lettering import get_font_list
            from lib.output import write_embroidery_file
            from lib.stitch_plan import stitch_groups_to_stitch_plan

            svg = inkex.load_svg('<svg xmlns="http://www.w3.org/2000/svg"><rect width="50" height="50" fill="red"/></svg>').getroot()
            groups = nodes_to_elements(list(svg))[0].embroider(None)
            print(stitch_groups_to_stitch_plan(groups).num_stitches)
        """)
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertGreater(int(result.stdout.split()[-1]), 50)
