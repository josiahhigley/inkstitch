# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict
from unittest import skipUnless

from stitchwell.app import PAGE_SCRIPT
from stitchwell.fabrics import FABRICS
from stitchwell.lettering import TextSettings, catalogue, smallest_height
from stitchwell.tests.helpers import FolderTest

TESTS = Path(__file__).parent
SCRIPTS = TESTS.parent / "web" / "js"
NODE = shutil.which("node")


# On GitHub nobody would see that these tests don't run any more
@skipUnless(NODE or os.environ.get("CI"), "Node.js is not installed")
class PageTest(FolderTest):
    def test_page(self) -> None:
        """All tests in page.test.mjs"""
        self.assertTrue(NODE, "Node.js is not installed")
        shutil.copytree(SCRIPTS, self.folder / "js")
        # the server says that these files are modules, Node only knows it from here
        (self.folder / "package.json").write_text('{"type": "module"}')
        (self.folder / "python.json").write_text(json.dumps(from_python()))
        result = subprocess.run([str(NODE), "--test", str(TESTS / "page.test.mjs")], env={**os.environ, "PAGE": str(self.folder / "js")},
                                capture_output=True, text=True, timeout=100)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def from_python() -> Dict[str, Any]:
    """What the page has to fit to.  sizes: which height is easy to read, for each font, line, kind of monogram and fabric."""
    fonts = catalogue()
    sizes = [[font["id"], line, monogram, fabric.id, smallest_height(TextSettings("ABC", font["id"], line=line, monogram=monogram), fabric)]
             for font in fonts for line in ("thin", "bold") if line == "thin" or font["bold"]
             for monogram in ("none", "classic", "same", "single", "pair", "circle") for fabric in FABRICS]
    return {"fonts": fonts, "fabrics": [fabric.to_dict() for fabric in FABRICS], "sizes": sizes, "script": PAGE_SCRIPT}
