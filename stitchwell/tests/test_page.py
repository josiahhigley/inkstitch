# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import os
import shutil
import subprocess
from pathlib import Path
from unittest import skipUnless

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
        result = subprocess.run([str(NODE), "--test", str(TESTS / "page.test.mjs")], env={**os.environ, "PAGE": str(self.folder / "js")},
                                capture_output=True, text=True, timeout=100)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
