import os
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from lxml import etree

import inkstitch  # noqa: F401  (makes sure the entry point can be imported)
from lib import extensions
from lib.inx import utils
from lib.inx.generate import generate_inx_files

NAMESPACES = {'inx': 'http://www.inkscape.org/namespace/inkscape/extension'}


class InxTest(TestCase):
    """The menu entries for Inkscape.  Building an installer fails when they can't be generated."""

    def _generate(self, **environment):
        with TemporaryDirectory() as directory, \
                mock.patch.object(utils, 'inx_path', directory), \
                mock.patch.dict(os.environ, environment):
            generate_inx_files()
            return {name: etree.parse(os.path.join(directory, name)).getroot() for name in os.listdir(directory)}

    def test_every_extension_has_a_menu_entry(self) -> None:
        inx_files = self._generate(BUILD_DIST="true")
        for extension in extensions.extensions:
            if getattr(extension, 'DEVELOPMENT_ONLY', False) or extension in (extensions.Input, extensions.Output):
                continue
            with self.subTest(extension=extension.__name__):
                self.assertIn(f"inkstitch_{extension.name()}.inx", inx_files)  # type: ignore[attr-defined]

    def test_menu_entries_start_their_extension(self) -> None:
        for name, inx in self._generate().items():
            extension_name = inx.findtext("inx:param[@name='extension']", namespaces=NAMESPACES)
            if extension_name in (None, "input", "output"):
                continue
            with self.subTest(inx=name):
                # this is how inkstitch.py finds the extension
                self.assertTrue(hasattr(extensions, extension_name.title().replace("_", "")))
