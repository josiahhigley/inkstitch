# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Put Stitchwell.app together.  install.sh runs this with the Python which it has just downloaded.

Everything lies in Contents/Resources, because codesign takes every file in Contents/Frameworks for a program:

Contents/MacOS/Stitchwell           launcher.c
Contents/Resources/python           Python and the packages
Contents/Resources/app              lib, stitchwell, fonts/src, palettes, symbols, tiles
Contents/Resources/check            check_on_mac.sh, to find out what is wrong on a Mac

Only the standard library is used, and nothing here depends on macOS, so it can be tried on other systems.
"""

import argparse
import compileall
import importlib.util
import os
import plistlib
import py_compile
import re
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import List, Optional, Set

HERE = Path(__file__).resolve().parent
LIBRARY = "python/lib/python3.12"

# The engine and what it reads
SOURCE = ["lib", "palettes", "stitchwell", "symbols", "tiles", "LICENSE"]
LEFT_OUT = {"__pycache__", ".git", ".DS_Store", ".mypy_cache", ".pytest_cache", "node_modules"}
# folders in stitchwell/ which are only for developers
FOR_DEVELOPERS = {"mac", "tests", "tools"}
CHECK = ["check_on_mac.sh", "check_on_mac.py"]
# Parts of Python for things the app doesn't do.  They are a third of its size.
PYTHON_LEFT_OUT = ["ensurepip", "idlelib", "lib2to3", "pydoc_data", "test", "tkinter", "turtledemo", "turtle.py", "config-3.12-darwin",
                   "lib-dynload/_tkinter.*", "lib-dynload/_xxtestfuzz.*", "lib-dynload/_test*", "site-packages/pip*"]


def unpack_python(source: Path, resources: Path) -> Path:
    library = resources / LIBRARY
    shutil.copytree(source / "lib/python3.12", library, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
    for pattern in PYTHON_LEFT_OUT:
        for path in library.glob(pattern):
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    for name in ("libpython3.12.dylib", "libpython3.12.so.1.0"):
        if (source / "lib" / name).exists():
            shutil.copy2(source / "lib" / name, library.parent / name)
    return library / "site-packages"


def unpack_packages(downloads: Path, listing: Path, packages: Path) -> None:
    # the first one is Python
    urls = [line.split()[2] for line in listing.read_text().splitlines() if line and not line.startswith("#")][1:]
    for url in urls:
        path = downloads / url.rsplit("/", 1)[1]
        if path.suffix == ".whl":
            with zipfile.ZipFile(path) as wheel:
                # "x.data" only has programs for the command line
                wheel.extractall(packages, [name for name in wheel.namelist() if ".data/" not in name.split("dist-info")[0]])
        else:
            unpack_source(path, packages)
    for folder in [*packages.rglob("tests"), *packages.rglob("test")]:
        if folder.is_dir() and not folder.is_symlink():
            shutil.rmtree(folder)
    for file in [*packages.rglob("*.pyi"), *packages.rglob("*.pyx"), *packages.rglob("*.pxd"), *packages.rglob("*.a"), *packages.rglob("*.h")]:
        file.unlink()


def unpack_source(path: Path, packages: Path) -> None:
    """A package which is nothing but Python: only its folder is copied, setup.py doesn't run."""
    folder = path.name[:-len(".tar.gz")]
    name = folder.rsplit("-", 1)[0]
    with tarfile.open(path) as archive:
        members = [member for member in archive.getmembers() if member.name.startswith(f"{folder}/{name}/") and member.isfile()]
        if not members:
            sys.exit(f"{path.name} has no folder {name}")
        for member in members:
            member.name = member.name[len(folder) + 1:]
        archive.extractall(packages, members, filter="data")


def copy_source(source: Path, app: Path) -> None:
    def ignore(folder: str, names: List[str]) -> Set[str]:
        skipped = LEFT_OUT & set(names)
        return skipped | FOR_DEVELOPERS & set(names) if Path(folder) == source / "stitchwell" else skipped

    for name in SOURCE:
        if (source / name).is_dir():
            shutil.copytree(source / name, app / name, ignore=ignore)
        else:
            shutil.copy2(source / name, app / name)


def needed_fonts(source: Path) -> Set[str]:
    """Ask stitchwell/fonts.py, which only needs the standard library."""
    spec = importlib.util.spec_from_file_location("stitchwell_fonts", source / "stitchwell/fonts.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    # dataclasses look for their module there
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return set(module.font_folders())


def unpack_fonts(archive_path: Path, source: Path, app: Path) -> None:
    needed = needed_fonts(source)
    found = set()
    members = []
    with tarfile.open(archive_path) as archive:
        for member in archive:
            # embroidery-fonts-<commit>/src/<font>/...
            parts = member.name.split("/")
            is_font = len(parts) > 3 and parts[1] == "src" and parts[2] in needed
            is_license = len(parts) == 2 and not parts[1].startswith(".")
            if member.isfile() and (is_font or is_license):
                found.add(parts[2] if is_font else "")
                member.name = "/".join(["fonts", *parts[1:]])
                members.append(member)
        if needed - found:
            sys.exit(f"{archive_path.name} does not have the fonts {', '.join(sorted(needed - found))}")
        archive.extractall(app, members, filter="data")
    print(f"{len(needed)} fonts")


def source_commit(archive_path: Optional[Path]) -> str:
    """GitHub writes the commit into its archives."""
    if archive_path is None:
        return ""
    with tarfile.open(archive_path) as archive:
        return str((archive.pax_headers or {}).get("comment", ""))


def write_info(contents: Path, version: str, commit: str, processor: str) -> None:
    info = plistlib.loads((HERE / "Info.plist").read_bytes())
    info["CFBundleShortVersionString"] = info["CFBundleVersion"] = version
    # install.sh compares them, to find out whether there is something new
    info["StitchwellCommit"] = commit
    info["StitchwellProcessor"] = processor
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    (contents / "PkgInfo").write_text("APPL????")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--app", type=Path, required=True, help="the Stitchwell.app to create")
    parser.add_argument("--source", type=Path, required=True, help="the repository")
    parser.add_argument("--source-archive", type=Path, help="the archive which it came from")
    parser.add_argument("--python", type=Path, required=True, help="the unpacked Python for the app")
    parser.add_argument("--list", type=Path, required=True, help="downloads-<processor>.txt")
    parser.add_argument("--downloads", type=Path, required=True, help="the folder with these files")
    parser.add_argument("--fonts", type=Path, required=True, help="the archive with the fonts")
    parser.add_argument("--launcher", type=Path, default=HERE / "launcher")
    options = parser.parse_args()

    # Without links, for the last check: a home folder can be on another disk
    contents = options.app.resolve() / "Contents"
    resources = contents / "Resources"
    program = contents / "MacOS/Stitchwell"
    program.parent.mkdir(parents=True)
    resources.mkdir()
    shutil.copyfile(options.launcher, program)
    program.chmod(0o755)
    shutil.copyfile(HERE / "Stitchwell.icns", resources / "Stitchwell.icns")

    print("Python and packages")
    unpack_packages(options.downloads, options.list, unpack_python(options.python, resources))
    print("Stitchwell")
    app = resources / "app"
    app.mkdir()
    copy_source(options.source, app)
    unpack_fonts(options.fonts, options.source, app)
    (resources / "check").mkdir()
    for name in CHECK:
        shutil.copyfile(HERE / name, resources / "check" / name)

    match = re.search(r'__version__ = "([\d.]+)"', (options.source / "stitchwell/__init__.py").read_text())
    version = match[1] if match else "0"
    commit = source_commit(options.source_archive)
    write_info(contents, version, commit, options.list.stem.split("-", 1)[1])
    (app / "VERSION").write_text(f"Stitchwell {version} {commit[:12]}".strip() + "\n")

    # The app must never be changed after it has been signed, so everything is compiled now, and in a way which doesn't
    # depend on the time of the files.
    print("Compiling")
    compiled = compileall.compile_dir(str(resources), maxlevels=30, force=True, quiet=2, workers=os.cpu_count() or 1,
                                      invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
    if not compiled:
        print("Some files could not be compiled")
    for path in resources.rglob("*"):
        if path.is_symlink() and resources not in path.resolve().parents:
            sys.exit(f"A link leads out of the app: {path}")


if __name__ == "__main__":
    main()
