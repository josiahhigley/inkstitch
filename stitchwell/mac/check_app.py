# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Check a finished Stitchwell.app without starting it, on any system.

python check_app.py Stitchwell.app arm64 [14.0]

Finds what would only fail on a Mac: programs for the wrong processor or for a newer macOS, libraries which are not
part of the app or of macOS, missing or broken signatures (arm64 refuses to run code without one), links to the outside.
"""

import hashlib
import os
import plistlib
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterator, List, NamedTuple, Optional, Tuple

CPU_TYPES = {"arm64": 0x0100000C, "x86_64": 0x01000007}
LC_RPATH, LC_CODE_SIGNATURE, LC_BUILD_VERSION, LC_VERSION_MIN_MACOSX = 0x8000001C, 0x1D, 0x32, 0x24
# LC_LOAD_DYLIB, LC_LOAD_WEAK_DYLIB, LC_REEXPORT_DYLIB, LC_LAZY_LOAD_DYLIB, LC_LOAD_UPWARD_DYLIB
LOAD_COMMANDS = {0xC, 0x80000018, 0x8000001F, 0x20, 0x80000023}
SYSTEM = ("/usr/lib/", "/System/Library/")


class Slice(NamedTuple):
    architecture: str
    minimum: Tuple[int, int]
    libraries: List[str]
    rpaths: List[str]
    # None: not signed, False: the content doesn't match the signature
    signature: Optional[bool]


def slices(content: bytes) -> Iterator[Slice]:
    if len(content) < 32:
        return
    magic = struct.unpack(">I", content[:4])[0]
    if magic == 0xCAFEBABE:
        count = struct.unpack(">I", content[4:8])[0]
        # Java classes have the same magic number
        if count < 10:
            for index in range(count):
                _type, _subtype, offset, size, _align = struct.unpack_from(">IIIII", content, 8 + index * 20)
                yield from slices(content[offset:offset + size])
    elif magic == 0xCFFAEDFE:
        yield _slice(content)


def _slice(content: bytes) -> Slice:
    cpu_type, _subtype, _filetype, commands = struct.unpack_from("<IIII", content, 4)
    minimum, signature = (0, 0), None
    libraries: List[str] = []
    rpaths: List[str] = []
    offset = 32
    for _ in range(commands):
        command, size = struct.unpack_from("<II", content, offset)
        if command in LOAD_COMMANDS or command == LC_RPATH:
            start = offset + struct.unpack_from("<I", content, offset + 8)[0]
            text = content[start:offset + size].split(b"\0")[0].decode()
            (rpaths if command == LC_RPATH else libraries).append(text)
        elif command in (LC_BUILD_VERSION, LC_VERSION_MIN_MACOSX):
            version = struct.unpack_from("<I", content, offset + (12 if command == LC_BUILD_VERSION else 8))[0]
            minimum = (version >> 16, version >> 8 & 255)
        elif command == LC_CODE_SIGNATURE:
            start, length = struct.unpack_from("<II", content, offset + 8)
            signature = signature_matches(content, content[start:start + length])
        offset += size
    name = next((name for name, value in CPU_TYPES.items() if value == cpu_type), hex(cpu_type))
    return Slice(name, minimum, libraries, rpaths, signature)


def signature_matches(content: bytes, blob: bytes) -> bool:
    """Compare every page with the hash in the code directory."""
    if len(blob) < 12 or struct.unpack_from(">I", blob)[0] != 0xFADE0CC0:
        return False
    for index in range(struct.unpack_from(">I", blob, 8)[0]):
        slot, start = struct.unpack_from(">II", blob, 12 + index * 8)
        # the code directory and its alternatives with other hashes
        if slot != 0 and not 0x1000 <= slot < 0x1005:
            continue
        directory = blob[start:]
        hashes, _ident, _special, count, limit = struct.unpack_from(">IIIII", directory, 16)
        hash_size, hash_type, _platform, page_bits = struct.unpack_from("BBBB", directory, 36)
        page = 1 << page_bits
        name = {1: "sha1", 2: "sha256", 3: "sha256", 4: "sha384"}[hash_type]
        for number in range(count):
            expected = directory[hashes + number * hash_size:][:hash_size]
            if hashlib.new(name, content[number * page:min((number + 1) * page, limit)]).digest()[:hash_size] != expected:
                return False
    return True


def check(app: Path, architecture: str, macos: Tuple[int, int]) -> List[str]:
    problems: List[str] = []
    found: Counter = Counter()
    minimums: Dict[Tuple[int, int], int] = Counter()
    root = app.resolve()
    main_program = root / "Contents/MacOS/Stitchwell"
    for folder, folders, files in os.walk(root):
        for name in files + folders:
            path = Path(folder, name)
            where = str(path.relative_to(root))
            if path.is_symlink():
                found["links"] += 1
                if os.path.isabs(os.readlink(path)) or root not in path.resolve().parents or not path.exists():
                    problems.append(f"{where}: link to {os.readlink(path)}")
                continue
            if not path.is_file():
                continue
            found["files"] += 1
            found["bytes"] += path.stat().st_size
            with path.open("rb") as file:
                if file.read(4) not in (b"\xca\xfe\xba\xbe", b"\xcf\xfa\xed\xfe"):
                    if name.endswith((".so", ".dylib")):
                        problems.append(f"{where}: not a program for macOS")
                    continue
            parts = {part.architecture: part for part in slices(path.read_bytes())}
            if not parts:
                continue
            found["programs"] += 1
            if architecture not in parts:
                problems.append(f"{where}: only for {', '.join(parts)}")
                continue
            part = parts[architecture]
            minimums[part.minimum] += 1
            if part.minimum > macos or part.minimum == (0, 0):
                problems.append(f"{where}: needs macOS {part.minimum[0]}.{part.minimum[1]}")
            if part.signature is False or (part.signature is None and architecture == "arm64"):
                problems.append(f"{where}: {'not signed' if part.signature is None else 'the signature does not match'}")
            for library in part.libraries:
                if not library.startswith(SYSTEM) and not _inside(library, path, main_program, part.rpaths, root):
                    problems.append(f"{where}: needs {library}")

    info = plistlib.loads((root / "Contents/Info.plist").read_bytes())
    for key in ("CFBundleIdentifier", "CFBundleName", "CFBundleShortVersionString", "CFBundleVersion", "CFBundleDocumentTypes",
                "LSMinimumSystemVersion", "NSHighResolutionCapable", "NSRemovableVolumesUsageDescription"):
        if not info.get(key):
            problems.append(f"Info.plist: no {key}")
    if not (root / "Contents/MacOS" / info["CFBundleExecutable"]).is_file():
        problems.append("Info.plist: the program is missing")
    icons = {info["CFBundleIconFile"], *(kind.get("CFBundleTypeIconFile", info["CFBundleIconFile"]) for kind in info["CFBundleDocumentTypes"])}
    problems += [f"Info.plist: {icon} is missing" for icon in icons if not (root / "Contents/Resources" / icon).is_file()]

    print(f"{app.name} {info['CFBundleShortVersionString']} for {architecture}: {found['bytes'] / 1e6:.0f} MB, {found['files']} files, "
          f"{found['programs']} programs and libraries, {found['links']} links")
    print("Needed macOS versions: " + ", ".join(f"{major}.{minor} ({count}x)" for (major, minor), count in sorted(minimums.items())))
    return problems


def _inside(library: str, path: Path, main_program: Path, rpaths: List[str], root: Path) -> bool:
    folders = {"@loader_path": path.parent, "@executable_path": main_program.parent}

    def expand(text: str) -> Path:
        start, _slash, rest = text.partition("/")
        return (folders[start] / rest if start in folders else Path(text)).resolve()

    if library.startswith("@rpath/"):
        candidates = [expand(rpath) / library[len("@rpath/"):] for rpath in rpaths]
    else:
        candidates = [expand(library)]
    return any(candidate.is_file() and root in candidate.resolve().parents for candidate in candidates)


def main() -> None:
    app, architecture = Path(sys.argv[1]), sys.argv[2]
    major, minor = (sys.argv[3] if len(sys.argv) > 3 else "14.0").split(".")
    problems = check(app, architecture, (int(major), int(minor)))
    print("\n".join(problems) or "No problems found")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
