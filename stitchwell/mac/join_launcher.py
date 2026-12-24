# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Put programs for several architectures into one file, like "lipo -create" does on a Mac with Xcode."""

import struct
import sys
from pathlib import Path
from typing import List

FAT_MAGIC = 0xCAFEBABE
MH_MAGIC_64 = 0xFEEDFACF
LC_SEGMENT_64 = 0x19
LC_CODE_SIGNATURE = 0x1D
# Programs for arm64 have to start on a page of 16 KB
ALIGNMENT_BITS = 14


def strip_signature(program: bytes) -> bytes:
    """Remove a linker signature.  codesign on macOS 27 refuses a universal file whose slices are not all in the same state."""
    if len(program) < 32:
        return program
    magic, _cpu, _sub, _filetype, ncmds, sizeofcmds, _flags, _reserved = struct.unpack_from("<IIIIIIII", program)
    if magic != MH_MAGIC_64:
        raise ValueError("Not a 64 bit Mach-O program")
    commands = bytearray()
    signature_at = None
    linkedit = None
    offset = 32
    kept = 0
    for _ in range(ncmds):
        command, size = struct.unpack_from("<II", program, offset)
        if command == LC_CODE_SIGNATURE:
            signature_at = struct.unpack_from("<I", program, offset + 8)[0]
        else:
            if command == LC_SEGMENT_64 and program[offset + 8:offset + 24].split(b"\0", 1)[0] == b"__LINKEDIT":
                linkedit = len(commands)
            commands += program[offset:offset + size]
            kept += 1
        offset += size
    if signature_at is None:
        return program
    header = bytearray(program[:32])
    struct.pack_into("<II", header, 16, kept, len(commands))
    # File offsets in the remaining commands stay valid if the command area keeps its old size
    commands += bytes(sizeofcmds - len(commands))
    body = program[32 + sizeofcmds:signature_at]
    if linkedit is not None:
        fileoff, filesize = struct.unpack_from("<QQ", commands, linkedit + 40)
        vmsize = struct.unpack_from("<Q", commands, linkedit + 32)[0]
        cut = filesize - (signature_at - fileoff)
        if cut > 0:
            commands = bytearray(commands)
            struct.pack_into("<Q", commands, linkedit + 32, vmsize - cut)
            struct.pack_into("<Q", commands, linkedit + 48, filesize - cut)
    return bytes(header + commands + body)


def join(programs: List[bytes]) -> bytes:
    result = bytearray(struct.pack(">II", FAT_MAGIC, len(programs)))
    offset = 1 << ALIGNMENT_BITS
    body = bytearray()
    for program in programs:
        program = strip_signature(program)
        magic, cpu_type, cpu_subtype = struct.unpack("<III", program[:12])
        if magic != MH_MAGIC_64:
            raise ValueError("Not a 64 bit Mach-O program")
        result += struct.pack(">IIIII", cpu_type, cpu_subtype, offset + len(body), len(program), ALIGNMENT_BITS)
        body += program
        body += bytes(-len(body) % (1 << ALIGNMENT_BITS))
    result += bytes(offset - len(result))
    return bytes(result + body)


if __name__ == "__main__":
    *sources, target = sys.argv[1:]
    Path(target).write_bytes(join([Path(source).read_bytes() for source in sources]))
