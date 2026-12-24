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
# Programs for arm64 have to start on a page of 16 KB
ALIGNMENT_BITS = 14


def join(programs: List[bytes]) -> bytes:
    result = bytearray(struct.pack(">II", FAT_MAGIC, len(programs)))
    offset = 1 << ALIGNMENT_BITS
    body = bytearray()
    for program in programs:
        magic, cpu_type, cpu_subtype = struct.unpack("<III", program[:12])
        if magic != 0xFEEDFACF:
            raise ValueError("Not a 64 bit Mach-O program")
        result += struct.pack(">IIIII", cpu_type, cpu_subtype, offset + len(body), len(program), ALIGNMENT_BITS)
        body += program
        body += bytes(-len(body) % (1 << ALIGNMENT_BITS))
    result += bytes(offset - len(result))
    return bytes(result + body)


if __name__ == "__main__":
    *sources, target = sys.argv[1:]
    Path(target).write_bytes(join([Path(source).read_bytes() for source in sources]))
