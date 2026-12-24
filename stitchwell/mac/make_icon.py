# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Draw Stitchwell.icns: an S of satin stitches which comes out of the eye of a needle.

python stitchwell/mac/make_icon.py [folder for the pictures]

Needs Chromium with Playwright for node to render the SVG.  Small sizes are drawn with fewer and thicker stitches.
"""

import math
import struct
import subprocess
import sys
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

HERE = Path(__file__).parent
Point = Tuple[float, float]

# The square with round corners which all icons for macOS have, on a canvas of 1024
MARGIN, SIDE = 100, 824

BACKGROUND = ("#F58A63", "#E4576A", "#B93A72")
THREAD_DARK, THREAD_LIGHT = (242, 205, 150), (255, 250, 238)


def squircle(left: float, top: float, side: float) -> str:
    """The corners of macOS are rounder than a circle at their ends."""
    radius = side * 0.225
    # distances from both edges, in units of the radius
    corner = [(1.52866, 0), (1.08849, 0), (0.86841, 0), (0.66993, 0.0655), (0.63149, 0.07491), (0.37282, 0.16906), (0.16906, 0.37282),
              (0.07491, 0.63149), (0.0655, 0.66993), (0, 0.86841), (0, 1.08849), (0, 1.52866)]
    path = ""
    for right, bottom, turned in ((True, False, False), (True, True, True), (False, True, False), (False, False, True)):
        points = [(vertical, horizontal) if turned else (horizontal, vertical) for horizontal, vertical in corner]
        a, b, c, d, e, f, g, h, i, j, k, m = (f"{left + (side - x * radius if right else x * radius):.2f},"
                                              f"{top + (side - y * radius if bottom else y * radius):.2f}" for x, y in points)
        path += f"{'L' if path else 'M'}{a} C{b} {c} {d} L{e} C{f} {g} {h} L{i} C{j} {k} {m} "
    return path + "Z"


def bezier(points: List[Point], steps: int = 80) -> List[Point]:
    """Points on a chain of cubic curves: start, control, control, end, control, control, end, ..."""
    result = [points[0]]
    for start in range(0, len(points) - 1, 3):
        a, b, c, d = points[start:start + 4]
        for step in range(1, steps + 1):
            t = step / steps
            s = 1 - t
            result.append((s ** 3 * a[0] + 3 * s * s * t * b[0] + 3 * s * t * t * c[0] + t ** 3 * d[0],
                           s ** 3 * a[1] + 3 * s * s * t * b[1] + 3 * s * t * t * c[1] + t ** 3 * d[1]))
    return result


def resample(points: List[Point], distance: float) -> List[Tuple[float, float, float]]:
    """x, y and direction in equal steps"""
    result, rest = [], 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        length = math.hypot(x1 - x0, y1 - y0)
        position = rest
        while position < length:
            t = position / length
            result.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, math.atan2(y1 - y0, x1 - x0)))
            position += distance
        rest = position - length
    return result


LETTER = bezier([(588, 326), (536, 256), (438, 232), (352, 264), (262, 300), (240, 404), (320, 460), (392, 508), (500, 510),
                 (560, 578), (626, 656), (584, 760), (474, 782), (384, 798), (302, 764), (252, 690)])


def draw(size: int) -> str:
    small, tiny = size <= 64, size <= 32
    width = 132 if tiny else 122 if small else 112
    spacing = 26.0 if small else 8.0
    stitch = 20.0 if small else 10.5

    parts = [f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024" width="{size}" height="{size}">
<defs>
<linearGradient id="back" x1="0.1" y1="0" x2="0.85" y2="1">
<stop offset="0" stop-color="{BACKGROUND[0]}"/>
<stop offset="0.55" stop-color="{BACKGROUND[1]}"/>
<stop offset="1" stop-color="{BACKGROUND[2]}"/>
</linearGradient>
<linearGradient id="steel" gradientUnits="userSpaceOnUse" x1="-17" y1="0" x2="17" y2="0">
<stop offset="0" stop-color="#ffffff"/><stop offset="0.45" stop-color="#eef1f6"/>
<stop offset="0.75" stop-color="#b9c1d2"/><stop offset="1" stop-color="#8f99b0"/>
</linearGradient>
<radialGradient id="light" cx="0.3" cy="0.12" r="0.9">
<stop offset="0" stop-color="#fff" stop-opacity="0.34"/><stop offset="0.6" stop-color="#fff" stop-opacity="0"/>
</radialGradient>
<pattern id="linen" width="14" height="14" patternUnits="userSpaceOnUse">
<path d="M0 3.5H7M7 10.5H14" stroke="#fff" stroke-opacity="0.13" stroke-width="3.4"/>
<path d="M10.5 0V7M3.5 7V14" stroke="#5a1136" stroke-opacity="0.10" stroke-width="3.4"/>
</pattern>
<filter id="shadow" x="-20%" y="-20%" width="140%" height="150%"><feGaussianBlur stdDeviation="11"/></filter>
<filter id="drop" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="12"/></filter>
<clipPath id="shape"><path d="{squircle(MARGIN, MARGIN, SIDE)}"/></clipPath>
</defs>
<path d="{squircle(MARGIN, MARGIN + 10, SIDE)}" fill="#000" fill-opacity="0.28" filter="url(#drop)"/>
<g clip-path="url(#shape)">
<rect width="1024" height="1024" fill="url(#back)"/>''']
    if not small:
        parts.append('<rect width="1024" height="1024" fill="url(#linen)"/>')
    parts.append('<rect width="1024" height="1024" fill="url(#light)"/>')

    path = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in LETTER)
    # the letter lies on the fabric
    parts.append(f'<path d="{path}" transform="translate(6 20)" fill="none" stroke="#5a0f33" stroke-opacity="0.5" stroke-width="{width}" '
                 f'stroke-linecap="butt" filter="url(#shadow)"/>')
    if tiny:
        parts.append(f'<path d="{path}" fill="none" stroke="#FFF4DF" stroke-width="{width}"/>')
    else:
        inner = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in LETTER[14:-14])
        parts.append(f'<path d="{inner}" fill="none" stroke="#D9A566" stroke-width="{width - 14}"/>')
        parts += satin(width, spacing, stitch)
    parts += needle(small, tiny)
    edge = squircle(MARGIN + 1.5, MARGIN + 1.5, SIDE - 3)
    parts.append(f'</g><path d="{edge}" fill="none" stroke="#fff" stroke-opacity="0.22" stroke-width="3"/></svg>')
    return "\n".join(parts)


def satin(width: float, spacing: float, stitch: float) -> List[str]:
    parts = []
    points = resample(LETTER, spacing)
    for index, (x, y, direction) in enumerate(points):
        # a little slanted, and round at both ends
        across = direction + math.pi / 2 + 0.12
        from_end = min(index, len(points) - 1 - index) * spacing / (width / 2)
        length = width * (1 if from_end >= 1 else 0.45 + 0.55 * math.sqrt(1 - (1 - from_end) ** 2))
        dx, dy = math.cos(across) * length / 2, math.sin(across) * length / 2
        # the light comes from the top left
        shine = abs(math.sin(direction - 0.65)) ** 0.8 * 0.7 + (0.3 if index % 2 else 0.1)
        color = "rgb({},{},{})".format(*(round(dark + (light - dark) * min(shine, 1)) for dark, light in zip(THREAD_DARK, THREAD_LIGHT)))
        parts.append(f'<path d="M{x - dx:.1f},{y - dy:.1f} L{x + dx:.1f},{y + dy:.1f}" stroke="{color}" stroke-width="{stitch}" '
                     'stroke-linecap="round"/>')
    return parts


def needle(small: bool, tiny: bool) -> List[str]:
    """It points down.  The thread goes from the start of the letter through its eye."""
    wide = 2.1 if tiny else 1.6 if small else 1.15
    body = "M0,-78 C15,-78 17,-60 17,-40 L13,140 L3,560 L0,590 L-3,560 L-13,140 L-17,-40 C-17,-60 -15,-78 0,-78 Z"
    eye = "M0,-56 C7,-56 8,-46 8,-36 L7,16 C7,26 4,30 0,30 C-4,30 -7,26 -7,16 L-8,-36 C-8,-46 -7,-56 0,-56 Z"
    place = f"translate(726 262) rotate(-11) scale({wide} 1)"
    before = "M588,326 C630,372 676,330 727,254"
    after = "M727,254 C764,196 806,150 960,176"
    thread_width = 44 if tiny else 32 if small else 19
    outline = "" if tiny else "#C98B4E"

    def thread(path: str) -> List[str]:
        return [f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'
                for color, width in ((outline, thread_width + 5), ("#FFF1D6", thread_width)) if color]

    parts = [f'<path d="{body}" transform="translate(10 22) {place}" fill="#4a0c2c" fill-opacity="0.45" filter="url(#shadow)"/>']
    # it goes through the eye: one half lies behind the needle
    parts += thread(after)
    parts.append(f'<path d="{body}" transform="{place}" fill="url(#steel)"/>')
    if not tiny:
        parts.append(f'<path d="{eye}" transform="{place}" fill="#8d2a55"/>')
    parts += thread(before)
    return parts


def render(sizes: List[int]) -> Dict[int, Image.Image]:
    with tempfile.TemporaryDirectory() as folder:
        for size in sizes:
            Path(folder, f"{size}.svg").write_text(draw(size))
        script = '''
const {chromium} = require('playwright'), fs = require('fs'), [folder, ...sizes] = process.argv.slice(1);
(async () => {
  const browser = await chromium.launch(), page = await browser.newPage();
  for (const size of sizes.map(Number)) {
    await page.setViewportSize({width: size, height: size});
    await page.setContent('<style>body{margin:0}svg{display:block}</style>' + fs.readFileSync(`${folder}/${size}.svg`, 'utf8'));
    await page.screenshot({path: `${folder}/${size}.png`, omitBackground: true});
  }
  await browser.close();
})();'''
        subprocess.run(["node", "-e", script, folder, *map(str, sizes)], check=True)
        return {size: Image.open(BytesIO(Path(folder, f"{size}.png").read_bytes())).convert("RGBA") for size in sizes}


def png(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, "PNG", optimize=True)
    return buffer.getvalue()


def packed(channel: bytes) -> bytes:
    """The run length encoding of old icons"""
    result, index, literal = bytearray(), 0, bytearray()

    def flush() -> None:
        for start in range(0, len(literal), 128):
            piece = literal[start:start + 128]
            result.append(len(piece) - 1)
            result.extend(piece)
        literal.clear()

    while index < len(channel):
        run = 1
        while run < 130 and index + run < len(channel) and channel[index + run] == channel[index]:
            run += 1
        if run >= 3:
            flush()
            result.extend((run + 125, channel[index]))
        else:
            literal.extend(channel[index:index + run])
        index += run
    flush()
    return bytes(result)


def icns(images: Dict[int, Image.Image]) -> bytes:
    entries: List[Tuple[bytes, bytes]] = []
    # 16 and 32 pixels for screens which are not Retina
    for size, colors, mask in ((16, b"is32", b"s8mk"), (32, b"il32", b"l8mk")):
        red, green, blue, alpha = images[size].split()
        entries.append((colors, b"".join(packed(channel.tobytes()) for channel in (red, green, blue))))
        entries.append((mask, alpha.tobytes()))
    for kind, size in ((b"ic11", 32), (b"ic12", 64), (b"ic07", 128), (b"ic13", 256), (b"ic08", 256), (b"ic14", 512), (b"ic09", 512), (b"ic10", 1024)):
        entries.append((kind, png(images[size])))
    body = b"".join(struct.pack(">4sI", kind, len(content) + 8) + content for kind, content in entries)
    return struct.pack(">4sI", b"icns", len(body) + 8) + body


def main() -> None:
    images = render([16, 32, 64, 128, 256, 512, 1024])
    (HERE / "Stitchwell.icns").write_bytes(icns(images))
    if len(sys.argv) > 1:
        for size, image in images.items():
            image.save(Path(sys.argv[1], f"icon-{size}.png"))


if __name__ == "__main__":
    main()
