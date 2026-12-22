# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""The color sheet: a page to print and to keep next to the machine.

The picture has the real size, so it can be cut out and laid on the fabric to find the right place.
"""

from base64 import b64encode
from html import escape
from typing import Any, Dict, List, Optional

from .checks import Stats, must_be_turned, whole_mm
from .fabrics import Fabric, get_fabric
from .library import picture_of
from .machine import file_name, machine_threads
from .service import Result, blocks_to_json

MM_PER_INCH = 25.4
METERS_PER_YARD = 0.9144
# There is room for the threads next to a picture which isn't wider than this
NARROW_MM = 134
# what fits between the margins of A4 and US Letter
PAGE_WIDTH_MM = 188
PICTURE_MARGIN_MM = 3.0
# How many threads fit on one page: next to the picture with the recipe below them, only the threads, and with one line for each
MAX_ROWS_AND_RECIPE = 15
MAX_ROWS = 21
MAX_ROWS_WIDE = 12

STYLE = """
@page { size: portrait; margin: 9mm 12mm; }
.sheet { font: 9.5pt/1.4 -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif; color: #1f1d1a; background: #fff;
  width: 188mm; margin: 0 auto; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
.sheet * { box-sizing: border-box; }
.head { display: flex; justify-content: space-between; align-items: flex-end; gap: 8mm; border-bottom: 0.4mm solid #1f1d1a;
  padding-bottom: 2mm; margin-bottom: 4mm; }
.head h1 { font-size: 19pt; line-height: 1.15; font-weight: 650; margin: 0; overflow-wrap: anywhere; }
.head p { margin: 0.6mm 0 0; color: #57534c; }
.head .facts { text-align: right; white-space: nowrap; margin: 0; }
.main { display: flex; gap: 6mm; align-items: flex-start; }
.wide .main { display: block; }
.picture { flex: none; position: relative; }
.picture img { display: block; width: 100%; height: 100%; }
.wide .picture { margin: 0 auto 4mm; }
.cross { position: absolute; background: #1f1d1a; }
.cross.x { height: 0.2mm; width: 6mm; top: calc(50% - 0.1mm); }
.cross.y { width: 0.2mm; height: 6mm; left: calc(50% - 0.1mm); }
.cross.left { left: -3mm; } .cross.right { right: -3mm; } .cross.top { top: -3mm; } .cross.bottom { bottom: -3mm; }
.left { flex: none; }
.left .fabric { margin-top: 0; }
.left h2 { margin-top: 5mm; }
.side { flex: 1; min-width: 0; }
h2 { font-size: 10.5pt; font-weight: 650; margin: 0 0 1.5mm; }
.threads { list-style: none; margin: 0 0 4mm; padding: 0; }
.wide .threads { columns: 3; column-gap: 7mm; }
.threads li { display: flex; gap: 2mm; align-items: center; padding: 1mm 0; border-bottom: 0.15mm solid #d9d4ca; break-inside: avoid; }
.threads .number { width: 5mm; text-align: right; font-variant-numeric: tabular-nums; color: #57534c; }
.threads .swatch { width: 7mm; height: 7mm; border-radius: 1mm; border: 0.2mm solid #0005; flex: none; }
.threads b { display: block; font-weight: 600; line-height: 1.2; }
.threads small { color: #57534c; font-size: 8pt; line-height: 1.25; display: block; }
.compact .threads li { padding: 0.5mm 0; }
.compact .threads .swatch { height: 4.5mm; }
.compact .threads li div { display: flex; flex: 1; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 0 2mm; }
.compact .threads small span { display: none; }
.threads small.hint { color: #1f1d1a; font-weight: 600; }
.compact .threads small.hint { flex-basis: 100%; }
.fabric { display: grid; grid-template-columns: auto 1fr; gap: 0.8mm 3mm; margin: 0; }
.wide .fabric { grid-template-columns: auto 1fr auto 1fr; }
.fabric dt { color: #57534c; } .fabric dd { margin: 0; }
.foot { display: flex; align-items: center; gap: 4mm; margin-top: 3mm; color: #57534c; font-size: 8pt; }
.ruler { width: 50mm; height: 2.2mm; border: 0.2mm solid #1f1d1a; border-top: 0; flex: none; }
"""


def color_sheet(result: Result) -> str:
    project, stats = result.stitched.project, result.stats
    fabric = get_fabric(project.fabric)
    blocks = blocks_to_json(result.blocks)
    rows = len(blocks) + sum(1 for hint in result.hints if hint)
    wide = stats.width + 2 * PICTURE_MARGIN_MM > NARROW_MM
    layout = ("wide" if wide else "") + (" compact" if rows > (MAX_ROWS_WIDE if wide else MAX_ROWS) else "")
    title = escape(project.name)
    threads = f"<h2>Threads in order</h2><ol class=\"threads\">{''.join(_threads(blocks, result.hints))}</ol>"
    recipe = f"<h2>For {escape(_lower(fabric.name))}</h2><dl class=\"fabric\">{_recipe(fabric, stats)}</dl>"
    left, side = ("", threads + recipe) if wide or rows <= MAX_ROWS_AND_RECIPE else (recipe, threads)
    turned = "<br>stitched sideways: its top points to the right side of the hoop" if must_be_turned(project.hoop, stats) else ""
    changes = f"{stats.thread_changes} thread change{'' if stats.thread_changes == 1 else 's'}"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title><style>{STYLE}</style></head>
<body><div class="sheet {layout}">
<header class="head"><div><h1>{title}</h1><p>On the machine: {escape(file_name(project.name))}</p></div>
<p class="facts">{_size(stats.width, stats.height)}<br>{stats.stitches:,} stitches, {changes}<br>
about {_duration(stats.minutes)}, {escape(project.hoop.name)} hoop{turned}</p>
</header>
<div class="main"><div class="left">{_picture(result)}{left}</div><div class="side">{side}</div></div>
<footer class="foot"><span class="ruler"></span><span>This line is 5 cm (2 in) long if the page is printed in real size (100%).
Then you can cut out the picture and use it to find the right place: the marks show the middle.</span></footer>
</div></body></html>"""


def _picture(result: Result) -> str:
    width, height = result.stats.width + 2 * PICTURE_MARGIN_MM, result.stats.height + 2 * PICTURE_MARGIN_MM
    scale = min(1.0, PAGE_WIDTH_MM / width)
    # white paper, not the color of the fabric
    image = picture_of(result, 1500, "#ffffff", PICTURE_MARGIN_MM)
    marks = "".join(f'<i class="cross {place}"></i>' for place in ("x left", "x right", "y top", "y bottom"))
    return (f'<div class="picture" style="width:{width * scale:.1f}mm;height:{height * scale:.1f}mm">'
            f'<img alt="" src="data:image/png;base64,{b64encode(image).decode()}">{marks}</div>')


def _threads(blocks: List[Dict[str, Any]], hints: List[str]) -> List[str]:
    numbers = {thread.name: thread.number for thread in machine_threads()}
    rows = []
    previous: Dict[str, Any] = {}
    for index, (block, hint) in enumerate(zip(blocks, hints)):
        name = block["machine_name"]
        detail = f"{block['stitches']:,}<span> stitches, {_yards(block['thread_length'])}</span>"
        if previous.get("stop"):
            detail = "<span>Same thread. </span>" + detail
        rows.append(f'<li><span class="number">{index + 1}</span><span class="swatch" style="background:{block["color"]}"></span>'
                    f'<div><b>{escape(name)} {numbers.get(name, "")}</b><small>{detail}</small>'
                    + (f'<small class="hint">{hint}</small>' if hint else "") + '</div></li>')
        previous = block
    return rows


def _recipe(fabric: Fabric, stats: Stats) -> str:
    rows = [("Stabilizer", stats.stabilizer), ("On top", fabric.topping), ("Needle", fabric.needle), ("Hooping", fabric.hooping),
            ("Position", _position(stats.offset)), ("Speed", f"{fabric.speed} stitches per minute"), ("Bobbin", _bobbin(stats.bobbins))]
    return "".join(f"<dt>{name}</dt><dd>{escape(text)}</dd>" for name, text in rows if text)


def _position(offset: Optional[List[float]]) -> str:
    """The same words as in positionText in send.js"""
    if offset is None:
        return ("It starts in the middle, and there is no room to move it. "
                "Hoop the fabric so that the middle of the design is in the middle of the hoop.")
    moves = [f"{whole_mm(value)} mm ({abs(value) / MM_PER_INCH:.1f} in) {words[value > 0]}"
             for value, words in ((offset[1], ("up", "down")), (offset[0], ("left", "right"))) if value]
    return f"It starts in the middle. Move it {' and '.join(moves)} with the arrows on the screen of the machine." if moves else ""


def _yards(meters: float) -> str:
    yards = max(meters / METERS_PER_YARD, 0.1)
    return f"{yards:.1f} yd" if yards < 10 else f"{yards:.0f} yd"


def _bobbin(bobbins: float) -> str:
    if bobbins > 0.9:
        return f"{bobbins:.1f} full ones"
    return "less than 10% of a full one" if bobbins < 0.1 else f"about {round(bobbins * 20) * 5}% of a full one"


def _size(width: float, height: float) -> str:
    return f"{width:.0f} × {height:.0f} mm ({width / MM_PER_INCH:.1f} × {height / MM_PER_INCH:.1f} in)"


def _duration(minutes: int) -> str:
    """Rounded like in the app"""
    if minutes < 60:
        return f"{minutes} minute{'' if minutes == 1 else 's'}"
    hours, rest = divmod(round(minutes / 5) * 5, 60)
    return f"{hours} hour{'' if hours == 1 else 's'}" + (f" {rest} minutes" if rest else "")


def _lower(name: str) -> str:
    return name if name[:2].isupper() or name.startswith("T-") else name[0].lower() + name[1:]
