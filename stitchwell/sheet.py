# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""The color sheet: a page to print and to keep next to the machine.

The picture has the real size, so it can be cut out and laid on the fabric to find the right place.
"""

from base64 import b64encode
from html import escape
from typing import Any, Dict, List, Optional, Tuple

from .checks import Stats, must_be_turned, whole_mm
from .fabrics import Fabric, get_fabric
from .library import picture_of
from .machine import file_name
from .service import Result, blocks_to_json, notes_of
from .thread_words import thread_words
from .units import duration, in_unit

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
# the one in icons.js
PENCIL = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M12.9 4.1l3 3-8.6 8.6-3.8.8.8-3.8zM10.9 6.1l3 3"/></svg>'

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
/* as wide as the picture, or as the recipe needs: a long sentence must not take the room for the threads */
.beside { flex: none; width: min-content; }
.beside h2 { margin-top: 5mm; min-width: 72mm; }
.side { flex: 1; min-width: 0; }
h2 { font-size: 10.5pt; font-weight: 650; margin: 0 0 1.5mm; }
.threads { list-style: none; margin: 0 0 4mm; padding: 0; }
.wide .threads { columns: 3; column-gap: 7mm; }
.threads li { display: flex; gap: 2mm; align-items: center; padding: 1mm 0; border-bottom: 0.15mm solid #d9d4ca; break-inside: avoid; }
.threads .number { flex: none; width: 5mm; text-align: right; font-variant-numeric: tabular-nums; color: #57534c; }
.threads .swatch { width: 7mm; height: 7mm; border-radius: 1mm; border: 0.2mm solid #0005; flex: none; }
.threads b { display: block; font-weight: 600; line-height: 1.2; }
.note { margin: 0 0 1mm; color: #57534c; font-size: 8pt; line-height: 1.25; }
.threads small { color: #57534c; font-size: 8pt; line-height: 1.25; display: block; }
.compact .threads li { padding: 0.5mm 0; }
.compact .threads .swatch { height: 4.5mm; }
.compact .threads li div { display: flex; flex: 1; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 0 2mm; }
.compact .threads small span { display: none; }
.threads small.hint { color: #1f1d1a; font-weight: 600; }
/* in her own words */
.threads small.own { color: #1f1d1a; font-style: italic; padding-left: 3.6mm; position: relative; overflow-wrap: anywhere; }
.threads small.own i { color: #57534c; font-style: normal; }
.threads small.own svg { position: absolute; left: 0; top: 0.3mm; width: 2.9mm; height: 2.9mm; fill: none; stroke: currentColor; stroke-width: 1.5;
  stroke-linecap: round; stroke-linejoin: round; }
.compact .threads small.hint, .compact .threads small.remark, .compact .threads small.own { flex-basis: 100%; }
.fabric { display: grid; grid-template-columns: auto 1fr; gap: 0.8mm 3mm; margin: 0; }
.wide .fabric { grid-template-columns: auto 1fr auto 1fr; }
.fabric dt { color: #57534c; } .fabric dd { margin: 0; }
.foot { display: flex; align-items: center; gap: 4mm; margin-top: 3mm; color: #57534c; font-size: 8pt; }
.ruler { height: 2.2mm; border: 0.2mm solid #1f1d1a; border-top: 0; flex: none; }
"""


def color_sheet(result: Result, unit: str = "in") -> str:
    project, stats = result.stitched.project, result.stats
    fabric = get_fabric(project.fabric)
    blocks = blocks_to_json(result.blocks)
    notes = notes_of(result)
    rows = len(blocks) + sum(1 for block, hint in zip(blocks, result.hints) if hint or block["looks"] or block["shade"]) + sum(map(len, notes))
    wide = stats.width + 2 * PICTURE_MARGIN_MM > NARROW_MM
    layout = ("wide" if wide else "") + (" compact" if rows > (MAX_ROWS_WIDE if wide else MAX_ROWS) else "")
    title = escape(project.name)
    threads = f"<h2>Threads in order</h2>{_about_numbers(result)}<ol class=\"threads\">{''.join(_threads(blocks, result.hints, notes, unit))}</ol>"
    recipe = f"<h2>For {escape(_lower(fabric.name))}</h2><dl class=\"fabric\">{_recipe(fabric, stats, unit)}</dl>"
    left, side = ("", threads + recipe) if wide or rows <= MAX_ROWS_AND_RECIPE else (recipe, threads)
    turned = "<br>stitched sideways: its top points to the right side of the hoop" if must_be_turned(project.hoop, stats) else ""
    changes = f"{stats.thread_changes} thread change{'' if stats.thread_changes == 1 else 's'}"
    digits = 0 if unit == "mm" else 2
    size = in_unit(f"{stats.width:.{digits}f} × {stats.height:.{digits}f} mm", unit)
    ruler, length = ("50mm", "5 cm") if unit == "mm" else ("2in", "2 in")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title><style>{STYLE}</style></head>
<body><div class="sheet {layout}">
<header class="head"><div><h1>{title}</h1><p>On the machine: {escape(file_name(project.name))}</p></div>
<p class="facts">{size}<br>{stats.stitches:,} stitches, {changes}<br>
about {duration(stats.minutes)}, {escape(project.hoop.name)} hoop{turned}</p>
</header>
<div class="main"><div class="beside">{_picture(result)}{left}</div><div class="side">{side}</div></div>
<footer class="foot"><span class="ruler" style="width:{ruler}"></span><span>This line is {length} long if the page is printed in real size (100%).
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


def _threads(blocks: List[Dict[str, Any]], hints: List[str], notes: List[List[Tuple[str, str]]], unit: str) -> List[str]:
    rows = []
    previous: Dict[str, Any] = {}
    for index, (block, hint, own) in enumerate(zip(blocks, hints, notes)):
        name = block["machine_name"]
        detail = f"{block['stitches']:,}<span> stitches, {_thread_length(block['thread_length'], unit)}</span>"
        if previous.get("stop"):
            detail = "<span>Same thread. </span>" + detail
        # the name of the machine is no help if it means another color
        title = f"{name} {block['number']}".strip()
        remark = f"The machine calls it {title}." if block["looks"] else ""
        if block["looks"]:
            title = block["looks"].capitalize()
        if block["shade"]:
            remark = f"{remark} {_upper(block['shade'])}.".strip()
        rows.append(f'<li><span class="number">{index + 1}</span><span class="swatch" style="background:{block["color"]}"></span>'
                    f'<div><b>{escape(title)}</b><small>{detail}</small>'
                    + (f'<small class="remark">{remark}</small>' if remark else "")
                    + (f'<small class="hint">{escape(hint)}</small>' if hint else "")
                    + "".join(_own_words(about, note) for about, note in own) + '</div></li>')
        previous = block
    return rows


def _own_words(about: str, note: str) -> str:
    label = f"<i>{escape(_upper(about))}:</i> " if about else ""
    return f'<small class="own">{PENCIL}{label}{escape(note)}</small>'


def _about_numbers(result: Result) -> str:
    numbers = [words.number for block, words in zip(result.blocks, thread_words(result.blocks)) if not block.applique]
    if all(numbers):
        return ""
    advice = "The numbers are for thread from Brother. Where there is none, take the closest color you have." if any(numbers) else (
        "Take the closest colors you have.")
    return f'<p class="note">{advice}</p>'


def _recipe(fabric: Fabric, stats: Stats, unit: str) -> str:
    rows = [("Stabilizer", stats.stabilizer), ("On top", stats.topping), ("Needle", fabric.needle), ("Hooping", in_unit(fabric.hooping, unit)),
            ("Position", _position(stats.offset, unit)), ("Speed", f"{fabric.speed} stitches per minute"), ("Bobbin", _bobbin(stats.bobbins))]
    return "".join(f"<dt>{name}</dt><dd>{escape(text)}</dd>" for name, text in rows if text)


def _position(offset: Optional[List[float]], unit: str) -> str:
    """The same words as in positionText in send.js"""
    if offset is None:
        return ("It starts in the middle, and there is no room to move it. "
                "Hoop the fabric so that the middle of the design is in the middle of the hoop.")
    moves = [in_unit(f"{whole_mm(value)} mm {words[value > 0]}", unit)
             for value, words in ((offset[1], ("up", "down")), (offset[0], ("left", "right"))) if value]
    return f"It starts in the middle. Move it {' and '.join(moves)} with the arrows on the screen of the machine." if moves else ""


def _thread_length(meters: float, unit: str) -> str:
    length = max(meters if unit == "mm" else meters / METERS_PER_YARD, 0.1)
    return f"{length:.{1 if length < 10 else 0}f} {'m' if unit == 'mm' else 'yd'}"


def _bobbin(bobbins: float) -> str:
    if bobbins > 0.9:
        return f"{bobbins:.1f} full ones"
    return "less than 10% of a full one" if bobbins < 0.1 else f"about {round(bobbins * 20) * 5}% of a full one"


def _upper(text: str) -> str:
    return text[0].upper() + text[1:]


def _lower(name: str) -> str:
    return name if name[:2].isupper() or name.startswith("T-") else name[0].lower() + name[1:]
