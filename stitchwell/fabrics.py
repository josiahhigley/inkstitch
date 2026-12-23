# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""Settings for what is stitched on.

The values are starting points for 40 wt thread on a home machine, chosen inside of the ranges which are published by Wilcom,
OESD, Madeira and Brother.  Attention: published numbers for the density of fills count every second row, row spacing here
counts every row.  "0.40 mm" in other software is 0.20 here.  Satin is measured from peak to peak everywhere.
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class Fabric:
    id: str
    name: str
    # distance between the rows of areas, and between the stitches of satin from peak to peak (mm)
    fill_spacing: float
    satin_spacing: float
    # Stitches pull the fabric together, so shapes are made wider by this on each side (mm)
    pull_compensation: float
    # stitches below areas which hold the fabric: angles relative to the area on top, and their row spacing (mm)
    underlay_angles: Tuple[int, ...]
    underlay_spacing: float
    # what is below satin: "center", "contour", "contour+zigzag"
    satin_underlay: str
    min_satin_width: float
    max_satin_width: float
    # smallest height of letters in mm which stays readable
    min_letter_height: float
    # what to put into the hoop and into the machine
    stabilizer: str
    topping: str
    needle: str
    hooping: str
    # stitches per minute
    speed: int
    # more stitches than this need a second layer of stabilizer or make the fabric stiff
    many_stitches: int
    # a typical color for the preview
    color: str = "#e6e2d9"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


CUT_AWAY = "Cut-away, medium"
TEAR_AWAY = "Tear-away, medium"
FILM = "Water-soluble film"
FOR_SMALL_LETTERS = " for small letters"

FABRICS: List[Fabric] = [
    Fabric("cotton", "Cotton (woven)", 0.20, 0.40, 0.20, (90,), 0.6, "center", 1.0, 7, 6, TEAR_AWAY, "", "75/11 embroidery",
           "Hoop fabric and stabilizer together, taut and flat.", 650, 16000),
    Fabric("tshirt", "T-shirt / jersey", 0.22, 0.42, 0.35, (45, -45), 1.5, "contour+zigzag", 1.2, 7, 7, CUT_AWAY,
           FILM + FOR_SMALL_LETTERS, "75/11 ballpoint", "Hoop flat without stretching the shirt.", 600, 10000, "#dfe5ea"),
    Fabric("sweatshirt", "Sweatshirt / fleece", 0.20, 0.40, 0.40, (45, -45), 1.5, "contour+zigzag", 1.5, 7, 8, CUT_AWAY, FILM,
           "75/11 or 80/12 ballpoint", "Hoop only the stabilizer and stick the fabric on top.", 500, 12000, "#c9ccd1"),
    Fabric("towel", "Towel / terry", 0.19, 0.38, 0.40, (45, -45), 1.2, "contour+zigzag", 2.0, 7, 10, TEAR_AWAY + ", 2 layers", FILM,
           "75/11 embroidery", "Hoop only the stabilizer and lay the towel on top. Bold shapes work best.", 500, 16000, "#eef0ee"),
    Fabric("denim", "Denim / canvas / tote", 0.21, 0.42, 0.20, (90,), 0.6, "center", 1.0, 7, 6, TEAR_AWAY, "", "90/14 denim",
           "Keep the hoop away from thick seams.", 550, 16000, "#5b708d"),
    Fabric("baby", "Baby onesie", 0.23, 0.42, 0.35, (45, -45), 1.5, "contour", 1.2, 5, 7, "Iron-on mesh cut-away", FILM + FOR_SMALL_LETTERS,
           "75/11 ballpoint", "Hoop only the stabilizer and keep the back of the onesie out of the way.", 500, 5000, "#f3ead9"),
    Fabric("performance", "Sports / stretchy", 0.23, 0.44, 0.40, (45, -45), 1.5, "contour+zigzag", 1.3, 6, 7, "Mesh cut-away, 2 layers", "",
           "70/10 ballpoint", "Do not stretch it at all. Small, open designs work best.", 550, 8000, "#8fa3b8"),
    Fabric("minky", "Minky / plush", 0.20, 0.40, 0.40, (45, -45), 1.2, "contour+zigzag", 2.0, 7, 10, CUT_AWAY, FILM, "75/11 ballpoint",
           "Hoop only the stabilizer and stick the fabric on top. Do not iron.", 500, 12000, "#e8d5d8"),
    Fabric("felt", "Felt", 0.22, 0.42, 0.20, (90,), 0.6, "center", 1.0, 7, 6, TEAR_AWAY, "", "75/11 sharp",
           "Hoop flat. Lay thick felt on top of hooped stabilizer.", 600, 14000, "#d9c9b4"),
    Fabric("linen", "Linen", 0.21, 0.42, 0.20, (90,), 0.6, "center", 1.0, 7, 6, "Tear-away, 2 layers", "", "80/12 embroidery",
           "Wash it first. Hoop flat, not as tight as a drum.", 600, 12000, "#e3dac6"),
    Fabric("cap", "Soft cap / beanie", 0.21, 0.40, 0.30, (45, -45), 1.5, "contour+zigzag", 1.2, 6, 7, "Tear-away, 2 layers", "", "75/11 sharp",
           "Only soft caps fit a flat hoop. Keep the design below 45 mm high.", 500, 10000, "#6b7280"),
    Fabric("silk", "Silk / satin", 0.22, 0.44, 0.15, (90,), 0.7, "center", 1.0, 6, 6, "Tear-away, light, 2 layers", "", "75/11 sharp",
           "Needle holes stay forever, so test first. Avoid large areas.", 500, 8000, "#e9dfe6"),
    # The fabric of a tag is a piece of cotton on top of the film, so what is stitched on it gets the values for cotton
    Fabric("film", "Film only (lace, tags)", 0.20, 0.40, 0.20, (90,), 0.6, "center", 1.0, 7, 6, FILM + ", heavy, 2 layers", "", "75/11 embroidery",
           "Hoop only the film, tight as a drum. Pieces of fabric go on top when the machine stops.", 550, 60000, "#b4c2c6"),
]


def get_fabric(fabric_id: str) -> Fabric:
    return next((fabric for fabric in FABRICS if fabric.id == fabric_id), FABRICS[0])
