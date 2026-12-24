# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""The catalogue: which embroidery fonts are offered.

This module needs only the standard library, because the installer reads the list of folders too.
"""

from dataclasses import dataclass, replace
from typing import List, Tuple


@dataclass(frozen=True)
class FontInfo:
    """A font as it is offered.  All heights are the height of a capital letter in mm."""
    # the folder of the font.  It is saved in projects.
    id: str
    name: str
    # words for the filter, separated by spaces
    styles: str
    # Below min the thin strokes get too narrow for 40 wt thread on cotton, above max the wide ones too loose
    min: float
    max: float
    # height of a capital letter at the original size of the font
    capital: float
    # a good size to start with
    size: float = 20.0
    # letters are joined like handwriting
    script: bool = False
    # looks good with single big letters
    monogram: bool = False
    capitals_only: bool = False
    # threads for one letter
    colors: int = 1
    # fonts with several colors: the color of the font which becomes the color of the text
    main_color: str = ""
    # the thread of the text until another one is chosen
    thread: str = "#000000"
    # better threads than the colors in the font: pairs of old and new color
    threads: Tuple[Tuple[str, str], ...] = ()
    note: str = ""
    # Only fonts which are made of nothing but single lines have this: the smallest, a good and the largest height with thick lines
    bold_sizes: Tuple[float, ...] = ()
    # the lines are thick and look as if they were stitched by hand, see hand_stitches.py
    bold: bool = False
    # punctuation and accents which the font doesn't have come from this one, "" for a usual one
    companion: str = ""

    def with_bold_lines(self) -> "FontInfo":
        """The same font with thick lines.  Other fonts stay as they are.  What thin lines need to be seen is not true for these."""
        if not self.bold_sizes:
            return self
        smallest, size, largest = self.bold_sizes
        return replace(self, min=smallest, size=size, max=largest, note="", bold=True, companion=LINE_COMPANION)


THIN_NOTE = "Single lines like fine handwriting. Pretty on smooth fabric, but it sinks into towels."
# has every sign and accent, all of them as single lines
LINE_COMPANION = "allegria20"

# None of them may ever go: a project with a font which isn't here can't be opened, see KNOWN_FONTS in library.py
FONTS: List[FontInfo] = [
    FontInfo("auberge_marif", "Auberge", "script", 12, 75, 33.8, 20, script=True, monogram=True),
    FontInfo("montecarlo", "Monte Carlo", "script", 16, 100, 29.0, 24, script=True, monogram=True),
    FontInfo("magnolia_KOR", "Magnolia", "script bold", 12, 60, 19.8, 20, script=True, monogram=True),
    FontInfo("stebor_AGS", "Bistro", "script bold", 11, 45, 19.8, 20, script=True, monogram=True),
    FontInfo("sacramarif", "Sacramento", "script line", 12, 40, 16.4, 24, script=True, monogram=True, note=THIN_NOTE, bold_sizes=(14, 20, 60)),
    FontInfo("nick_ainley", "Handwriting", "script line", 9, 40, 6.2, 20, script=True, monogram=True, note=THIN_NOTE, bold_sizes=(9, 14, 60),
             companion=LINE_COMPANION),
    FontInfo("monicha", "Monicha", "script", 14, 55, 20.7, 22, script=True, monogram=True),
    FontInfo("pacificlo", "Pacific", "script bold", 13, 55, 17.1, 20, script=True),
    FontInfo("chopin", "Chopin", "script", 20, 100, 40.2, 26, script=True, monogram=True),
    FontInfo("amitaclo", "Amita", "script", 10, 50, 22.4, 20, script=True),
    FontInfo("aventurina", "Aventurina", "script bold", 11, 50, 18.1, 20, script=True),
    FontInfo("allegria55", "Allegria", "script", 15, 100, 48.1, 22, script=True),
    FontInfo("mam_script", "Brush", "script", 12, 60, 22.7, 20, script=True),
    FontInfo("marifenda", "Marifenda", "script bold", 9, 55, 48.4, 20, script=True),
    FontInfo("digory_doodles_bean", "Doodles", "script", 13, 85, 18.3, 22, script=True),
    FontInfo("learning_curve", "School script", "script line kids", 14, 30, 16.7, 20, script=True, monogram=True,
             note="Single lines like the handwriting in school. It sinks into towels.", bold_sizes=(12, 16, 60)),
    FontInfo("allegria20", "Allegria line", "script line", 12, 34, 16.9, 20, script=True, monogram=True, note=THIN_NOTE, bold_sizes=(11, 16, 60)),
    FontInfo("ags_garamond_latin_grec", "Garamond italic", "serif classic", 11, 55, 19.2, 20, monogram=True),
    FontInfo("apex_simple_AGS", "Book", "serif classic", 10, 75, 32.8, 20, monogram=True),
    FontInfo("dejavufont", "Classic serif", "serif classic", 10, 65, 16.8, 20, monogram=True),
    FontInfo("venezia", "Venezia", "serif bold", 9, 50, 16.4, 20, monogram=True),
    FontInfo("violin_serif", "Violin", "serif", 14, 90, 29.1, 20, monogram=True),
    FontInfo("roman_ags", "Roman italic", "serif classic", 10, 55, 25.3, 20, monogram=True),
    FontInfo("caesarus_SC_FI", "Caesar", "serif classic", 10, 65, 25.4, 20, monogram=True,
             note="Lowercase letters look like small capitals."),
    FontInfo("barstitch_regular", "Simple block", "block", 9, 80, 24.2, 20, monogram=True),
    FontInfo("cyrillic", "Bold block", "block bold", 8, 40, 25.0, 20, monogram=True),
    FontInfo("bathaus_FI", "Modern round", "block", 8, 60, 30.4, 20, monogram=True),
    FontInfo("caffeine_KOR", "Caffeine", "block kids", 9, 55, 17.2, 20),
    FontInfo("dinomouse72", "Dino", "block kids", 8, 55, 18.0, 20),
    FontInfo("bluenesia_satin", "Blue lagoon", "block kids", 14, 55, 22.8, 22),
    FontInfo("tt_directors", "Tall block", "block bold", 14, 45, 18.3, 25, capitals_only=True),
    FontInfo("tt_masters", "Superhero", "block bold kids", 13, 35, 18.1, 20, capitals_only=True),
    FontInfo("geneva_simple", "Small print", "block small", 7, 28, 9.5, 10),
    FontInfo("glacial_tiny", "Tiny print", "block small", 6, 17, 5.6, 8,
             note="For the smallest text. Below 7 mm a thinner thread (60 wt) and a 65/9 needle look better."),
    FontInfo("pisankris", "Old English", "vintage serif", 12, 60, 24.1, 22, monogram=True),
    FontInfo("excalibur_KOR", "Groovy", "vintage bold", 13, 50, 17.2, 20),
    FontInfo("roaring_twenties_KOR", "Roaring twenties", "vintage", 12, 25, 15.0, 20, monogram=True),
    FontInfo("ambigue", "Seventies", "vintage bold", 14, 50, 24.3, 22),
    FontInfo("alchemy", "Alchemy", "vintage serif", 28, 80, 50.0, 40, monogram=True, note="The edges are rough on purpose."),
    FontInfo("western_light", "Western", "vintage multicolor", 27, 80, 53.9, 40, monogram=True, colors=2, main_color="#feb343"),
    FontInfo("chicken_little", "Storybook", "kids serif", 14, 55, 25.9, 22),
    FontInfo("paquerette", "Daisies", "kids", 24, 32, 26.3, 26, note="The letters are made of small flowers."),
    FontInfo("cherryforinkstitch", "Cherries", "kids multicolor", 37, 90, 46.7, 45, colors=3, main_color="#000000"),
    FontInfo("cats", "Cats", "kids", 30, 90, 42.4, 42),
    FontInfo("animals", "Animal alphabet", "kids multicolor cross-stitch", 65, 120, 71.8, 72, monogram=True, capitals_only=True,
             colors=5, main_color="#200416", note="A big cross stitch letter with an animal in up to 5 colors. One letter fills the hoop."),
    FontInfo("sunset", "Sunset stripes", "vintage multicolor", 27, 100, 54.7, 45, monogram=True, colors=3, main_color="#feb343"),
    FontInfo("barstitch_textured", "Outlined", "block bold multicolor", 20, 60, 38.1, 30, monogram=True, colors=2, main_color="#a8deeb"),
    FontInfo("magnolia_tamed", "Magnolia with shadow", "script bold multicolor", 16, 50, 30.2, 28, script=True,
             colors=2, main_color="#66ba49", thread="#66ba49"),
    FontInfo("precious", "Holly", "script multicolor", 27, 85, 34.1, 34, script=True,
             colors=3, main_color="#ff00ff", threads=(("#00ff00", "#2e7d32"),),
             note="The capital letters are decorated with holly, for Christmas."),
    FontInfo("mai_en_fleur", "Flowers", "multicolor", 80, 130, 100.4, 100, monogram=True,
             colors=12, main_color="#338000", thread="#338000", threads=(("#ffd5d5", "#ffaaaa"), ("#000000", "#800000")),
             note="A big letter made of flowers in up to 12 colors, so there are many thread changes. One letter fills the hoop."),
    FontInfo("initials_medium", "Elegant initials", "vintage", 42, 110, 60.3, 50, monogram=True, capitals_only=True),
    FontInfo("emilio_20_simple", "College", "serif bold", 12, 100, 41.6, 40, monogram=True, capitals_only=True),
    FontInfo("emilio_20", "Varsity", "serif bold", 30, 100, 48.4, 45, monogram=True, capitals_only=True),
    FontInfo("emilio_20_bold", "Varsity outline", "serif outline", 30, 100, 48.6, 45, monogram=True, capitals_only=True),
    FontInfo("roman_ags_bicolor", "Illuminated", "serif multicolor", 14, 50, 25.3, 30, monogram=True,
             colors=2, main_color="#ff0000", threads=(("#00ff00", "#d9a441"),)),
    FontInfo("decadent_flowers_monogram", "Rose medallion", "multicolor", 50, 110, 120.1, 70, monogram=True, capitals_only=True,
             colors=2, main_color="#ed171f", note="The letter stays open in the middle of roses. Made for one letter."),
    FontInfo("apex_lake", "Framed initials", "multicolor vintage", 46, 100, 57.7, 58, monogram=True, capitals_only=True,
             colors=6, main_color="#000000", threads=(("#008000", "#2e7d32"),), note="Each letter has its own frame, in 6 colors."),
    FontInfo("abecedaire", "Sampler", "cross-stitch", 13, 28, 14.0, 14),
    FontInfo("eloquent", "Sampler script", "cross-stitch", 16, 36, 18.0, 18),
    FontInfo("jacquard_12", "Cross stitch gothic", "cross-stitch vintage", 22, 48, 24.0, 24, monogram=True),
    FontInfo("jersey_15", "Cross stitch block", "cross-stitch bold", 40, 90, 45.1, 45, monogram=True),
]

# Three letters which fill a circle.  This font has nothing else, so it isn't in the list.
CIRCLE_FONT = FontInfo("circular_3letters_monogram", "Circle", "monogram", 25, 120, 80)


def font_folders() -> List[str]:
    """The folders in fonts/src which the app needs."""
    return [info.id for info in (*FONTS, CIRCLE_FONT)]
