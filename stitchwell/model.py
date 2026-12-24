# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

"""The project: everything the user has decided.  It is plain JSON, so the web page and saved files use the same thing.

All lengths are millimeters.  The origin is the center of the hoop, x points to the right and y points down.
"""

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional, Type, TypeVar
from uuid import uuid4

T = TypeVar('T')


def _from_dict(cls: Type[T], data: Optional[Dict[str, Any]]) -> T:
    """Ignores what this version doesn't know, so files of a newer version can be opened."""
    names = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    return cls(**{key: value for key, value in (data or {}).items() if key in names})


@dataclass
class Hoop:
    id: str = "5x7"
    name: str = "5 × 7 in"
    width: float = 130.0
    height: float = 180.0


HOOPS = [Hoop(), Hoop("4x4", "4 × 4 in", 100.0, 100.0)]


@dataclass
class Item:
    """Something in the hoop.  Items are stitched from the first to the last one, if colors are not sorted."""

    # "picture" (is converted to stitches), "design" (an embroidery file) or "text"
    type: str = "design"
    id: str = field(default_factory=lambda: uuid4().hex[:10])
    name: str = ""
    # id of an uploaded file (pictures and designs)
    file: str = ""
    # the center of the item
    x: float = 0.0
    y: float = 0.0
    rotation: float = 0.0
    mirrored: bool = False
    # The width on the fabric before rotation.  0: the natural size.  Text uses its height setting instead.
    width: float = 0.0
    hidden: bool = False
    # the thread for each original color of the item: {"#ff0000": "#c70156"}.  None: do not stitch this color.
    colors: Dict[str, Optional[str]] = field(default_factory=dict)
    # what somebody has written about the stops for these colors, for example which fabric comes next: {"#ff0000": "gingham, not the cream"}
    notes: Dict[str, str] = field(default_factory=dict)
    # settings for this type of item, see PictureSettings and TextSettings
    settings: Dict[str, Any] = field(default_factory=dict)
    # For something on an applique: the step of the applique before which it is stitched.  None: this is found out.
    before_step: Optional[int] = None

    def key_of(self, color: str) -> Optional[str]:
        """The entry of colors for a color of the original, None: it keeps its own thread.  When several steps of an applique have the same
        color, each of them has a name of its own like "#ffffff/2".  An entry for "#ffffff" is for all of them."""
        return next((key for key in (color, color.partition("/")[0]) if key in self.colors), None)

    def note_of(self, color: str) -> str:
        """The note about a color of the original, or "".  As with threads, one for "#ffffff" is for all steps with this color."""
        return self.notes.get(color, self.notes.get(color.partition("/")[0], ""))


@dataclass
class PictureSettings:
    # "filled": areas of color, "outline": only the lines, "sketch": a photo drawn with thread
    style: str = "filled"
    color_count: int = 6
    # "auto", "remove" or "keep"
    background: str = "auto"
    # 0: big simple shapes ... 1: as much detail as thread can show
    detail: float = 0.5
    # part of the picture which is used: left, top, right, bottom (0...1)
    crop: Optional[List[float]] = None
    # add a satin border around the whole picture
    border: bool = False
    # the direction of the stitches for areas of a color, in degrees: {"#ff0000": 45}
    angles: Dict[str, float] = field(default_factory=dict)


@dataclass
class TextSettings:
    text: str = ""
    # see fonts.py, "" is the first one.  A project with a font which isn't there is not opened.
    font: str = ""
    # height of a capital letter, of the biggest one in a monogram
    height: float = 20.0
    # mm which are added between the letters
    letter_spacing: float = 0.0
    # distance between lines compared to the one of the font
    line_spacing: float = 1.0
    # "left", "center" or "right": how several lines are aligned
    align: str = "center"
    # "straight", "arch" or "valley"
    curve: str = "straight"
    # 0: nearly straight ... 1: half a circle
    curve_amount: float = 0.5
    # "none", "classic" (the last name is in the middle and bigger), "same", "single", "pair" (with &) or "circle"
    monogram: str = "none"
    # "none", "circle", "double", "diamond", "laurel" or "scallop"
    frame: str = "none"
    # a monogram of small letters, if the font has some
    small_letters: bool = False
    # "thin", or "bold": thick stitches as if made by hand.  Only for fonts of single lines, see bold_sizes in fonts.py.
    line: str = "thin"


@dataclass
class Project:
    name: str = "Untitled"
    id: str = field(default_factory=lambda: uuid4().hex)
    hoop: Hoop = field(default_factory=Hoop)
    fabric: str = "cotton"
    fabric_color: str = "#e6e2d9"
    # stitch the same colors together as far as the design still looks the same
    sort_colors: bool = True
    # "exact", "close" or "similar": which colors of different items are stitched with the same thread
    share_threads: str = "close"
    items: List[Item] = field(default_factory=list)
    version: int = 1

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Project':
        project = _from_dict(cls, data)
        project.hoop = _from_dict(Hoop, data.get('hoop'))
        project.items = [_from_dict(Item, item) for item in data.get('items', [])]
        return project

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def picture_settings(item: Item) -> PictureSettings:
    return _from_dict(PictureSettings, item.settings)


def text_settings(item: Item) -> TextSettings:
    return _from_dict(TextSettings, item.settings)
