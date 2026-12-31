"""Animate how markerbpe tokenizes a sentence, next to standard BPE.

Draws docs/how-it-works.gif for the README. One sentence is tokenized by
standard byte-level BPE with GPT-4-style word rules, and then by markerbpe one
step at a time: the same word rules, a marker ^ for each word and ↑ for a
capital, ⇪ for a word in capitals, digits in threes from the right, line
breaks apart, and last the cut of every unit into the fewest vocabulary
entries. Between steps the boxes move, split and merge as the units change.

No token or unit in the picture is typed in by hand. The standard BPE row
comes from a Hugging Face tokenizer file; each markerbpe step shows the units
markerbpe itself makes with only the rules shown so far; the last row is the
markerbpe tokenizer's output; and the captions' claims about this sentence (the
same pieces, one shared entry for every form, the round trip) are checked
against both tokenizers before anything is drawn.

Run it from the repository root:

    uv run --group docs python dev/animate.py --tokenizer PATH/TO/markerbpe.json \
        --baseline PATH/TO/tokenizer.json

--tokenizer is a markerbpe tokenizer file; the README's GIF uses the 16,384-entry
tokenizer of the README's evaluation.
--baseline is the Hugging Face tokenizer.json of the standard BPE. The
README's GIF uses a byte-level BPE with OLMo 3's word rules, trained with
Hugging Face tokenizers on 1.2 GB of FineWeb-Edu and cut to its first 16,128
merges (16,384 entries).

The GIF goes to docs/how-it-works.gif unless --out says otherwise, and a PNG
of its last frame goes next to it. Fonts come from fontconfig (fc-match)
unless --font, --bold-font or --mono-font name font files; every character
is checked against the font that draws it, so a missing glyph stops the run
instead of showing up as a box.
"""

from __future__ import annotations

import argparse
import math
import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import NamedTuple

from PIL import Image, ImageDraw, ImageFont
from tokenizers import Tokenizer as HFTokenizer

import markerbpe
from markerbpe import _core
from markerbpe._tokenizer import readable

ROOT = Path(__file__).resolve().parents[1]
TEXT = "The NASA rover drove 12345 m.\nThe team cheered the news."

# How whitespace and markers are drawn inside boxes.
SHOWN = {" ": "␣", "\n": "↵"}
MARKS = "^↑⇪∅"
CASE_MARKS = "↑⇪"
LEGEND = (("↵", "line break"), ("␣", "space"), ("^", "word"), ("↑", "capital"),
          ("⇪", "all capitals"), ("∅", "no space"))

# The canvas in output pixels; frames are drawn SCALE times larger and reduced,
# which smooths the edges of boxes and letters.
W, H, SCALE = 960, 600, 2

# Colours.
BG = (246, 247, 250)
PANEL = (255, 255, 255)
PANEL_EDGE = (224, 228, 235)
INK = (28, 34, 46)
INK_SOFT = (76, 85, 100)
INK_FAINT = (150, 158, 172)
INK_BLANK = (118, 126, 140)  # the ␣ and ↵ inside boxes
MARK = (98, 66, 214)
KICKER = (112, 96, 186)
RING = (98, 66, 214)

# Sizes and places.
TOKEN_SIZE, INTRO_SIZE, NOTE_SIZE = 28, 34, 22
BOX_H, PAD, GAP, ROW_PITCH, RADIUS = 46, 9, 7, 56, 9
NOTE_H, NOTE_PAD, NOTE_GAP = 36, 7, 5
MARGIN = 36
PANEL_X, PANEL_W, PANEL_H = 24, W - 48, 160
PANEL_Y = {"A": 128, "B": 302}
NOTE_Y = {"A": 342, "B": 500}  # centre line of the notes under each panel
ROW_X, FIRST_ROW = 44, 42
INTRO_MIDDLE = 330  # the plain sentence of the first frame is centred on this line
LEGEND_Y = 584
DIM = 0.6  # how much of the standard BPE panel shows while markerbpe works


@dataclass(frozen=True)
class Look:
    """How a box is drawn: fill and edge as RGB plus opacity, dashed edge, focus ring."""

    fill: tuple = (255, 255, 255, 0.0)
    edge: tuple = (255, 255, 255, 0.0)
    dash: float = 0.0
    ring: float = 0.0


UNIT = Look(edge=(146, 156, 172, 1.0), dash=1.0)
UNIT_MARK = Look(fill=(242, 238, 254, 1.0), edge=(170, 150, 238, 1.0), dash=1.0)
TOKEN = Look(fill=(240, 243, 247, 1.0), edge=(192, 200, 213, 1.0))
TOKEN_MARK = Look(fill=(236, 231, 253, 1.0), edge=(170, 150, 238, 1.0))
SPACE_TOKEN = Look(fill=(253, 231, 231, 1.0), edge=(220, 112, 112, 1.0))
SHARED = Look(fill=(214, 242, 224, 1.0), edge=(46, 160, 92, 1.0))
ENTRY_LOOKS = (  # one per standard BPE entry of the highlighted word
    Look(fill=(254, 237, 200, 1.0), edge=(222, 154, 40, 1.0)),
    Look(fill=(218, 233, 252, 1.0), edge=(78, 142, 220, 1.0)),
    Look(fill=(249, 224, 241, 1.0), edge=(196, 92, 164, 1.0)),
    Look(fill=(220, 244, 244, 1.0), edge=(52, 156, 156, 1.0)),
)


# Fonts


def fc_match(pattern: str) -> str:
    """The font file fontconfig picks for a pattern."""
    try:
        found = subprocess.run(
            ["fc-match", "-f", "%{file}", pattern], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"fc-match {pattern!r} failed ({error}); name fonts with --font, "
                         "--bold-font and --mono-font") from None
    if not found:
        raise SystemExit(f"fc-match found no font for {pattern!r}")
    return found


def _ink(font: ImageFont.FreeTypeFont, char: str) -> bytes:
    image = Image.new("L", (120, 120))
    ImageDraw.Draw(image).text((60, 60), char, font=font, fill=255, anchor="mm")
    return image.tobytes()


class Fonts:
    """Font files by face ("sans", "bold", "mono"), at any size, with a glyph check."""

    def __init__(self, files: dict[str, str]) -> None:
        self.files = files
        self._loaded: dict[tuple[str, float], ImageFont.FreeTypeFont] = {}
        self._missing: dict[str, bytes] = {}
        self._has: dict[tuple[str, str], bool] = {}
        self._ink: dict[tuple[str, str], float] = {}
        mono = self.get("mono", 100)
        self.advance = mono.getlength("0") / 100  # cell width per pixel of size
        cap = -mono.getbbox("H", anchor="ls")[1]
        x_height = -mono.getbbox("x", anchor="ls")[1]
        self.middle = (cap + x_height) / 4 / 100  # baseline below a box's middle

    def get(self, face: str, size: float) -> ImageFont.FreeTypeFont:
        key = (face, round(size * 2) / 2)
        if key not in self._loaded:
            self._loaded[key] = ImageFont.truetype(self.files[face], key[1])
        return self._loaded[key]

    def has(self, face: str, char: str) -> bool:
        """Whether a face draws char itself rather than its missing-glyph box."""
        if char.isspace():
            return True
        if (face, char) not in self._has:
            font = self.get(face, 48)
            if face not in self._missing:
                self._missing[face] = _ink(font, "\U0010fffd")
            self._has[face, char] = _ink(font, char) != self._missing[face]
        return self._has[face, char]

    def face_for(self, char: str, role: str) -> str:
        """The face a cell is drawn in: markers bold, ↵ in the text face, the rest mono."""
        if role == "mark":
            order = ("bold", "mono", "sans")
        elif char == "↵":
            order = ("sans", "mono", "bold")
        else:
            order = ("mono", "sans", "bold")
        for face in order:
            if self.has(face, char):
                return face
        raise SystemExit(f"no font draws {char!r} (U+{ord(char):04X}); name one with --mono-font")

    def width(self, face: str, char: str, size: float) -> float:
        """The width of a cell: a mono advance, or the ink and a margin for other faces."""
        cell = self.advance * size
        if face == "mono":
            return cell
        if (face, char) not in self._ink:
            box = self.get(face, 100).getmask(char).getbbox()
            self._ink[face, char] = (box[2] - box[0]) / 100 if box else 0.0
        return max(cell, (self._ink[face, char] + 0.16) * size)

    def check(self, face: str, text: str) -> None:
        missing = sorted({c for c in text if not self.has(face, c)})
        if missing:
            shown = ", ".join(f"{c!r} (U+{ord(c):04X})" for c in missing)
            raise SystemExit(f"{self.files[face]} has no glyph for {shown}; pick another font")


# What is drawn: cells, boxes and the stages of the story


@dataclass(frozen=True)
class Cell:
    """One character as drawn, with the place in the text it comes from.

    key is ("text", i) for character i of the text, which a lowercase letter
    or a ^ standing for a space keeps, or ("mark", marker, i) for a marker
    that stands for no character.
    """

    key: tuple
    char: str
    role: str  # "text", "blank" (␣ and ↵) or "mark"

    @property
    def place(self) -> int:
        return self.key[1] if self.key[0] == "text" else self.key[2]


@dataclass
class Box:
    """A piece, unit or token: cells side by side."""

    cells: tuple[Cell, ...]
    entry: int | None = None  # vocabulary id, once the box is a token
    key: tuple = ()  # kept while the box keeps most of its cells (see link)

    @property
    def text(self) -> str:
        return "".join(cell.char for cell in self.cells)

    @property
    def span(self) -> tuple[int, int]:
        places = [cell.place for cell in self.cells]
        return min(places), max(places)


def role_of(char: str) -> str:
    return "mark" if char in MARKS else "blank" if char in SHOWN.values() else "text"


def cells_from(units: list[str], text: str) -> list[tuple[Cell, ...]]:
    """Match every character of the units to the place in text it comes from.

    Letters may be lowercase after ↑ and ⇪, and ^ takes the space in front of
    its word when there is one. A space no unit shows (the one between a word
    and a number) is skipped: the rules imply it.
    """

    def same(a: str, b: str) -> bool:  # a from the text, b from a unit (␣ is a space)
        return a == b or a.lower() == b or (a == " " and b == "␣")

    out, at = [], 0
    for unit in units:
        cells = []
        for char in unit:
            if char in MARKS:
                if char == "^" and text.startswith(" ", at):
                    cells.append(Cell(("text", at), char, "mark"))
                    at += 1
                else:
                    cells.append(Cell(("mark", char, at), char, "mark"))
                continue
            while at < len(text) and not same(text[at], char) and text[at].isspace():
                at += 1
            if at >= len(text) or not same(text[at], char):
                raise SystemExit(f"cannot place {unit!r} in the text at character {at}")
            shown = SHOWN.get(char, char)
            cells.append(Cell(("text", at), shown, role_of(shown)))
            at += 1
        out.append(tuple(cells))
    if text[at:].strip():
        raise SystemExit(f"the units stop at character {at} of the text")
    return out


def plain(text: str) -> list[Box]:
    """The text itself: one box of all its characters, drawn without a box."""
    return [Box(tuple(Cell(("text", i), SHOWN.get(c, c), role_of(SHOWN.get(c, c)))
                      for i, c in enumerate(text)))]


def link(stages: list[list[Box]], name: str) -> None:
    """Give boxes keys: a box takes the key of the earlier box it shares most cells with."""
    made = 0
    earlier: list[Box] = []
    for boxes in stages:
        taken = set()
        for box in boxes:
            mine = {cell.key for cell in box.cells}
            best, most = None, 0
            for old in earlier:
                shared = len(mine & {cell.key for cell in old.cells})
                if old.key not in taken and shared > most:
                    best, most = old, shared
            if best is None:
                box.key = (name, made)
                made += 1
            else:
                box.key = best.key
                taken.add(best.key)
        earlier = boxes


def changes(old: list[Box], new: list[Box]) -> list[tuple[list[Box], list[Box]]]:
    """Where two stages differ: runs of old boxes and the new boxes they became.

    Boxes belong together when their places in the text overlap; a marker
    sits at the place of its word, and a box whose characters vanish stands
    alone.
    """
    tagged = sorted([(b.span, 0, b) for b in old] + [(b.span, 1, b) for b in new],
                    key=lambda item: (item[0][0], item[1]))
    groups: list[tuple[list[Box], list[Box], int]] = []
    end = -1
    for (start, stop), side, box in tagged:
        if start > end:
            groups.append(([], [], start))
        groups[-1][side].append(box)
        end = max(end, stop)
    return [(a, b) for a, b, _ in groups if [x.text for x in a] != [x.text for x in b]]


@dataclass
class Note:
    """A small worked example under a panel: boxes, a joiner, boxes, a remark."""

    left: list[tuple[str, Look]]
    joiner: str = ""
    right: list[tuple[str, Look]] = field(default_factory=list)
    remark: str = ""


class Item(NamedTuple):
    """One part of a note as laid out: a mini box, a joiner or a remark."""

    kind: str  # "box", "word" or "remark"
    text: str
    width: float
    look: Look | None = None
    widths: tuple = ()  # of a box's cells


@dataclass
class Panel:
    """One row of the comparison: the text as boxes (or plain), a label and a count."""

    boxes: list[Box]
    looks: dict = field(default_factory=dict)  # box key -> Look
    plain: bool = False
    label: str = ""
    count: str = ""
    dim: bool = False


@dataclass
class Stage:
    """One held frame of the animation and how to arrive at it."""

    kicker: str
    title: str
    caption: str
    hold: float  # seconds
    panels: dict  # "A" (standard BPE) and "B" (markerbpe) -> Panel
    enter: float = 0.8  # seconds of motion before the hold
    plan: dict = field(default_factory=dict)  # kind of change -> window of the motion
    intro: bool = False  # panel A is the plain sentence, large and centred
    notes: list = field(default_factory=list)
    notes_under: str = "B"
    legend: tuple = ()


# Drawables


@dataclass
class Rect:
    x: float
    y: float
    w: float
    h: float
    fill: tuple
    edge: tuple
    alpha: float = 1.0
    dash: float = 0.0
    ring: float = 0.0
    radius: float = RADIUS
    width: float = 1.5
    layer: int = 1
    members: tuple = ()  # keys of the glyphs inside, for boxes

    def draw(self, image: Image.Image, draw: ImageDraw.ImageDraw, fonts: Fonts) -> None:
        if self.w < 0.5 or self.alpha <= 0.004:
            return
        s = SCALE
        box = [self.x * s, self.y * s, (self.x + self.w) * s, (self.y + self.h) * s]
        radius = min(self.radius, self.w / 2, self.h / 2) * s
        width = max(1, round(self.width * s))
        if self.ring > 0.004:
            g = 4 * s
            halo = [box[0] - g, box[1] - g, box[2] + g, box[3] + g]
            strength = self.alpha * self.ring
            draw.rounded_rectangle(halo, radius + g, fill=rgba((*RING, 0.16), strength),
                                   outline=rgba((*RING, 0.45), strength), width=s)
        if self.fill[3] > 0:
            draw.rounded_rectangle(box, radius, fill=rgba(self.fill, self.alpha))
        if self.edge[3] > 0 and self.dash < 1:
            solid = rgba(self.edge, self.alpha * (1 - self.dash))
            draw.rounded_rectangle(box, radius, outline=solid, width=width)
        if self.edge[3] > 0 and self.dash > 0:
            dashed(draw, box, radius, rgba(self.edge, self.alpha * self.dash), width)


@dataclass
class Glyph:
    char: str
    face: str
    x: float  # centre
    y: float  # baseline
    size: float
    color: tuple
    alpha: float = 1.0
    layer: int = 2
    middle: float = 0.0  # the middle of the box or line it sits in
    half: float = 0.0  # half the width of its cell

    def draw(self, image: Image.Image, draw: ImageDraw.ImageDraw, fonts: Fonts) -> None:
        if self.alpha <= 0.004 or self.size < 1:
            return
        put_text(image, draw, (self.x * SCALE, self.y * SCALE), self.char,
                 fonts.get(self.face, self.size * SCALE), self.color, self.alpha, "ms")


@dataclass
class Text:
    text: str
    face: str
    x: float
    y: float
    size: float
    color: tuple
    anchor: str = "la"
    alpha: float = 1.0
    tracking: float = 0.0  # extra space between letters
    layer: int = 5

    def draw(self, image: Image.Image, draw: ImageDraw.ImageDraw, fonts: Fonts) -> None:
        if self.alpha <= 0.004:
            return
        font = fonts.get(self.face, self.size * SCALE)
        if not self.tracking:
            put_text(image, draw, (self.x * SCALE, self.y * SCALE), self.text, font, self.color,
                     self.alpha, self.anchor)
            return
        x = self.x * SCALE
        for char in self.text:
            put_text(image, draw, (x, self.y * SCALE), char, font, self.color, self.alpha,
                     self.anchor)
            x += font.getlength(char) + self.tracking * SCALE


def put_text(image: Image.Image, draw: ImageDraw.ImageDraw, xy: tuple, text: str,
             font: ImageFont.FreeTypeFont, color: tuple, alpha: float, anchor: str) -> None:
    """Draw text at an opacity (ImageDraw.text ignores the alpha of its fill)."""
    ink = tuple(round(c) for c in color[:3])
    if alpha >= 0.996:
        draw.text(xy, text, font=font, fill=ink, anchor=anchor)
        return
    left, top, right, bottom = draw.textbbox(xy, text, font=font, anchor=anchor)
    x0, y0, x1, y1 = math.floor(left), math.floor(top), math.ceil(right) + 1, math.ceil(bottom) + 1
    if x1 <= x0 or y1 <= y0:
        return
    mask = Image.new("L", (x1 - x0, y1 - y0))
    ImageDraw.Draw(mask).text((xy[0] - x0, xy[1] - y0), text, font=font, fill=round(255 * alpha),
                              anchor=anchor)
    image.paste(ink, (x0, y0, x1, y1), mask)


def rgba(color: tuple, alpha: float) -> tuple[int, int, int, int]:
    return (*(round(c) for c in color[:3]), round(255 * max(0.0, min(1.0, color[3] * alpha))))


def dashed(draw: ImageDraw.ImageDraw, box: list[float], radius: float, color: tuple,
           width: int) -> None:
    """A rounded rectangle with a dashed edge: solid corners, dashes along the sides."""
    x0, y0, x1, y1 = box
    half = width / 2
    for cx, cy, start in ((x0 + radius, y0 + radius, 180), (x1 - radius, y0 + radius, 270),
                          (x1 - radius, y1 - radius, 0), (x0 + radius, y1 - radius, 90)):
        draw.arc([cx - radius, cy - radius, cx + radius, cy + radius], start, start + 90,
                 fill=color, width=width)
    dash, gap = 7 * SCALE, 5 * SCALE
    sides = ((x0 + radius, y0 + half, x1 - radius, y0 + half),
             (x1 - half, y0 + radius, x1 - half, y1 - radius),
             (x0 + radius, y1 - half, x1 - radius, y1 - half),
             (x0 + half, y0 + radius, x0 + half, y1 - radius))
    for ax, ay, bx, by in sides:
        length = max(abs(bx - ax), abs(by - ay))
        count = int((length - gap) // (dash + gap))
        if count < 1:
            continue
        spare = (length - count * dash - (count + 1) * gap) / 2
        for k in range(count):
            a = spare + gap + k * (dash + gap)
            b = a + dash
            if ay == by:
                draw.line([ax + a, ay, ax + b, by], fill=color, width=width)
            else:
                draw.line([ax, ay + a, bx, ay + b], fill=color, width=width)


# Scenes: every drawable of one frame, by key


class Painter:
    """Turns stages into scenes and scenes into pictures."""

    def __init__(self, fonts: Fonts, legend: tuple = ()) -> None:
        self.fonts = fonts
        self.legend_order = legend  # every symbol the legend will show, in order

    def cell_color(self, cell: Cell, plain: bool) -> tuple[tuple, float]:
        if cell.role == "mark":
            return MARK, 1.0
        if cell.role == "blank":
            return INK_BLANK, 0.0 if (plain and cell.char == "␣") else 1.0
        return INK, 1.0

    def glyph(self, cell: Cell, x: float, baseline: float, size: float, alpha: float,
              plain: bool, layer: int = 2) -> Glyph:
        color, shown = self.cell_color(cell, plain)
        face = self.fonts.face_for(cell.char, cell.role)
        return Glyph(cell.char, face, x, baseline, size, color, alpha * shown, layer,
                     middle=baseline - self.fonts.middle * size)

    def widths(self, cells, size: float) -> list[float]:
        return [self.fonts.width(self.fonts.face_for(c.char, c.role), c.char, size) for c in cells]

    def lay_out(self, scene: dict, name: str, panel: Panel, x0: float, y0: float, size: float,
              alpha: float) -> None:
        """Lay out a panel's boxes (or plain text) from (x0, y0), one row per line."""
        f = self.fonts
        box_h = BOX_H * size / TOKEN_SIZE
        pitch = ROW_PITCH * size / TOKEN_SIZE
        pad, gap = (0, 0) if panel.plain else (PAD, GAP)
        x, y = x0, y0
        for box in panel.boxes:
            cells = box.cells
            widths = self.widths(cells, size)
            if not panel.plain:
                look = panel.looks.get(box.key, TOKEN)
                members = tuple(("cell", name, c.key) for c in cells)
                scene["box", name, box.key] = Rect(
                    x, y, sum(widths) + 2 * pad, box_h, look.fill, look.edge, alpha,
                    look.dash, look.ring, members=members)
            cx = x + pad
            for cell, width in zip(cells, widths, strict=True):
                g = self.glyph(cell, cx + width / 2, y + box_h / 2 + f.middle * size, size, alpha,
                               panel.plain)
                g.half = width / 2
                scene["cell", name, cell.key] = g
                cx += width
                if panel.plain and cell.char == "↵":
                    cx, y = x0, y + pitch
            x = cx + pad + gap
            if not panel.plain and cells[-1].char == "↵":
                x, y = x0, y + pitch

    def scene(self, stage: Stage) -> dict:
        f = self.fonts
        scene: dict = {}
        f.check("bold", stage.kicker + stage.title)
        f.check("sans", stage.caption)
        for face, line, size in (("bold", stage.kicker, 18), ("bold", stage.title, 30),
                                 ("sans", stage.caption, 23)):
            if f.get(face, size).getlength(line) > W - 2 * MARGIN:
                raise SystemExit(f"too long for one line: {line!r}")
        scene["kicker",] = Text(stage.kicker, "bold", MARGIN, 15, 18, KICKER, tracking=1.2)
        scene["title",] = Text(stage.title, "bold", MARGIN, 39, 30, INK)
        scene["caption",] = Text(stage.caption, "sans", MARGIN, 83, 23, INK_SOFT)
        for name, panel in stage.panels.items():
            if stage.intro and name == "A":
                lines, line = [], []
                for cell in (c for b in panel.boxes for c in b.cells):
                    line.append(cell)
                    if cell.char == "↵":
                        lines.append(line)
                        line = []
                lines.append(line)
                widest = max(sum(self.widths(line, INTRO_SIZE)) for line in lines)
                top = INTRO_MIDDLE - len(lines) * ROW_PITCH * INTRO_SIZE / TOKEN_SIZE / 2
                self.lay_out(scene, name, panel, (W - widest) / 2, top, INTRO_SIZE, 1.0)
                continue
            y = PANEL_Y[name]
            alpha = DIM if panel.dim else 1.0
            scene["panel", name] = Rect(PANEL_X, y, PANEL_W, PANEL_H, (*PANEL, 1.0),
                                        (*PANEL_EDGE, 1.0), radius=14, width=1.2, layer=0)
            f.check("bold", panel.label + panel.count)
            scene["label", name] = Text(panel.label, "bold", ROW_X, y + 8, 22, INK_SOFT,
                                        alpha=alpha, layer=1)
            if panel.count:
                scene["count", name] = Text(panel.count, "bold", PANEL_X + PANEL_W - 20, y + 7, 23,
                                            INK, anchor="ra", alpha=alpha, layer=1)
            self.lay_out(scene, name, panel, ROW_X, y + FIRST_ROW, TOKEN_SIZE, alpha)
        self.notes(scene, stage)
        self.legend(scene, stage.legend)
        return scene

    def notes(self, scene: dict, stage: Stage) -> None:
        """Worked examples in one centred line under a panel."""
        f = self.fonts
        middle = NOTE_Y[stage.notes_under]
        sizes = {"word": 22, "remark": 20}  # joiners and remarks, in the text face

        def mini(text: str, look: Look) -> Item:
            widths = self.widths([Cell((), c, role_of(c)) for c in text], NOTE_SIZE)
            return Item("box", text, sum(widths) + 2 * NOTE_PAD, look, tuple(widths))

        def words(kind: str, text: str) -> Item:
            f.check("sans", text)
            return Item(kind, text, f.get("sans", sizes[kind]).getlength(text))

        lines: list[list[Item]] = []
        for note in stage.notes:
            items = [mini(text, look) for text, look in note.left]
            items += [words("word", note.joiner)] if note.joiner else []
            items += [mini(text, look) for text, look in note.right]
            items += [words("remark", note.remark)] if note.remark else []
            lines.append(items)
        space = {"box": NOTE_GAP, "word": 10, "remark": 10}
        widths = [sum(i.width for i in items) + sum(space[i.kind] for i in items[1:])
                  for items in lines]
        if sum(widths) + 44 * (len(lines) - 1) > W - 2 * MARGIN:
            raise SystemExit(f"the notes of {stage.title!r} do not fit on one line")
        x = (W - sum(widths) - 44 * (len(lines) - 1)) / 2
        for n, items in enumerate(lines):
            for k, item in enumerate(items):
                if k:
                    x += space[item.kind]
                key = ("note", stage.kicker, stage.title, n, k, item.kind, item.text, item.look)
                if item.kind == "box":
                    look = item.look
                    scene[key] = Rect(x, middle - NOTE_H / 2, item.width, NOTE_H, look.fill,
                                      look.edge, dash=look.dash, radius=7, width=1.3, layer=3)
                    cx = x + NOTE_PAD
                    for j, (char, width) in enumerate(zip(item.text, item.widths, strict=True)):
                        scene[(*key, j)] = self.glyph(Cell((), char, role_of(char)), cx + width / 2,
                                                      middle + f.middle * NOTE_SIZE, NOTE_SIZE, 1.0,
                                                      False, layer=4)
                        cx += width
                else:
                    scene[key] = Text(item.text, "sans", x, middle, sizes[item.kind], INK_SOFT,
                                      anchor="lm", layer=4)
                x += item.width
            x += 44

    def legend(self, scene: dict, shown: tuple) -> None:
        """What the symbols mean, along the bottom; each item keeps its place."""
        x = MARGIN
        meaning = dict(LEGEND)
        for char in self.legend_order:
            words = meaning[char]
            role = role_of(char)
            face = self.fonts.face_for(char, role)
            color = MARK if role == "mark" else INK_FAINT
            self.fonts.check("sans", words)
            alpha = 1.0 if char in shown else 0.0
            scene["legend", char] = Text(char, face, x, LEGEND_Y, 24, color, anchor="ls",
                                         alpha=alpha)
            x += self.fonts.get(face, 24).getlength(char) + 6
            scene["legend", words] = Text(words, "sans", x, LEGEND_Y, 22, INK_SOFT, anchor="ls",
                                          alpha=alpha)
            x += self.fonts.get("sans", 22).getlength(words) + 28

    def picture(self, scene: dict) -> Image.Image:
        image = Image.new("RGB", (W * SCALE, H * SCALE), BG)
        draw = ImageDraw.Draw(image, "RGBA")
        for item in sorted(scene.values(), key=lambda e: e.layer):
            item.draw(image, draw, self.fonts)
        return image.reduce(SCALE)


# Motion between two scenes

# When each kind of change happens, as a window of the motion from 0 to 1.
PLAN = {"move": (0.0, 1.0), "split": (0.0, 1.0), "enter": (0.2, 1.0), "drop": (0.0, 0.55),
        "fold": (0.1, 0.9), "mark": (0.3, 1.0), "case": (0.1, 0.9), "morph": (0.1, 0.9),
        "panel": (0.2, 0.8), "out": (0.0, 0.3), "in": (0.2, 0.55), "note_out": (0.0, 0.3),
        "note_in": (0.65, 1.0), "legend": (0.45, 0.9), "ring_in": (0.6, 1.0),
        "ring_out": (0.0, 0.35), "hide": (0.0, 1.0)}
# Back to the first frame: boxes fade where they are, everything but the letters goes early.
BACK = {"collapse": False, "drop": (0.0, 0.3), "panel": (0.0, 0.4), "legend": (0.0, 0.3),
        "note_out": (0.0, 0.25), "hide": (0.0, 0.3)}
# Steps that add a marker in front of a word: make room first, then the marker fades in
# (^ drops in from just above its line).
MAKE_ROOM = {"move": (0.0, 0.55), "fold": (0.0, 0.5), "mark": (0.45, 0.8), "drop": (0.0, 0.3),
             "case": (0.5, 1.0)}


def ease(p: float) -> float:
    p = min(1.0, max(0.0, p))
    return 4 * p * p * p if p < 0.5 else 1 - (-2 * p + 2) ** 3 / 2


def overshoot(p: float) -> float:
    p = min(1.0, max(0.0, p))
    return 1 + 2.4 * (p - 1) ** 3 + 1.4 * (p - 1) ** 2


def lerp(a, b, p: float):
    if isinstance(a, tuple):
        return tuple(x + (y - x) * p for x, y in zip(a, b, strict=True))
    return a + (b - a) * p


def blend(a, b, p: float):
    """A drawable part way from a to b (same kind, same text)."""
    changed = {}
    for name in ("x", "y", "w", "h", "size", "alpha", "dash", "ring", "fill", "edge", "color"):
        if hasattr(a, name):
            changed[name] = lerp(getattr(a, name), getattr(b, name), p)
    return replace(b, **changed)


def kind_of(key: tuple, a, b) -> str:
    item = a or b
    if key[0] == "note":
        return "note_in" if b else "note_out"
    if key[0] == "legend":
        return "legend"
    if isinstance(item, Text):
        return "move" if a and b and a.text == b.text else ("in" if b else "out")
    if isinstance(item, Glyph):
        if a and b:
            if a.char == b.char:  # a glyph that stays, or one that fades out where it is
                return "hide" if a.alpha > 0.01 >= b.alpha else "move"
            if b.char == "^":
                return "fold"
            return "case" if a.char.lower() == b.char.lower() else "morph"
        if b:
            return "mark" if b.char == "^" else "case" if b.char in CASE_MARKS else "enter"
        return "drop"
    if key[0] != "box":
        return "panel" if not (a and b) else "move"
    if a and b:
        return "move"
    if b:
        marks = all(m[2][0] == "mark" and m[2][1] in CASE_MARKS for m in b.members)
        return "case" if marks else "split"
    return "drop"


def tween(a: dict, b: dict, t: float, plan: dict) -> dict:
    """The scene at time t (0 to 1) of the motion from scene a to scene b."""
    windows = {**PLAN, **plan}

    def progress(kind: str) -> float:
        start, stop = windows[kind]
        return min(1.0, max(0.0, (t - start) / (stop - start)))

    out = {}
    for key in list(a) + [k for k in b if k not in a]:
        old, new = a.get(key), b.get(key)
        kind = kind_of(key, old, new)
        p = progress(kind)
        e = ease(p)
        if old and new:
            if isinstance(new, Text) and old.text != new.text:
                out[(*key, "old")] = replace(old, alpha=old.alpha * (1 - ease(progress("out"))))
                out[key] = replace(new, alpha=new.alpha * ease(progress("in")))
            elif isinstance(new, Glyph) and old.char != new.char:
                # One letter fades into another while it moves; capitals also shrink.
                moved = blend(old, replace(new, char=old.char, face=old.face),
                              ease(progress("move")))
                shrink = 0.3 if kind == "case" else 0.0
                out[(*key, "old")] = replace(moved, char=old.char, face=old.face, color=old.color,
                                             alpha=old.alpha * (1 - e),
                                             size=moved.size * (1 - shrink * e))
                out[key] = replace(moved, char=new.char, face=new.face,
                                   color=lerp(old.color, new.color, e), alpha=new.alpha * e,
                                   size=moved.size * (1 - shrink * (1 - e)))
            elif kind == "hide":
                moved = blend(old, new, ease(progress("move")))
                out[key] = replace(moved, alpha=lerp(old.alpha, new.alpha, e))
            else:
                out[key] = blend(old, new, e)
        elif new:
            out[key] = arrive(key, new, a, p)
        else:
            out[key] = leave(key, old, b, p, plan.get("collapse", True))
        if isinstance(out[key], Rect):
            ring_a, ring_b = (old.ring if old else 0.0), (new.ring if new else 0.0)
            when = ease(progress("ring_in" if ring_b > ring_a else "ring_out"))
            out[key] = replace(out[key], ring=lerp(ring_a, ring_b, when))
    return out


def members_box(rect: Rect, scene: dict) -> tuple | None:
    """The box around a rect's glyphs as they are placed in another scene."""
    glyphs = [scene[m] for m in rect.members if m in scene and isinstance(scene[m], Glyph)]
    if not glyphs:
        return None
    x0 = min(g.x - g.half for g in glyphs)
    x1 = max(g.x + g.half for g in glyphs)
    h = rect.h * glyphs[0].size / TOKEN_SIZE
    return x0, glyphs[0].middle - h / 2, x1 - x0, h


def arrive(key: tuple, item, before: dict, p: float) -> object:
    e = ease(p)
    if isinstance(item, Rect) and key[0] == "box":
        start = members_box(item, before)
        x, y, w, h = start if start else (item.x + item.w / 2, item.y, 0.0, item.h)
        first = replace(item, x=x, y=y, w=w, h=h)
        return replace(blend(first, item, e), alpha=item.alpha * ease(min(1.0, 1.6 * p)))
    if isinstance(item, Glyph):
        if item.char == "^" and key[0] == "cell":
            return replace(item, y=item.y - 7 * (1 - overshoot(p)),
                           alpha=item.alpha * min(1.0, 2 * p))
    return replace(item, alpha=item.alpha * e)


def leave(key: tuple, item, after: dict, p: float, collapse: bool) -> object:
    e = ease(p)
    if isinstance(item, Rect) and key[0] == "box" and collapse:
        end = members_box(item, after)
        x, y, w, h = end if end else (item.x + item.w / 2, item.y, 0.0, item.h)
        return blend(item, replace(item, x=x, y=y, w=w, h=h, alpha=0.0), e)
    if isinstance(item, Glyph) and collapse and key[0] == "cell":
        return replace(item, alpha=item.alpha * (1 - e), size=item.size * (1 - 0.4 * e))
    return replace(item, alpha=item.alpha * (1 - e))


# The story


@dataclass(frozen=True)
class Step:
    rules: tuple
    title: str
    caption: str


STEPS = (
    Step((), "Markers for words ^ and capitals ↑",
         "^ starts each word and stands for the space between words; ↑ marks a capital."),
    Step(("upper-marker",), "Words in capitals ⇪",
         "A word of two or more capitals becomes ⇪ and the word in lowercase."),
    Step(("digits-right",), "Digits in threes, from the right",
         "{run} is cut as in {grouped}; standard BPE cuts it from the left: {left}."),
    Step(("newlines-apart",), "Line breaks after punctuation",
         "The line break after {before} becomes a unit of its own."),
)


# How a caption names the punctuation in front of a line break.
PUNCTUATION = {".": "the period", ",": "the comma", ":": "the colon", ";": "the semicolon",
               "!": "the exclamation mark", "?": "the question mark"}


def digit_groups(run: str, from_right: bool) -> list[str]:
    first = (len(run) % 3 or 3) if from_right else 3
    out, at = [run[:first]], first
    while at < len(run):
        out.append(run[at:at + 3])
        at += 3
    return out


def bare(text: str) -> str:
    """A box's text without markers and whitespace, lowercase: what word it spells."""
    return "".join(c for c in text if c not in MARKS and c not in SHOWN.values()).lower()


def spelled(n: int) -> str:
    return ("zero", "one", "two", "three", "four", "five", "six")[n] if n < 7 else str(n)


def implied(boxes: list[Box], text: str) -> str:
    """Why a space vanished: the rules imply it."""
    start, after = boxes[0].span[0], boxes[-1].span[1] + 1
    if text[start - 1:start].isalpha() and text[after:after + 1].isdigit():
        return "implied between a word and a number"
    return "implied"


def note_side(boxes: list[Box], looks: dict) -> list[tuple[str, Look]]:
    return [(box.text, replace(looks.get(box.key, TOKEN), ring=0.0)) for box in boxes]


def pick_notes(found: list[tuple[list[Box], list[Box]]], word: str, limit: int = 3):
    """A few changes worth showing: about the highlighted word first, one of each shape."""

    def shape(boxes: list[Box]) -> tuple:
        return tuple(re.sub(r"\d+", "0", re.sub(r"[^\W\d_]+", "a", b.text)) for b in boxes)

    def about(group) -> bool:
        return any(bare(b.text) == word for b in group[0] + group[1])

    seen, chosen = set(), []
    for group in sorted(found, key=lambda g: (not about(g), g[0][0].span[0] if g[0] else 0)):
        sig = (shape(group[0]), shape(group[1]))
        if sig not in seen:
            seen.add(sig)
            chosen.append(group)
    chosen = chosen[:limit]

    def order(group) -> tuple:
        cased = any(c in CASE_MARKS for b in group[1] for c in b.text)
        return (not group[1], cased, group[0][0].span[0] if group[0] else 0)

    return sorted(chosen, key=order)


def build_story(text: str, tokenizer_path: Path, baseline_path: Path) -> list[Stage]:
    """Tokenize the text both ways, check the claims, and lay out the stages."""
    hf = HFTokenizer.from_file(str(baseline_path))
    tok = markerbpe.load(tokenizer_path)

    # Standard BPE, and its first step: the word rules.
    pieces = _core.split(text)
    theirs = [text[a:b] for _, (a, b) in hf.pre_tokenizer.pre_tokenize_str(text)]
    if theirs != pieces:
        raise SystemExit("the baseline's word rules cut the text differently from markerbpe's")
    encoding = hf.encode(text, add_special_tokens=False)
    strings = [hf.decode([i]) for i in encoding.ids]
    base = [Box(c, entry=i)
            for c, i in zip(cells_from(strings, text), encoding.ids, strict=True)]

    # markerbpe: the word rules, each step's units, and the tokens.
    units = [[Box(c) for c in cells_from(pieces, text)]]
    steps, rules = [], []
    for step in STEPS:
        rules += step.rules
        found = markerbpe.Tokenizer(tok.pieces, rules=rules).units(text)
        boxes = [Box(c) for c in cells_from([readable(u) for u in found], text)]
        if [b.text for b in boxes] != [b.text for b in units[-1]]:
            units.append(boxes)
            steps.append(step)
    shown_units = markerbpe.Tokenizer(tok.pieces, rules=rules).units(text)
    if [readable(u) for u in tok.units(text)] != [readable(u) for u in shown_units]:
        raise SystemExit("this text needs a marker rule the animation does not show; pick another")
    ids = tok.encode(text)
    tokens = [Box(c, entry=i)
              for c, i in zip(cells_from(tok.tokenize(text), text), ids, strict=True)]
    if tok.decode(ids) != text or hf.decode(encoding.ids) != text:
        raise SystemExit("a tokenizer does not give the text back")

    link([base], "A")
    link([*units, tokens], "B")

    # The word to follow: the most frequent one, which must appear twice.
    counts = Counter(w.lower() for w in re.findall(r"[^\W\d_]+", text))
    word, times = counts.most_common(1)[0]
    if times < 2:
        raise SystemExit("the text needs a word that appears more than once")
    shared = {b.entry for b in tokens if b.text == "^" + word}
    if len(shared) != 1:
        raise SystemExit(f"markerbpe does not give {word!r} one entry here")
    shared_id = shared.pop()
    forms = [" " + word, word, word.capitalize(), word.upper()]
    their_ids = [hf.encode(form, add_special_tokens=False).ids for form in forms]
    if not all(shared_id in tok.encode(form) for form in forms):
        raise SystemExit(f"markerbpe does not share one entry for every form of {word!r}")
    if any(len(i) != 1 for i in their_ids) or len({i[0] for i in their_ids}) != len(forms):
        raise SystemExit(f"standard BPE does not give each form of {word!r} its own entry")
    shown_forms = ", ".join(f"'{f.replace(' ', '␣')}'" for f in forms[:-1]) + f" and '{forms[-1]}'"

    their_entries: dict[int, Look] = {}
    for box in base:
        if bare(box.text) == word and box.entry not in their_entries:
            their_entries[box.entry] = ENTRY_LOOKS[len(their_entries) % len(ENTRY_LOOKS)]

    def base_looks(spaces: bool) -> dict:
        looks = {}
        for box in base:
            if box.entry in their_entries:
                looks[box.key] = their_entries[box.entry]
            elif spaces and set(box.text) == {"␣"}:
                looks[box.key] = SPACE_TOKEN
            else:
                looks[box.key] = TOKEN
        return looks

    def unit_looks(boxes: list[Box], focus: set) -> dict:
        return {b.key: replace(UNIT_MARK if set(b.text) <= set(MARKS) else UNIT,
                               ring=1.0 if b.key in focus else 0.0) for b in boxes}

    def token_looks(focus: set) -> dict:
        looks = {}
        for b in tokens:
            if b.entry == shared_id:
                look = SHARED
            else:
                look = TOKEN_MARK if set(b.text) <= set(MARKS) else TOKEN
            looks[b.key] = replace(look, ring=1.0 if b.key in focus else 0.0)
        return looks

    base_label = f"Standard BPE (GPT-4-style word rules) · {hf.get_vocab_size():,} entries"
    ours_label = f"markerbpe · {len(tok):,} entries"
    n_steps = len(steps) + 2
    legend: list[str] = ["␣", "↵"]
    seen: set[str] = set()
    stages: list[Stage] = []

    stages.append(Stage(
        "HOW MARKERBPE WORKS", "One text, two tokenizers",
        "A tokenizer cuts text into tokens; each token is an entry of its vocabulary.",
        hold=2.6, enter=0.7, plan=BACK, intro=True, legend=("↵",) if "\n" in text else (),
        panels={"A": Panel(plain(text), plain=True)}))

    spaces = [b for b in base if set(b.text) == {"␣"}]
    notes = []
    if len(their_entries) > 1:
        firsts = [next(b for b in base if b.entry == e) for e in their_entries]
        notes.append(Note([(firsts[0].text, their_entries[firsts[0].entry])], "≠",
                          [(b.text, their_entries[b.entry]) for b in firsts[1:]],
                          "different entries"))
    if spaces:
        notes.append(Note([("␣", SPACE_TOKEN)], remark="a token for one space"))
    full_base = Panel(base, base_looks(spaces=False), label=base_label, count=f"{len(base)} tokens")
    stages.append(Stage(
        "STANDARD BPE", "Standard BPE",
        "Word rules cut the text, then BPE's merges cut each piece into entries.",
        hold=3.4, enter=1.1, legend=tuple(legend), notes=notes, notes_under="A",
        panels={"A": replace(full_base, looks=base_looks(spaces=True))}))

    dim_base = replace(full_base, dim=True)
    kicker = "MARKERBPE · STEP {} OF " + str(n_steps)
    first_caption = "markerbpe starts the same way: the same pieces as standard BPE."
    stages.append(Stage(
        kicker.format(1), "Word rules cut the text", first_caption, hold=0.25, enter=0.6,
        legend=tuple(legend),
        panels={"A": dim_base, "B": Panel(plain(text), plain=True, label=ours_label)}))
    covered = [(piece, [b for b in base if piece.span[0] <= b.span[0] <= piece.span[1]])
               for piece in units[0]]
    split_pieces = [(piece, parts) for piece, parts in covered if len(parts) > 1]
    notes = [Note([(piece.text, UNIT)], "→", [(b.text, TOKEN) for b in parts],
                  "what standard BPE does next")
             for piece, parts in split_pieces[:1]]
    stages.append(Stage(
        kicker.format(1), "Word rules cut the text", first_caption, hold=2.6, enter=0.8,
        legend=tuple(legend), notes=notes,
        panels={"A": dim_base,
                "B": Panel(units[0], unit_looks(units[0], set()), label=ours_label)}))

    for n, (step, boxes) in enumerate(zip(steps, units[1:], strict=True), start=2):
        found = changes(units[n - 2], boxes)
        chosen = pick_notes(found, word)
        focus = {b.key for _, new in found for b in new}
        if len(focus) > len(boxes) / 2:
            focus = {b.key for _, new in chosen for b in new}
        caption = step.caption
        if "{before}" in caption:
            before = next(old[0].text.rstrip("↵") for old, new in found if len(new) > len(old))
            caption = caption.format(before=PUNCTUATION.get(before, f"“{before}”"))
        if "{run}" in caption:
            run = next(r for r in re.findall(r"[0-9]+", text)
                       if digit_groups(r, True) != digit_groups(r, False))
            caption = caption.format(run=run, grouped=",".join(digit_groups(run, True)),
                                     left=" ".join(digit_groups(run, False)))
        before_looks = unit_looks(units[n - 2], set())
        after_looks = unit_looks(boxes, focus)
        notes = [Note(note_side(old, before_looks), "→", note_side(new, after_looks),
                      "" if new else implied(old, text)) for old, new in chosen]
        seen.update(c for box in boxes for c in box.text if c in MARKS)
        legend = [c for c, _ in LEGEND if c in seen or c in "␣↵"]
        marked = any(c in CASE_MARKS for _, new in found for b in new for c in b.text)
        plan = MAKE_ROOM if marked else {}
        stages.append(Stage(
            kicker.format(n), step.title, caption, hold=3.4 if n == 2 else 2.6,
            enter=1.4 if n == 2 else 0.8, plan=plan, legend=tuple(legend), notes=notes,
            panels={"A": dim_base, "B": Panel(boxes, after_looks, label=ours_label)}))

    found = changes(units[-1], tokens)
    focus = {b.key for _, new in found for b in new}
    before_looks, after_looks = unit_looks(units[-1], set()), token_looks(set())
    notes = [Note(note_side(old, before_looks), "→", note_side(new, after_looks))
             for old, new in pick_notes(found, word, limit=2)]
    times_shared = sum(b.entry == shared_id for b in tokens)
    notes.append(Note([("^" + word, SHARED)], remark=f"{spelled(times_shared)} times, one entry"))
    count = f"{len(tokens)} tokens"
    stages.append(Stage(
        kicker.format(n_steps), "The fewest entries for each unit",
        f"Each unit is cut into the fewest entries of the {len(tok):,}-entry vocabulary.",
        hold=3.2, enter=0.9, legend=tuple(legend), notes=notes,
        panels={"A": dim_base,
                "B": Panel(tokens, token_looks(focus), label=ours_label, count=count)}))

    firsts = [next(b for b in base if b.entry == e) for e in their_entries]
    final_notes = []
    if len(firsts) > 1:
        final_notes.append(Note([(b.text, their_entries[b.entry]) for b in firsts], "→",
                                [("^" + word, SHARED)],
                                f"one entry instead of {spelled(len(firsts))}"))
    stages.append(Stage(
        "SIDE BY SIDE", "Standard BPE and markerbpe",
        f"Markers cost tokens, but {shown_forms} now share one entry.",
        hold=5.5, enter=0.9, legend=tuple(legend), notes=final_notes,
        panels={"A": full_base,
                "B": Panel(tokens, token_looks(set()), label=ours_label, count=count)}))
    return stages


# Frames and the GIF


def frames(stages: list[Stage], painter: Painter, fps: int, stills: Path | None):
    """Every frame with its duration in ms, starting on the sentence, and the last held frame.

    Writes every held frame and the middle of every motion to stills, if given.
    """
    scenes = [painter.scene(stage) for stage in stages]
    step = round(1000 / fps / 10) * 10
    out: list[tuple[Image.Image, int]] = []
    for k, stage in enumerate(stages):
        before = scenes[k - 1]  # the first stage is reached from the last
        count = max(2, round(stage.enter * 1000 / step))
        for i in range(1, count):
            out.append((painter.picture(tween(before, scenes[k], i / count, stage.plan)), step))
            if stills and i == count // 2:
                out[-1][0].save(stills / f"{k:02d}a-motion.png")
        out.append((painter.picture(scenes[k]), round(stage.hold * 100) * 10))
        if stills:
            out[-1][0].save(stills / f"{k:02d}b-hold.png")
    # The first stage is reached from the last: start the GIF on its held frame.
    first = next(i for i, (_, ms) in enumerate(out) if ms > step)
    return out[first:] + out[:first], out[-1][0]


def write_gif(path: Path, shots: list[tuple[Image.Image, int]]) -> None:
    """Save frames with one shared palette, each frame only where it changed."""
    held = [image for image, ms in shots if ms > 100]
    moving = [image for image, ms in shots if ms <= 100][::4]
    sample = Image.new("RGB", (W, H * (len(held) + len(moving))))
    for k, image in enumerate(held + moving):
        sample.paste(image, (0, k * H))
    # 255 colours leave one palette slot free: with optimize, Pillow uses it to make the
    # pixels that did not change since the previous frame transparent. The colours of the
    # boxes and the text get a slot each, since a thin edge is too small for median cut.
    looks = (UNIT, UNIT_MARK, TOKEN, TOKEN_MARK, SPACE_TOKEN, SHARED, *ENTRY_LOOKS)
    exact = {BG, PANEL, PANEL_EDGE, INK, INK_SOFT, INK_FAINT, INK_BLANK, MARK, KICKER, RING}
    for look in looks:
        colors = [c[:3] for c in (look.fill, look.edge) if c[3] > 0]
        pairs = [(c, ground) for c in colors for ground in (BG, PANEL)]
        if len(colors) == 2:
            pairs.append((colors[0], colors[1]))  # the edge of a box blends into its fill
        exact.update(colors)
        for a, b in pairs:
            exact.update(tuple(round(a[i] * f + b[i] * (1 - f)) for i in range(3))
                         for f in (1 / 3, 2 / 3))
    free = 255 - len(exact)
    cut = sample.quantize(colors=free, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    colors = cut.getpalette()[: 3 * free]
    palette = Image.new("P", (1, 1))
    palette.putpalette(colors + [v for color in sorted(exact) for v in color])
    quantized = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image, _ in shots]
    quantized[0].save(path, save_all=True, append_images=quantized[1:], loop=0, optimize=True,
                      duration=[ms for _, ms in shots], disposal=1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tokenizer", type=Path, required=True, help="the markerbpe tokenizer file")
    parser.add_argument("--baseline", type=Path, required=True,
                        help="Hugging Face tokenizer.json of the standard BPE to compare with")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "how-it-works.gif",
                        help="where to write the GIF (default: docs/how-it-works.gif); "
                             "the last frame goes next to it as PNG")
    parser.add_argument("--text", default=TEXT, help="the sentence to tokenize")
    parser.add_argument("--fps", type=int, default=25, help="frames per second during motion")
    parser.add_argument("--font", help="font file for captions (default: fc-match Inter)")
    parser.add_argument("--bold-font", help="font file for titles and markers "
                                            "(default: fc-match Inter:semibold)")
    parser.add_argument("--mono-font",
                        help="font file for tokens (default: fc-match JetBrains Mono)")
    parser.add_argument("--stills", type=Path,
                        help="also save every held frame and the middle of every motion here")
    args = parser.parse_args(argv)

    stages = build_story(args.text, args.tokenizer, args.baseline)
    fonts = Fonts({
        "sans": args.font or fc_match("Inter"),
        "bold": args.bold_font or fc_match("Inter:semibold"),
        "mono": args.mono_font or fc_match("JetBrains Mono"),
    })
    if args.stills:
        args.stills.mkdir(parents=True, exist_ok=True)
    painter = Painter(fonts, stages[-1].legend)
    shots, last = frames(stages, painter, args.fps, args.stills)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_gif(args.out, shots)
    last.save(args.out.with_suffix(".png"), optimize=True)
    size = args.out.stat().st_size
    seconds = sum(ms for _, ms in shots) / 1000
    print(f"wrote {args.out} ({size / 1e6:.2f} MB, {W}x{H}, {len(shots)} frames, {seconds:.1f} s) "
          f"and {args.out.with_suffix('.png').name}")


if __name__ == "__main__":
    main()
