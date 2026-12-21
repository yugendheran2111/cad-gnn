"""2-D overlays (typography, panels, diagram, command bar, chart) drawn with Pillow.

All layout is specified in a 1920x1080 design space and scaled to the output size, so the
preview and final renders have identical composition. Each element is drawn on its own
transparent layer and composited with its own opacity, which gives clean fades.
Important text stays inside a 7 % safe margin.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
SAFE_X, SAFE_Y = round(0.07 * W), round(0.07 * H)      # 134, 76
NAVY = (7, 13, 27)
PANEL = (13, 22, 42)
PANEL_EDGE = (44, 62, 98)
CYAN = (56, 189, 248)
WHITE = (241, 245, 249)
MUTED = (148, 163, 184)
DIM = (100, 116, 139)
AMBER = (251, 191, 36)

_FONT_CACHE: dict[tuple[bool, int], ImageFont.FreeTypeFont] = {}


def _font_path(bold: bool) -> str:
    names = (["segoeuib.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"])
    for n in names:
        p = Path("C:/Windows/Fonts") / n
        if p.exists():
            return str(p)
    import matplotlib

    return str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" /
               ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"))


def font(size: float, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = (bold, max(int(round(size)), 6))
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(_font_path(bold), key[1])
    return _FONT_CACHE[key]


class Canvas:
    """A frame being decorated. Coordinates are in 1920x1080 design units."""

    def __init__(self, frame: np.ndarray) -> None:
        self.img = Image.fromarray(frame).convert("RGBA")
        self.s = self.img.width / W

    def px(self, v: float) -> int:
        return int(round(v * self.s))

    def xy(self, x: float, y: float) -> tuple[int, int]:
        return self.px(x), self.px(y)

    @contextmanager
    def layer(self, opacity: float = 1.0) -> Iterator[ImageDraw.ImageDraw]:
        lay = Image.new("RGBA", self.img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(lay)
        yield draw
        if opacity < 0.999:
            a = np.asarray(lay).copy()
            a[..., 3] = (a[..., 3].astype(np.float32) * max(opacity, 0.0)).astype(np.uint8)
            lay = Image.fromarray(a)
        if opacity > 0.002:
            self.img.alpha_composite(lay)

    def result(self) -> np.ndarray:
        return np.asarray(self.img.convert("RGB"))

    # ------------------------------------------------------------------ primitives
    def text(self, d: ImageDraw.ImageDraw, x: float, y: float, s: str, size: float,
             fill=WHITE, bold: bool = False, anchor: str = "la") -> None:
        d.text(self.xy(x, y), s, font=font(size * self.s, bold), fill=fill, anchor=anchor)

    def text_width(self, s: str, size: float, bold: bool = False) -> float:
        return font(size, bold).getlength(s)

    def panel(self, d: ImageDraw.ImageDraw, box: Sequence[float], radius: float = 18,
              fill=PANEL, outline=PANEL_EDGE, alpha: int = 235, width: float = 2) -> None:
        x0, y0, x1, y1 = box
        d.rounded_rectangle((*self.xy(x0, y0), *self.xy(x1, y1)), radius=self.px(radius),
                            fill=(*fill, alpha), outline=(*outline, 255),
                            width=max(1, self.px(width)))

    def scrim(self, opacity: float, side: str = "left", extent: float = 0.55) -> None:
        """A soft gradient that keeps text readable over the 3-D view."""
        if opacity <= 0.002:
            return
        w, h = self.img.size
        ramp = np.clip(1 - np.linspace(0, 1, int(w * extent)) ** 1.6, 0, 1)
        a = np.zeros((h, w), np.float32)
        if side == "left":
            a[:, :len(ramp)] = ramp
        else:
            a[:, w - len(ramp):] = ramp[::-1]
        lay = np.zeros((h, w, 4), np.uint8)
        lay[..., :3] = NAVY
        lay[..., 3] = (a * 200 * opacity).astype(np.uint8)
        self.img.alpha_composite(Image.fromarray(lay))


# ------------------------------------------------------------------------ elements
def caption(c: Canvas, title: str, sub: str | None, opacity: float, *,
            x: float = SAFE_X, y: float = H - SAFE_Y - 112, size: float = 54,
            sub_size: float = 34, rise: float = 0.0) -> None:
    """A two-line caption anchored bottom-left inside the safe area."""
    if opacity <= 0.002:
        return
    dy = 18 * (1 - rise)
    with c.layer(opacity) as d:
        c.text(d, x, y + dy, title, size, WHITE, bold=True)
        if sub:
            c.text(d, x, y + dy + size * 1.22, sub, sub_size, MUTED)


def accent_rule(c: Canvas, x: float, y: float, length: float, opacity: float) -> None:
    with c.layer(opacity) as d:
        d.rounded_rectangle((*c.xy(x, y), *c.xy(x + length, y + 6)), radius=c.px(3),
                            fill=(*CYAN, 255))


def stat_chips(c: Canvas, items: Sequence[tuple[str, str]], x: float, y: float,
               opacity: Sequence[float]) -> None:
    """Large number + small label chips, e.g. ("61", "faces")."""
    cx = x
    for (num, label), op in zip(items, opacity, strict=True):
        wn = c.text_width(num, 58, True)
        wl = c.text_width(label, 28)
        w = max(wn, wl) + 56
        if op > 0.002:
            with c.layer(op) as d:
                c.panel(d, (cx, y, cx + w, y + 128), radius=16)
                c.text(d, cx + 28, y + 16, num, 58, CYAN, bold=True)
                c.text(d, cx + 28, y + 86, label, 28, MUTED)
        cx += w + 22


def tag(c: Canvas, x: float, y: float, s: str, opacity: float, colour=CYAN) -> None:
    """A small label tag with a leader dot at a projected 3-D point."""
    if opacity <= 0.002:
        return
    tw = c.text_width(s, 26, True)
    with c.layer(opacity) as d:
        d.ellipse((*c.xy(x - 6, y - 6), *c.xy(x + 6, y + 6)), fill=(*colour, 255))
        bx, by = x + 16, y - 46
        d.line((*c.xy(x, y), *c.xy(bx, by + 34)), fill=(*colour, 220), width=c.px(2))
        c.panel(d, (bx, by, bx + tw + 28, by + 40), radius=10, outline=colour, alpha=230)
        c.text(d, bx + 14, by + 20, s, 26, WHITE, bold=True, anchor="lm")


def legend(c: Canvas, entries: Sequence[tuple[str, tuple[int, int, int], int]], x: float,
           y: float, opacity: float, title: str | None = None) -> None:
    if opacity <= 0.002:
        return
    row = 50
    width = max(c.text_width(n, 30) for n, _, _ in entries) + 200
    h = len(entries) * row + (64 if title else 24)
    with c.layer(opacity) as d:
        c.panel(d, (x, y, x + width, y + h), radius=16)
        yy = y + 18
        if title:
            c.text(d, x + 24, yy, title, 24, MUTED, bold=True)
            yy += 46
        for name, col, count in entries:
            d.rounded_rectangle((*c.xy(x + 24, yy + 6), *c.xy(x + 50, yy + 32)),
                                radius=c.px(6), fill=(*col, 255))
            c.text(d, x + 66, yy + 19, name, 30, WHITE, anchor="lm")
            c.text(d, x + width - 24, yy + 19, str(count), 30, MUTED, bold=True, anchor="rm")
            yy += row


def heat_strip(c: Canvas, values: np.ndarray, x: float, y: float, cell: float, height: float,
               colour: tuple[int, int, int], opacity: float, reveal: float = 1.0,
               label: str | None = None) -> None:
    """Real numbers as a compact strip of cells: brightness = |value| (clipped), sign = tint."""
    if opacity <= 0.002:
        return
    v = np.asarray(values, float)
    mag = np.clip(np.abs(v) / (np.percentile(np.abs(v), 95) + 1e-9), 0, 1)
    shown = int(np.ceil(reveal * len(v)))
    with c.layer(opacity) as d:
        if label:
            c.text(d, x, y - 34, label, 24, MUTED)
        for i in range(shown):
            m = mag[i]
            base = np.array(colour if v[i] >= 0 else (148, 163, 184), float)
            col = tuple(int(round(PANEL[k] + (base[k] - PANEL[k]) * (0.18 + 0.82 * m)))
                        for k in range(3))
            x0 = x + i * cell
            d.rectangle((*c.xy(x0, y), *c.xy(x0 + cell - 3, y + height)), fill=(*col, 255))


def arrow(d: ImageDraw.ImageDraw, c: Canvas, x0: float, y0: float, x1: float, y1: float,
          fill, width: float = 4) -> None:
    d.line((*c.xy(x0, y0), *c.xy(x1 - 12, y1)), fill=fill, width=c.px(width))
    d.polygon([c.xy(x1, y1), c.xy(x1 - 16, y1 - 10), c.xy(x1 - 16, y1 + 10)], fill=fill)


def architecture(c: Canvas, x: float, y: float, active: int, opacity: float,
                 dims: dict[str, int], params: int) -> None:
    """Compact model diagram; ``active`` = 0 encoder, 1..3 GINEConv layer, 4 head, -1 none."""
    if opacity <= 0.002:
        return
    boxes = [("Input", f"{dims['node']} features"), ("Encoder", f"{dims['hidden']}-d"),
             ("GINEConv 1", ""), ("GINEConv 2", ""), ("GINEConv 3", ""),
             ("Head", f"{dims['classes']} classes")]
    bw, gap, bh = 186, 30, 84
    with c.layer(opacity) as d:
        c.panel(d, (x - 24, y - 60, x + 6 * bw + 5 * gap + 24, y + bh + 104), radius=18,
                alpha=225)
        c.text(d, x, y - 44, f"FaceGINE  ·  {params:,} trainable parameters", 26, WHITE,
               bold=True)
        for i, (t, s) in enumerate(boxes):
            bx = x + i * (bw + gap)
            on = (active == i - 1) if 2 <= i <= 4 else (active == 0 and i == 1) or \
                 (active == 4 and i == 5)
            fill = (20, 52, 82) if on else (20, 30, 54)
            outline = CYAN if on else PANEL_EDGE
            d.rounded_rectangle((*c.xy(bx, y), *c.xy(bx + bw, y + bh)), radius=c.px(12),
                                fill=(*fill, 255), outline=(*outline, 255),
                                width=c.px(3 if on else 2))
            c.text(d, bx + bw / 2, y + (30 if s else bh / 2), t, 25, WHITE if on else MUTED,
                   bold=True, anchor="mm")
            if s:
                c.text(d, bx + bw / 2, y + 60, s, 22, MUTED, anchor="mm")
            if i < len(boxes) - 1:
                arrow(d, c, bx + bw + 3, y + bh / 2, bx + bw + gap - 2, y + bh / 2,
                      (*DIM, 255), 3)
            if 2 <= i <= 4:
                d.line((*c.xy(bx + bw / 2, y + bh + 40), *c.xy(bx + bw / 2, y + bh + 14)),
                       fill=(*AMBER, 255), width=c.px(3))
                d.polygon([c.xy(bx + bw / 2, y + bh + 4), c.xy(bx + bw / 2 - 8, y + bh + 18),
                           c.xy(bx + bw / 2 + 8, y + bh + 18)], fill=(*AMBER, 255))
        c.text(d, x + 2 * (bw + gap), y + bh + 62,
               f"edge features ({dims['edge']}) enter every message-passing block", 22,
               AMBER)


def command_bar(c: Canvas, typed: str, caret: bool, response: str | None,
                count: int | None, opacity: float, y: float = H - SAFE_Y - 112) -> None:
    if opacity <= 0.002:
        return
    x0, x1 = SAFE_X, W - SAFE_X
    with c.layer(opacity) as d:
        c.panel(d, (x0, y, x1, y + 84), radius=16, outline=CYAN if typed else PANEL_EDGE,
                alpha=240)
        c.text(d, x0 + 30, y + 42, "Ask", 28, MUTED, bold=True, anchor="lm")
        tx = x0 + 110
        c.text(d, tx, y + 42, typed, 34, WHITE, anchor="lm")
        if caret:
            cx = tx + c.text_width(typed, 34)
            d.rectangle((*c.xy(cx + 4, y + 22), *c.xy(cx + 7, y + 62)), fill=(*CYAN, 255))
        if count is not None:
            label = f"{count} faces"
            w = c.text_width(label, 30, True) + 44
            d.rounded_rectangle((*c.xy(x1 - 24 - w, y + 18), *c.xy(x1 - 24, y + 66)),
                                radius=c.px(12), fill=(*CYAN, 255))
            c.text(d, x1 - 24 - w / 2, y + 42, label, 30, NAVY, bold=True, anchor="mm")
        if response:
            c.text(d, x0 + 6, y + 112, response, 27, MUTED)


def bar_chart(c: Canvas, items: Sequence[tuple[str, float, bool]], x: float, y: float,
              width: float, grow: Sequence[float], opacity: float) -> None:
    """Horizontal bars on a true zero-based 0..1 scale."""
    if opacity <= 0.002:
        return
    label_w, row = 400, 118
    plot_w = width - label_w - 150
    with c.layer(opacity) as d:
        for k in range(0, 11, 2):
            gx = x + label_w + plot_w * k / 10
            d.line((*c.xy(gx, y - 16), *c.xy(gx, y + row * len(items) - 30)),
                   fill=(*PANEL_EDGE, 200), width=c.px(1))
            c.text(d, gx, y + row * len(items) - 14, f"{k / 10:.1f}", 24, DIM, anchor="ma")
        for i, (name, val, hi) in enumerate(items):
            yy = y + i * row
            c.text(d, x + label_w - 28, yy + 34, name, 34, WHITE if hi else MUTED,
                   bold=hi, anchor="rm")
            g = float(np.clip(grow[i], 0, 1))
            bx1 = x + label_w + plot_w * val * g
            col = CYAN if hi else (71, 85, 105)
            d.rounded_rectangle((*c.xy(x + label_w, yy + 6), *c.xy(max(bx1, x + label_w + 2),
                                                                    yy + 62)),
                                radius=c.px(6), fill=(*col, 255))
            if g > 0.05:
                c.text(d, bx1 + 20, yy + 34, f"{val * g:.3f}", 38, WHITE if hi else MUTED,
                       bold=True, anchor="lm")
