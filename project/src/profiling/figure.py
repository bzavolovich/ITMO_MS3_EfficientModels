"""Small SVG primitives shared by the benchmark figures. All coordinates are in px."""

from html import escape
from math import ceil, isfinite

INK = "#20272d"
BLUE = "#206d99"
SKY = "#99bfd5"
ORANGE = "#bd5d1b"
GREY = "#343f49"
GRID = "#e3e6e8"


def number(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",")


def scale(values, ticks):
    """Use the suggested range, expanding it for other devices or runs."""
    lower, upper = min(values), max(values)
    if not all(isfinite(v) and v >= 0 for v in values):
        raise ValueError("Expected finite, nonnegative measurements")
    lo, hi = ticks[0], ticks[-1]
    if lower >= lo and upper <= hi:
        return ticks
    step = ticks[1] - lo
    start = max(0, lo - ceil(max(0, lo - lower) / step) * step)
    step *= max(1, ceil((upper - start) / (step * (len(ticks) - 1))))
    return [round(start + i * step, 8) for i in range(len(ticks))]


class Figure:
    def __init__(self, width, height, title, description):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
            '<rect width="100%" height="100%" fill="white"/>',
            f'<g font-family="Arial, Helvetica, sans-serif" font-size="18" fill="{INK}">',
        ]

    def svg(self):
        return "\n".join(self.parts + ["</g></svg>", ""])

    def text(self, x, y, label, anchor="start", size=18, bold=False, color=INK):
        self.parts.append(
            f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(label))}</text>')

    def line(self, x, y, x2, y2, color=INK, width=1.4, dashed=False):
        style = ' stroke-dasharray="6 5"' if dashed else ""
        self.parts.append(f'<path d="M{x:g} {y:g}L{x2:g} {y2:g}" stroke="{color}" '
                          f'stroke-width="{width}"{style}/>')

    def rect(self, x, y, w, h, color, tip=""):
        label = f"<title>{escape(tip)}</title>" if tip else ""
        self.parts.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" '
                          f'fill="{color}">{label}</rect>')

    def marker(self, x, y, kind, tip=""):
        shape = (
            f'<circle r="7" fill="{GREY}"/>',
            f'<path d="M0 -9L8 6H-8Z" fill="{BLUE}"/>',
            f'<path d="M0 -9L9 0L0 9L-9 0Z" fill="{ORANGE}"/>',
        )[kind]
        self.parts.append(f'<g transform="translate({x:g} {y:g})"><title>{escape(tip)}</title>'
                          f'{shape}</g>')

    def panel(self, x, y, letter, name):
        self.text(x, y, letter, size=21, bold=True)
        self.text(x + 28, y, name, size=20)

    def axis(self, x, y, w, h, ticks):
        """Horizontal scale with outward ticks. Return the data-to-pixel mapping."""
        def position(value):
            return x + w * (value - ticks[0]) / (ticks[-1] - ticks[0])

        for tick in ticks:
            at = position(tick)
            if tick != ticks[0]:
                self.line(at, y, at, y + h, GRID, 1)
            self.line(at, y + h, at, y + h + 6)
            self.text(at, y + h + 27, f"{tick:g}".replace(".", ","), "middle", 17)
        self.line(x, y, x, y + h)
        self.line(x, y + h, x + w, y + h)
        return position

    def rows(self, x, positions, labels):
        for y, label in zip(positions, labels, strict=True):
            self.text(x - 14, y + 6, label, "end")

    def key(self, x, y, color, name):
        self.rect(x, y - 12, 23, 13, color)
        self.text(x + 31, y, name)

    def estimates(self, x, top, w, h, values, ticks, digits):
        """Each row is one configuration. A point encodes position, not bar length."""
        pos = self.axis(x, top, w, h, scale(values, ticks))
        for i, value in enumerate(values):
            at = pos(value)
            y = top + (i + 0.5) * h / len(values)
            label = number(value, digits)
            self.marker(at, y, i, label)
            if at > x + w - 77:
                self.text(at - 14, y + 6, label, "end")
            else:
                self.text(at + 14, y + 6, label)
