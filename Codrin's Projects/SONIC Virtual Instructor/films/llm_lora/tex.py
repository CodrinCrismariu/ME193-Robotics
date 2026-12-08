"""LaTeX-looking text without a LaTeX install: matplotlib mathtext (Computer Modern) -> SVG paths -> Manim SVGMobject.

    Tx(r"$\\mathrm{softmax}\\left(\\frac{QK^\\top}{\\sqrt{d}}\\right)V$", 1.2, YELLOW)
    Tx("plain words in Computer Modern", 0.8)

`size` 1.0 is roughly the height of a 3b1b body-text line. Renders are cached in films/llm_lora/tex_cache.
"""
import hashlib
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import rcParams
from matplotlib.figure import Figure
from manim import WHITE, SVGMobject, VGroup

rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10"],
                 "svg.fonttype": "path", "axes.unicode_minus": False, "svg.hashsalt": "film"})
CACHE = Path(__file__).resolve().parent / "tex_cache"
POINTS = 48
UNIT = 0.67  # scene units per 48 pt of font size at size 1.0


def svg(text):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / (hashlib.sha1(text.encode()).hexdigest()[:16] + ".svg")
    if not path.exists():
        fig = Figure(figsize=(1, 1))
        fig.patch.set_visible(False)
        fig.text(0, 0, text, fontsize=POINTS)
        fig.savefig(path, format="svg", bbox_inches="tight", pad_inches=0.0, transparent=True)
        # Blank glyphs (spaces) are written as paths without data, which Manim's SVG parser rejects: drop them.
        body = path.read_text(encoding="utf-8")
        for glyph in re.findall(r'<path id="([^"]+)"[^>]*?/>', body):
            if f'id="{glyph}" d=' not in body:
                body = re.sub(rf'<path id="{re.escape(glyph)}"[^>]*?/>\s*', "", body)
                body = re.sub(rf'<use xlink:href="#{re.escape(glyph)}"[^>]*?/>\s*', "", body)
        path.write_text(body, encoding="utf-8")
    return path


def Tx(text, size=1.0, color=WHITE, **kwargs):
    path = svg(text)
    mob = SVGMobject(str(path), height=None, width=None, **kwargs)  # native size: 1 unit per point
    mob.set_stroke(width=0).set_fill(color, 1)
    mob.scale(UNIT * size / POINTS)  # one scale for every string, so short glyphs keep their true size
    return mob
