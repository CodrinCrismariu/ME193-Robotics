"""Inside Chris's brain: how the Uno Q's language model works and how LoRA fine-tuned it. 3b1b-style Manim film.

Narrated by Codrin's recording (films/llm_lora/voice/voiceover.wav). Animations wait on Whisper word times
(films/llm_lora/voice/timing.json, from `python -m films.llm_lora.transcribe`). Render from films/llm_lora/:

    ../explainer/.venv/Scripts/python -m manim -qh --media_dir <outside the project path> llm_film.py LLMFilm
"""
import json
from pathlib import Path

import numpy as np
from manim import *

from tex import Tx

HERE = Path(__file__).resolve().parent
VOICE = HERE / "voice"
TIMING = json.loads((VOICE / "timing.json").read_text())
WORDS = [(w[0].strip(".,:;!?\"'%"), w[1]) for w in TIMING["words"]]
MONO = "Consolas"
config.background_color = "#000000"

# Real LFM2.5 tokenizer pieces and IDs for the example request (looked up in chris-v1's GGUF vocabulary).
TOKENS = ["Hey", " Chris", ",", " bow", ",", " and", " then", " explain", " torque", "."]
IDS = [50471, 16266, 521, 9063, 521, 810, 1757, 7487, 45792, 523]
ATTENTION_LAYERS = {2, 5, 8, 10, 12, 14}  # 0-based; the other 10 of the 16 blocks are short convolutions
RNG = np.random.default_rng(193)


def code(text, size=24, color=WHITE):
    return Text(text, font=MONO, font_size=size, color=color)


def chip(label, color=BLUE, size=22, mono=True):
    text = code(label, size, color) if mono else Tx(label, size / 30, color)
    box = SurroundingRectangle(text, buff=0.09, corner_radius=0.08, color=color, stroke_width=2)
    box.stretch_to_fit_height(max(box.height, size / 48 * 0.95)).stretch_to_fit_width(max(box.width, size / 48 * 0.7))
    box.move_to(text).set_fill(color, 0.12)
    return VGroup(box, text)


def cells(values, side=0.3, positive=BLUE, negative=RED, stroke=GREY_D):
    """Heat-map grid: blue for positive, red for negative, opacity by magnitude (rows top to bottom)."""
    values = np.atleast_2d(values)
    grid = VGroup()
    for i, row in enumerate(values):
        for j, v in enumerate(row):
            sq = Square(side, stroke_width=1, stroke_color=stroke)
            sq.set_fill(positive if v >= 0 else negative, min(1.0, abs(float(v))) * 0.95)
            sq.move_to([j * side, -i * side, 0])
            grid.add(sq)
    return grid.center()


def recolor(grid, values, positive=BLUE, negative=RED):
    return [sq.animate.set_fill(positive if v >= 0 else negative, min(1.0, abs(float(v))) * 0.95)
            for sq, v in zip(grid, np.ravel(values))]


def brackets(mob, buff=0.12, color=WHITE):
    h = mob.height + 2 * buff
    left = VMobject(stroke_color=color, stroke_width=3).set_points_as_corners(
        [[0.12, h / 2, 0], [0, h / 2, 0], [0, -h / 2, 0], [0.12, -h / 2, 0]])
    right = left.copy().flip(UP)
    left.next_to(mob, LEFT, buff=buff)
    right.next_to(mob, RIGHT, buff=buff)
    return VGroup(left, right)


def tower(width=3.2, height=0.25, gap=0.07):
    slabs = VGroup()
    for i in range(16):
        slab = RoundedRectangle(width=width, height=height, corner_radius=0.06, stroke_width=1.5, stroke_color=GREY_B)
        slab.set_fill(GREY_E, 1).shift(UP * i * (height + gap))
        slabs.add(slab)
    return slabs.center()


def color_tower(slabs):
    anims = []
    for i, slab in enumerate(slabs):
        color = YELLOW if i in ATTENTION_LAYERS else TEAL
        anims.append(slab.animate.set_fill(color, 0.55).set_stroke(color, 2))
    return anims


def lock():
    body = RoundedRectangle(width=0.42, height=0.32, corner_radius=0.05, stroke_width=0).set_fill(GREY_B, 1)
    shackle = Arc(radius=0.13, start_angle=0, angle=PI, stroke_width=5, color=GREY_B).next_to(body, UP, buff=-0.02)
    return VGroup(shackle, body)


def uno_board():
    board = RoundedRectangle(width=1.7, height=1.05, corner_radius=0.08, stroke_color=TEAL, stroke_width=2.5)
    board.set_fill(TEAL_E, 0.35)
    chip_ = Square(0.32, stroke_width=0).set_fill(GREY_B, 1).move_to(board).shift(LEFT * 0.35)
    leds = VGroup(*[Dot(radius=0.03, color=GREEN) for _ in range(6)]).arrange(RIGHT, buff=0.06).move_to(board).shift(RIGHT * 0.35)
    return VGroup(board, chip_, leds)


def robot():
    hip = ORIGIN
    legs = VGroup(Line(hip, [-0.22, -1.0, 0]), Line(hip, [0.22, -1.0, 0]))
    torso = Line(hip, [0, 0.95, 0])
    head = Circle(0.19).move_to([0, 1.2, 0])
    arms = VGroup(Line([0, 0.8, 0], [-0.35, 0.25, 0]), Line([0, 0.8, 0], [0.35, 0.25, 0]))
    upper = VGroup(torso, head, arms)
    fig = VGroup(legs, upper).set_stroke(WHITE, 4)
    return fig, upper


def trapezoid(bottom, top, height, color):
    pts = [[-bottom / 2, 0, 0], [bottom / 2, 0, 0], [top / 2, height, 0], [-top / 2, height, 0]]
    return Polygon(*pts, color=color, stroke_width=2.5).set_fill(color, 0.3)


class LLMFilm(MovingCameraScene):
    def cue(self, word, lead=0.15):
        """Wait until `word` is next spoken (searching forward from the last cue), minus `lead` seconds."""
        for k in range(self.cursor, len(WORDS)):
            if WORDS[k][0] == word:
                self.cursor = k + 1
                self.until(WORDS[k][1] - lead)
                return
        raise KeyError(f"no {word!r} after word {self.cursor}: {' '.join(w for w, _ in WORDS[self.cursor:self.cursor + 12])}")

    def until(self, t):
        if t - self.renderer.time > 1 / 60:
            self.wait(t - self.renderer.time)

    def clear_all(self, run_time=0.5):
        if self.mobjects:
            self.play(*[FadeOut(m) for m in self.mobjects], run_time=run_time)

    def construct(self):
        self.cursor = 0
        self.add_sound(str(VOICE / "voiceover.wav"))
        self.question()
        self.tokens()
        self.stack()
        self.attention()
        self.next_token()
        self.problem()
        self.lora()
        self.training()
        self.result()

    # 1 ---------------------------------------------------------------------------------------------------------------
    def question(self):
        quote = Tx('"Hey Chris, bow, and then explain torque."', 1.05).to_edge(UP, buff=0.9)
        self.cue("hey", lead=0.6)
        self.play(Write(quote), run_time=1.6)
        box = RoundedRectangle(width=5.4, height=1.8, corner_radius=0.2, stroke_color=WHITE, stroke_width=2.5)
        name = Tx("language model", 1.0)
        sub = Tx("LFM2.5, 1.2 billion parameters", 0.5, GREY_B)
        VGroup(name, sub).arrange(DOWN, buff=0.18).move_to(box)
        model = VGroup(box, name, sub).shift(UP * 0.1)
        down = Arrow(quote.get_bottom(), model.get_top(), buff=0.2, color=GREY_B, stroke_width=3)
        self.cue("language")
        self.play(GrowArrow(down), Create(box), FadeIn(name), FadeIn(sub), run_time=0.9)
        board = uno_board().scale(0.6).next_to(model, DOWN, buff=0.3)
        on = Tx("on the Arduino Uno Q", 0.65, TEAL).next_to(board, DOWN, buff=0.15)
        self.cue("uno")
        self.play(FadeIn(board, shift=UP * 0.1), FadeIn(on), run_time=0.6)
        say = Tx("what to say", 0.85, BLUE).move_to([-4.6, -2.7, 0])
        say_arrow = Arrow(box.get_left(), say.get_top() + UP * 0.1, buff=0.1, color=BLUE, stroke_width=3)
        self.cue("what")
        self.play(GrowArrow(say_arrow), FadeIn(say, shift=DOWN * 0.1), run_time=0.6)
        tool = code('move(description="Bow")', 26, YELLOW).move_to([4.4, -2.75, 0])
        tool_label = Tx("which tool", 0.85, YELLOW).next_to(tool, UP, buff=0.2)
        tool_arrow = Arrow(box.get_right(), tool_label.get_top() + UP * 0.1, buff=0.1, color=YELLOW, stroke_width=3)
        self.cue("which")
        self.play(GrowArrow(tool_arrow), FadeIn(tool_label, shift=DOWN * 0.1), FadeIn(tool), run_time=0.7)
        self.cue("here's", lead=0.1)
        others = [m for m in self.mobjects if m is not model]
        self.play(self.camera.frame.animate.scale(0.12).move_to(box), FadeOut(Group(*others)),
                  box.animate.set_fill(BLUE_E, 1), run_time=1.3, rate_func=rate_functions.ease_in_cubic)
        self.remove(*self.mobjects)
        self.camera.frame.scale(1 / 0.12).move_to(ORIGIN)

    # 2 ---------------------------------------------------------------------------------------------------------------
    def tokens(self):
        sentence = Tx("Hey Chris, bow, and then explain torque.", 1.0).move_to(UP * 2.6)
        self.cue("first", lead=0.4)
        self.play(FadeIn(sentence), run_time=0.5)
        palette = [BLUE, TEAL, GREEN, YELLOW, GOLD, RED, MAROON, PURPLE, PINK, BLUE_B]
        chips = VGroup(*[chip(t.strip(), palette[i], 28) for i, t in enumerate(TOKENS)])
        chips.arrange(RIGHT, buff=0.12).move_to(UP * 2.6)
        self.cue("cut")
        self.play(FadeOut(sentence), LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in chips], lag_ratio=0.08), run_time=1.0)
        ids = VGroup(*[Tx(str(i), 0.5, GREY_B).next_to(c, DOWN, buff=0.18) for i, c in zip(IDS, chips)])
        self.cue("tokens")
        self.play(LaggedStart(*[FadeIn(i) for i in ids], lag_ratio=0.06), run_time=0.8)
        vocab = Tx(r"vocabulary: $65{,}536$ tokens", 0.8, GREY_A).move_to(UP * 0.9)
        self.cue("vocabulary")
        self.play(FadeIn(vocab, shift=UP * 0.1), run_time=0.5)
        # One row per token.
        rows = VGroup()
        values = RNG.normal(0, 0.55, (10, 14))
        for i, c in enumerate(chips):
            row = cells(values[i], side=0.36)
            row.move_to([0.2, 2.15 - i * 0.47, 0])
            rows.add(row)
        self.cue("each")
        targets = [c.animate.scale(0.85).next_to(rows[i], LEFT, buff=0.5) for i, c in enumerate(chips)]
        self.play(*targets, FadeOut(ids), FadeOut(vocab), run_time=0.9)
        dots = VGroup(*[Tx(r"$\cdots$", 0.7, GREY_B).next_to(r, RIGHT, buff=0.15) for r in rows])
        self.cue("vector")
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows], lag_ratio=0.07), FadeIn(dots), run_time=1.0)
        brace = Brace(VGroup(rows[0], dots[0]), UP, color=GREY_B)
        width = Tx(r"$2{,}048$ numbers", 0.7).next_to(brace, UP, buff=0.1)
        self.cue("2048")
        self.play(GrowFromCenter(brace), FadeIn(width), run_time=0.6)
        mat = VGroup(rows, dots)
        br = brackets(mat, buff=0.15)
        x_label = Tx(r"$X$", 1.1, YELLOW).next_to(br, RIGHT, buff=0.35)
        shape = Tx(r"$10 \times 2048$", 0.6, GREY_B).next_to(x_label, DOWN, buff=0.2).align_to(x_label, LEFT)
        self.cue("matrix")
        self.play(Create(br), FadeIn(x_label), FadeIn(shape), run_time=0.7)
        self.cue("one")
        hi = SurroundingRectangle(VGroup(chips[3], rows[3], dots[3]), color=YELLOW, buff=0.06)
        self.play(Create(hi), run_time=0.5)
        self.play(FadeOut(hi), run_time=0.3)
        self.x_parts = (chips, rows, dots, br, x_label, shape, brace, width)

    # 3 ---------------------------------------------------------------------------------------------------------------
    def stack(self):
        chips, rows, dots, br, x_label, shape, brace, width = self.x_parts
        slabs = tower().move_to([-2.9, 0.35, 0])
        x_small = VGroup(rows.copy(), br.copy()).scale(0.17).next_to(slabs, DOWN, buff=0.2)
        self.cue("that", lead=0.3)
        self.play(FadeOut(VGroup(chips, dots, brace, width, shape, x_label)), ReplacementTransform(VGroup(rows, br), x_small),
                  LaggedStart(*[FadeIn(s, shift=UP * 0.05) for s in slabs], lag_ratio=0.04), run_time=1.0)
        self.cue("flows")
        pulse = x_small.copy()
        self.play(pulse.animate.move_to(slabs.get_top() + UP * 0.25).set_opacity(0.0), run_time=1.6, rate_func=linear)
        self.remove(pulse)
        sixteen = Brace(slabs, LEFT, color=GREY_B)
        sixteen_label = Tx("16 blocks", 0.75).next_to(sixteen, LEFT, buff=0.15)
        self.cue("16")
        self.play(GrowFromCenter(sixteen), FadeIn(sixteen_label), run_time=0.5)
        title = Tx("LFM2.5-1.2B", 0.85).next_to(slabs, UP, buff=0.25)
        self.cue("lfm")
        self.play(FadeIn(title), run_time=0.5)
        legend = VGroup(
            VGroup(Square(0.25).set_fill(TEAL, 0.6).set_stroke(TEAL), Tx("convolution", 0.6, TEAL)).arrange(RIGHT, buff=0.15),
            VGroup(Square(0.25).set_fill(YELLOW, 0.6).set_stroke(YELLOW), Tx("attention", 0.6, YELLOW)).arrange(RIGHT, buff=0.15),
        ).arrange(RIGHT, buff=0.5).move_to([3.3, 3.25, 0])
        self.cue("hybrid")
        self.play(*color_tower(slabs), FadeIn(legend), run_time=0.8)
        # Short convolution: a 3-wide window slides along the tokens.
        y_conv = 1.7
        dots_c = VGroup(*[Dot(radius=0.11, color=GREY_B) for _ in range(9)]).arrange(RIGHT, buff=0.42).move_to([3.3, y_conv, 0])
        conv_title = Tx("convolution: nearby tokens only", 0.65, TEAL).next_to(dots_c, UP, buff=0.35)
        window = SurroundingRectangle(dots_c[0:3], color=TEAL, buff=0.12, corner_radius=0.1)
        self.cue("convolution")
        conv_slabs = [s for i, s in enumerate(slabs) if i not in ATTENTION_LAYERS]
        self.play(FadeIn(dots_c), FadeIn(conv_title), Create(window), *[Indicate(s, color=TEAL, scale_factor=1.04) for s in conv_slabs], run_time=0.8)
        self.cue("mix")
        for k in range(1, 7):
            self.play(window.animate.move_to(VGroup(*dots_c[k:k + 3])), run_time=0.32)
        # Attention: the last token looks at every earlier token.
        y_att = -1.0
        dots_a = dots_c.copy().set_y(y_att)
        att_title = Tx("attention: the whole conversation", 0.65, YELLOW).next_to(dots_a, UP, buff=0.35)
        last = dots_a[-1]
        arcs = VGroup(*[ArcBetweenPoints(last.get_bottom(), d.get_bottom(), angle=-PI / 2.3, color=YELLOW, stroke_width=2)
                        for d in dots_a[:-1]])
        self.cue("attention")
        att_slabs = [slabs[i] for i in sorted(ATTENTION_LAYERS)]
        self.play(FadeIn(dots_a), FadeIn(att_title), *[Indicate(s, color=YELLOW, scale_factor=1.04) for s in att_slabs], run_time=0.7)
        self.cue("look")
        self.play(LaggedStart(*[Create(a) for a in arcs], lag_ratio=0.1), last.animate.set_color(YELLOW), run_time=1.2)
        # Residual: each block adds its output back to its input.
        res = Tx(r"$x \;\leftarrow\; x + \mathrm{block}(x)$", 1.0).move_to([3.3, -3.0, 0])
        self.cue("adds")
        self.play(Write(res), run_time=0.9)
        self.play(Indicate(res, color=YELLOW), run_time=0.6)
        self.tower_parts = (slabs, title)

    # 4 ---------------------------------------------------------------------------------------------------------------
    def attention(self):
        self.cue("in", lead=0.25)
        self.clear_all(0.4)
        header = Tx("Attention", 1.0).to_corner(UL, buff=0.5)
        side = 0.3
        x_vals = RNG.normal(0, 0.55, (10, 6))
        X = cells(x_vals, side).move_to([-5.0, -0.2, 0])
        labels = VGroup(*[Tx(t.strip(), 0.36, GREY_B).next_to(X[i * 6], LEFT, buff=0.12) for i, t in enumerate(TOKENS)])
        x_name = Tx(r"$X$", 0.9).next_to(X, UP, buff=0.2)
        self.play(FadeIn(header), FadeIn(X), FadeIn(labels), FadeIn(x_name), run_time=0.6)
        # Q, K, V = X W_Q, X W_K, X W_V (one head: 64 numbers per token, drawn as 4 columns).
        q_vals, k_vals, v_vals = (RNG.normal(0, 0.6, (10, 4)) for _ in range(3))
        k_vals[3] += 0.9  # make "bow" and "explain" stand out as keys
        k_vals[7] += 0.7
        q_vals[:, :] += 0.5
        Q = cells(q_vals, side, positive=BLUE).move_to([-2.7, -0.2, 0])
        K = cells(k_vals, side, positive=GREEN).move_to([-0.3, -0.2, 0])
        V = cells(v_vals, side, positive=RED, negative=PURPLE).move_to([2.1, -0.2, 0])
        q_eq = Tx(r"$Q = XW_Q$", 0.65, BLUE).next_to(Q, UP, buff=0.25)
        k_eq = Tx(r"$K = XW_K$", 0.65, GREEN).next_to(K, UP, buff=0.25)
        v_eq = Tx(r"$V = XW_V$", 0.65, RED).next_to(V, UP, buff=0.25)
        self.cue("multiplied")
        arrows = VGroup(*[Arrow(X.get_right(), m.get_left(), buff=0.15, color=GREY_B, stroke_width=2.5,
                                max_tip_length_to_length_ratio=0.12) for m in (Q,)])
        self.play(GrowArrow(arrows[0]), run_time=0.5)
        self.cue("query")
        self.play(FadeIn(Q, shift=RIGHT * 0.2), Write(q_eq), run_time=0.5)
        self.cue("key")
        self.play(FadeIn(K, shift=RIGHT * 0.2), Write(k_eq), run_time=0.4)
        self.cue("value")
        self.play(FadeIn(V, shift=RIGHT * 0.2), Write(v_eq), run_time=0.4)
        ask = Tx('query: "what am I looking for?"', 0.65, BLUE).move_to([-0.6, -2.55, 0])
        has = Tx('key: "what do I contain?"', 0.65, GREEN).move_to([-0.6, -3.2, 0])
        ask.align_to(Q, LEFT)
        has.align_to(Q, LEFT)
        self.cue("query")
        self.play(FadeIn(ask, shift=LEFT * 0.1), Indicate(Q, color=BLUE, scale_factor=1.05), run_time=0.7)
        self.cue("key")
        self.play(FadeIn(has, shift=LEFT * 0.1), Indicate(K, color=GREEN, scale_factor=1.05), run_time=0.7)
        # Scores: every query against every key.
        side2 = 0.36
        scores = (q_vals @ k_vals.T) / 4.0
        grid_center = np.array([-0.2, -0.55, 0])
        grid = cells(np.zeros((10, 10)), side2, positive=YELLOW).move_to(grid_center)
        q_small = Q.copy()
        self.cue("every")
        Kt = cells(k_vals.T, side2, positive=GREEN).next_to(grid, UP, buff=0.12)
        Qn = cells(q_vals, side2, positive=BLUE).next_to(grid, LEFT, buff=0.12)
        V_side = cells(v_vals, side2, positive=RED, negative=PURPLE).next_to(grid, RIGHT, buff=1.8)
        v_label = Tx(r"$V$", 0.8, RED).next_to(V_side, UP, buff=0.2)
        row_labels = VGroup(*[Tx(t.strip(), 0.4, GREY_B).next_to(Qn[i * 4], LEFT, buff=0.12) for i, t in enumerate(TOKENS)])
        self.play(FadeOut(VGroup(X, labels, x_name, arrows, q_eq, k_eq, v_eq, ask, has)),
                  ReplacementTransform(Q, Qn), ReplacementTransform(K, Kt), ReplacementTransform(V, V_side),
                  FadeIn(v_label), FadeIn(row_labels), FadeIn(grid), run_time=1.0)
        formula = Tx(r"$QK^{\top}$", 0.95, YELLOW).next_to(grid, DOWN, buff=0.3)
        self.cue("score")
        norm = scores / np.abs(scores).max()
        self.play(LaggedStart(*recolor(grid, norm, positive=YELLOW, negative=PURPLE), lag_ratio=0.008), FadeIn(formula), run_time=1.6)
        self.cue("divide")
        f2 = Tx(r"$\frac{QK^{\top}}{\sqrt{64}}$", 0.95, YELLOW).next_to(grid, DOWN, buff=0.2)
        self.play(TransformMatchingShapes(formula, f2), *recolor(grid, norm * 0.6, positive=YELLOW, negative=PURPLE), run_time=0.8)
        # Softmax per row (the causal mask is applied before this in the real model; it is revealed below).
        z = scores / 8.0 * 4
        w = np.exp(z - z.max(axis=1, keepdims=True))
        w /= w.sum(axis=1, keepdims=True)
        self.cue("softmax")
        f3 = Tx(r"$\mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{64}}\right)$", 0.95, YELLOW).next_to(grid, DOWN, buff=0.2)
        self.play(TransformMatchingShapes(f2, f3), *recolor(grid, np.clip(w * 3, 0, 1), positive=YELLOW), run_time=0.8)
        row_box = SurroundingRectangle(VGroup(*grid[90:100]), color=WHITE, buff=0.03)
        sums = Tx(r"$\sum = 1$", 0.65).next_to(row_box, RIGHT, buff=0.12)
        self.cue("row")
        self.play(Create(row_box), FadeIn(sums), run_time=0.5)
        # Weighted average of the values, for the last token (it may look at every token).
        self.cue("average")
        out_row = cells(np.clip(w[9] @ v_vals, -1, 1) * 1.6, side2, positive=RED, negative=PURPLE)
        out_row.next_to(V_side, DOWN, buff=0.35)
        copies = [VGroup(*V_side[i * 4:(i + 1) * 4]).copy().set_opacity(min(1, w[9, i] * 3)) for i in range(10)]
        self.play(FadeOut(sums), *[c.animate.move_to(out_row).set_opacity(0) for c in copies], FadeIn(out_row, run_time=1.0),
                  run_time=1.1)
        out_label = Tx('output for "."', 0.5, GREY_B).next_to(out_row, RIGHT, buff=0.15)
        self.add(out_label)
        self.remove(*copies)
        # Causal mask: entries above the diagonal (later tokens) are hidden.
        self.cue("mask")
        masked = VGroup(*[grid[i * 10 + j] for i in range(10) for j in range(10) if j > i])
        wm = np.tril(np.exp(z - z.max(axis=1, keepdims=True)))
        wm /= wm.sum(axis=1, keepdims=True)
        f4 = Tx(r"$\mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{64}} + M\right)V$", 0.95, YELLOW).next_to(grid, DOWN, buff=0.2)
        future = Tx("future: hidden", 0.6, GREY_B).move_to(grid.get_corner(UR) + np.array([-0.95, -0.55, 0]))
        self.play(*[sq.animate.set_fill(GREY_E, 1) for sq in masked], *[grid[i * 10 + j].animate.set_fill(YELLOW, min(1, wm[i, j] * 3))
                  for i in range(10) for j in range(10) if j <= i], TransformMatchingShapes(f3, f4), FadeOut(row_box), run_time=0.9)
        self.play(FadeIn(future), run_time=0.3)
        # 32 heads in parallel.
        self.cue("32")
        head = VGroup(*[m for m in self.mobjects if m is not header and isinstance(m, VMobject)])
        tile = VGroup(grid.copy(), Kt.copy(), Qn.copy())
        tiles = VGroup(*[tile.copy().scale(0.25) for _ in range(32)]).arrange_in_grid(4, 8, buff=0.18).move_to(DOWN * 0.2)
        heads_label = Tx("32 heads, all at once", 0.85).next_to(tiles, UP, buff=0.35)
        note = Tx("(groups of 4 query heads share one key and value head)", 0.5, GREY_B).next_to(tiles, DOWN, buff=0.3)
        self.play(FadeOut(head), LaggedStart(*[FadeIn(t, scale=0.6) for t in tiles], lag_ratio=0.02), FadeIn(heads_label), run_time=1.0)
        self.play(FadeIn(note), run_time=0.4)

    # 5 ---------------------------------------------------------------------------------------------------------------
    def next_token(self):
        self.cue("end", lead=0.6)  # "At the end": the "at" before it is "at once"
        self.clear_all(0.4)
        last = cells(RNG.normal(0, 0.6, (12, 1)), 0.32).move_to([-5.6, 0.6, 0])
        last_label = Tx('last token "."', 0.6, GREY_B).next_to(last, DOWN, buff=0.2)
        self.play(FadeIn(last), FadeIn(last_label), run_time=0.5)
        cands = ["Sure", "Okay", "Let", "Watch", "Bowing", "Torque"]
        logits = np.array([2.6, 2.1, 1.6, 1.3, 0.9, 0.4])
        bars, names = VGroup(), VGroup()
        for i, (c, z) in enumerate(zip(cands, logits)):
            name = code(c, 26).move_to([-1.2, 2.0 - i * 0.6, 0], aligned_edge=RIGHT)
            bar = Rectangle(width=z * 1.3, height=0.36, stroke_width=0).set_fill(BLUE, 0.8)
            bar.next_to(name, RIGHT, buff=0.25)
            names.add(name)
            bars.add(bar)
        arrow = Arrow(last.get_right(), names.get_left() + LEFT * 0.2, buff=0.2, color=GREY_B)
        w_out = Tx(r"$W_{\mathrm{out}}$", 0.8).next_to(arrow, UP, buff=0.1)
        every = Tx(r"a score for each of $65{,}536$ tokens", 0.65, GREY_B).next_to(bars, DOWN, buff=0.35).set_x(0.8)
        self.cue("score")
        self.play(GrowArrow(arrow), FadeIn(w_out), run_time=0.5)
        self.cue("every")
        self.play(LaggedStart(*[GrowFromEdge(b, LEFT) for b in bars], lag_ratio=0.1), FadeIn(names), FadeIn(every), run_time=0.9)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        p_text = VGroup(*[Tx(rf"${100 * pi:.0f}\%$", 0.6, GREY_A) for pi in p])
        illustr = Tx("(illustrative numbers)", 0.5, GREY_C).to_corner(DR, buff=0.4)
        soft = Tx(r"$p = \mathrm{softmax}(z)$", 0.9, YELLOW).move_to([4.6, 2.6, 0])
        self.cue("softmax")
        new_bars = [b.animate.stretch_to_fit_width(max(0.05, pi * 7), about_edge=LEFT).set_fill(YELLOW, 0.85) for b, pi in zip(bars, p)]
        self.play(*new_bars, Write(soft), FadeIn(illustr), run_time=0.9)
        for t, b in zip(p_text, bars):
            t.next_to(b, RIGHT, buff=0.15)
        self.play(FadeIn(p_text), run_time=0.3)
        # Pick, append, repeat.
        line_y = -2.7
        reply = ["Sure", ",", " watch", "."]
        out = VGroup(*[chip(t.strip(), BLUE, 26) for t in reply])
        out.arrange(RIGHT, buff=0.08).move_to([-5.6, line_y, 0], aligned_edge=LEFT)
        self.cue("picks")
        self.play(Indicate(names[0], color=YELLOW), Circumscribe(VGroup(names[0], bars[0]), color=YELLOW), run_time=0.6)
        self.cue("appends")
        self.play(TransformFromCopy(names[0], out[0]), run_time=0.5)
        self.cue("runs")
        loop = CurvedArrow(out[0].get_bottom() + DOWN * 0.1, last.get_bottom() + DOWN * 0.6, angle=-PI / 3, color=GREY_B)
        self.play(Create(loop), run_time=0.4)
        for c in out[1:]:
            self.play(FadeIn(c, shift=LEFT * 0.1), run_time=0.22)
        # The tool call is more tokens.
        self.cue("tool", lead=0.25)
        self.play(FadeOut(VGroup(bars, names, p_text, soft, every, arrow, w_out, loop, illustr, last, last_label)),
                  out.animate.move_to([-5.6, 1.8, 0], aligned_edge=LEFT), run_time=0.6)
        title = Tx("a tool call is just more tokens", 0.9, YELLOW).to_edge(UP, buff=0.6)
        self.play(FadeIn(title), run_time=0.4)
        pieces = [("start", "<|tool_call_start|>"), ("move", "[move("), ("description", 'description="Bow"'),
                  ("end", ")]"), (None, "<|tool_call_end|>")]
        calls = VGroup(*[chip(t, YELLOW, 24) for _, t in pieces]).arrange(RIGHT, buff=0.08)
        calls.next_to(out, DOWN, buff=0.35, aligned_edge=LEFT)
        ids = {"<|tool_call_start|>": "10", "<|tool_call_end|>": "11"}
        for (word, text), c in zip(pieces, calls):
            if word:
                self.cue(word, lead=0.2)
            anims = [FadeIn(c, shift=LEFT * 0.1)]
            if text in ids:
                anims.append(FadeIn(Tx(f"id {ids[text]}", 0.45, GREY_B).next_to(c, DOWN, buff=0.12)))
            self.play(*anims, run_time=0.35)
        # The Uno Q parses the call and the robot bows.
        brace = Brace(calls, DOWN, color=YELLOW, buff=0.45)
        board = uno_board().move_to([-1.0, -2.3, 0])
        parsed = Tx("Uno Q parses it", 0.65, TEAL).next_to(board, DOWN, buff=0.2)
        bot, upper = robot()
        bot.scale(0.85).move_to([4.6, -2.0, 0])
        to_bot = Arrow(board.get_right(), bot.get_left(), buff=0.3, color=GREY_B)
        self.cue("catches")
        self.play(GrowFromCenter(brace), FadeIn(board), FadeIn(parsed), run_time=0.6)
        self.play(GrowArrow(to_bot), FadeIn(bot), run_time=0.5)
        self.cue("bows", lead=0.3)
        hip = bot[0][0].get_start()
        self.play(Rotate(upper, -PI / 3.2, about_point=hip), run_time=0.6)
        self.play(Rotate(upper, PI / 3.2, about_point=hip), run_time=0.6)

    # 6 ---------------------------------------------------------------------------------------------------------------
    def problem(self):
        self.cue("out", lead=0.3)
        self.clear_all(0.4)
        header = Tx("before fine-tuning", 0.9, GREY_A).to_edge(UP, buff=0.4)
        self.play(FadeIn(header), run_time=0.4)
        label = Tx("tool call when needed", 0.8).move_to([-3.6, 1.3, 0])
        self.cue("called")
        self.play(FadeIn(label), run_time=0.4)
        zero = Tx(r"$0\,/\,25$", 2.6, RED).next_to(label, DOWN, buff=0.5)
        self.cue("0", lead=0.1)
        self.play(FadeIn(zero, scale=1.3), run_time=0.5)
        lines = VGroup()
        for i in range(16):
            length = 4.2 if i % 5 != 4 else RNG.uniform(1.5, 3.5)
            lines.add(RoundedRectangle(width=length, height=0.14, corner_radius=0.06, stroke_width=0).set_fill(GREY_C, 1))
        frame = Rectangle(width=5.0, height=5.0, stroke_color=GREY_B, stroke_width=2).move_to([3.3, -0.6, 0])
        lines.arrange(DOWN, buff=0.17, aligned_edge=LEFT).move_to(frame.get_corner(UL) + np.array([0.35, -0.3, 0]), aligned_edge=UL)
        self.cue("typical")
        self.play(Create(frame), LaggedStart(*[FadeIn(l, shift=DOWN * 0.05) for l in lines], lag_ratio=0.12), run_time=1.6)
        words = Tx("126 words (median)", 0.8).next_to(frame, UP, buff=0.2)
        self.cue("126", lead=0.1)
        self.play(FadeIn(words), run_time=0.4)
        long = Tx("far too long to speak", 0.8, RED).next_to(zero, DOWN, buff=0.6)
        self.cue("far")
        self.play(FadeIn(long), frame.animate.set_stroke(RED, 3), lines.animate.set_fill(RED_E, 1), run_time=0.7)

    # 7 ---------------------------------------------------------------------------------------------------------------
    def lora(self):
        self.cue("retraining", lead=0.3)
        self.clear_all(0.4)
        dots = VGroup(*[Dot(radius=0.035, color=BLUE_B) for _ in range(60 * 26)]).arrange_in_grid(26, 60, buff=0.12)
        dots.move_to(DOWN * 0.3)
        label = Tx(r"$1.2$ billion weights", 1.0).to_edge(UP, buff=0.6)
        self.play(FadeIn(label), LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.0006), run_time=1.6)
        self.cue("expensive")
        self.play(dots.animate.set_color(RED_B), run_time=0.6)
        self.cue("lora", lead=0.3)
        title = Tx("LoRA: low-rank adaptation", 1.0).to_edge(UP, buff=0.45)
        self.play(FadeOut(dots), ReplacementTransform(label, title), run_time=0.6)
        # The LoRA diagram: frozen W beside a trainable bottleneck A then B.
        x_bar = Rectangle(width=5.4, height=0.3, stroke_color=WHITE, stroke_width=2).set_fill(BLUE_E, 0.8).move_to([-2.6, -2.75, 0])
        x_lab = Tx(r"$x$", 0.9).next_to(x_bar, LEFT, buff=0.2)
        W = Square(2.5, stroke_color=GREY_B, stroke_width=2.5).set_fill(GREY_D, 0.85).move_to([-4.0, -0.3, 0])
        w_lab = Tx(r"$W$", 1.1).move_to(W)
        w_dims = Tx(r"$2048 \times 2048$", 0.5, GREY_B).move_to(W).shift(DOWN * 0.7)
        padlock = lock().next_to(W, UR, buff=-0.35)
        frozen = Tx("frozen", 0.6, GREY_B).next_to(W, LEFT, buff=0.15)
        h_bar = x_bar.copy().set_fill(BLUE_E, 0.8).move_to([-2.6, 2.4, 0])
        h_lab = Tx(r"$h$", 0.9).next_to(h_bar, LEFT, buff=0.2)
        plus = Tx(r"$+$", 1.1).move_to([-2.6, 1.55, 0])
        self.cue("freeze")
        self.play(FadeIn(x_bar), FadeIn(x_lab), FadeIn(W), FadeIn(w_lab), FadeIn(w_dims), run_time=0.6)
        self.play(FadeIn(padlock, shift=DOWN * 0.1), FadeIn(frozen), run_time=0.4)
        A = trapezoid(2.3, 0.35, 1.25, YELLOW).move_to([-0.6, -1.1, 0])
        B = trapezoid(0.35, 2.3, 1.25, YELLOW).move_to([-0.6, 0.45, 0])
        a_lab = Tx(r"$A$", 0.9).move_to(A)
        b_lab = Tx(r"$B$", 0.9).move_to(B)
        rank = Tx(r"$r = 32$", 0.7, YELLOW).next_to(VGroup(A, B), RIGHT, buff=0.25).set_y((A.get_top()[1] + B.get_bottom()[1]) / 2)
        arrows = VGroup(
            Arrow(x_bar.get_top() + LEFT * 1.4, W.get_bottom(), buff=0.05, color=GREY_B, stroke_width=3),
            Arrow(x_bar.get_top() + RIGHT * 2.0, A.get_bottom(), buff=0.05, color=GREY_B, stroke_width=3),
            Arrow(W.get_top(), plus.get_left() + DOWN * 0.1, buff=0.1, color=GREY_B, stroke_width=3),
            Arrow(B.get_top(), plus.get_right() + DOWN * 0.1, buff=0.1, color=GREY_B, stroke_width=3),
            Arrow(plus.get_top(), h_bar.get_bottom(), buff=0.08, color=GREY_B, stroke_width=3))
        self.cue("correction")
        self.play(FadeIn(A), FadeIn(B), FadeIn(a_lab), FadeIn(b_lab), Create(arrows), FadeIn(plus), FadeIn(h_bar), FadeIn(h_lab), run_time=0.9)
        eq = Tx(r"$h = Wx + BAx$", 0.9).move_to([4.2, 2.3, 0])
        self.cue("b", lead=0.2)
        self.play(Write(eq), Indicate(VGroup(A, B), color=YELLOW, scale_factor=1.04), run_time=0.8)
        self.cue("squeezes")
        blob = x_bar.copy().set_fill(YELLOW, 0.9).set_stroke(width=0).stretch_to_fit_width(2.3).move_to(A.get_bottom())
        self.play(blob.animate.stretch_to_fit_width(0.35).move_to(A.get_top()), run_time=1.0)
        small = Tx(r"$32$ numbers", 0.6, YELLOW).next_to(rank, DOWN, buff=0.12).align_to(rank, LEFT)
        self.play(FadeIn(small), run_time=0.3)
        self.cue("expands")
        self.play(blob.animate.stretch_to_fit_width(2.3).move_to(B.get_top()), run_time=0.8)
        self.play(FadeOut(blob), run_time=0.2)
        # Parameter counts.
        full = Tx(r"$2048 \times 2048 = 4{,}194{,}304$", 0.6).move_to([4.3, 0.9, 0])
        low = Tx(r"$32 \times (2048 + 2048) = 131{,}072$", 0.6, YELLOW).next_to(full, DOWN, buff=0.45)
        bar_full = Rectangle(width=4.2, height=0.28, stroke_width=0).set_fill(GREY_B, 0.9).next_to(low, DOWN, buff=0.45)
        bar_low = Rectangle(width=4.2 * 131072 / 4194304, height=0.28, stroke_width=0).set_fill(YELLOW, 1)
        bar_low.next_to(bar_full, DOWN, buff=0.12, aligned_edge=LEFT)
        self.cue("for")
        self.play(FadeIn(full), FadeOut(small), run_time=0.5)
        self.cue("131")
        self.play(FadeIn(low), GrowFromEdge(bar_low, LEFT), run_time=0.6)
        self.cue("4")
        self.play(GrowFromEdge(bar_full, LEFT), run_time=0.6)
        # B starts at zero.
        self.cue("b", lead=0.2)
        zero = Tx(r"$B = 0 \;\Rightarrow\; h = Wx$", 0.8, YELLOW).next_to(bar_low, DOWN, buff=0.55).set_x(4.3)
        self.play(B.animate.set_fill(BLACK, 1), FadeIn(zero), run_time=0.7)
        scale_note = Tx(r"(trained as $h = Wx + \frac{\alpha}{r}BAx$, with $\alpha = 64$)", 0.5, GREY_B).next_to(zero, DOWN, buff=0.25)
        self.play(FadeIn(scale_note), run_time=0.4)
        # Every linear layer.
        self.cue("across", lead=0.3)
        self.clear_all(0.4)
        slabs = tower(width=2.6, height=0.25).move_to([-4.3, -0.4, 0])
        for i, s in enumerate(slabs):
            c = YELLOW if i in ATTENTION_LAYERS else TEAL
            s.set_fill(c, 0.35).set_stroke(c, 1.5)
        tabs = VGroup()
        for i, s in enumerate(slabs):
            n = 7 if i in ATTENTION_LAYERS else 5  # q,k,v,out + 3 FFN, or in/out conv projections + 3 FFN
            row = VGroup(*[Rectangle(width=0.16, height=0.2, stroke_width=0).set_fill(YELLOW, 1) for _ in range(n)])
            row.arrange(RIGHT, buff=0.07).next_to(s, RIGHT, buff=0.12)
            tabs.add(row)
        layer_label = Tx("a LoRA adapter on every linear layer", 0.55, YELLOW).move_to([3.4, 1.9, 0])
        self.play(FadeIn(slabs), FadeIn(title), run_time=0.4)
        self.play(LaggedStart(*[FadeIn(t, shift=LEFT * 0.1) for t in tabs], lag_ratio=0.05), FadeIn(layer_label), run_time=1.2)
        count = Tx(r"$22{,}216{,}704$ trainable parameters", 0.6).move_to([3.4, 0.6, 0])
        self.cue("22", lead=0.2)
        self.play(FadeIn(count), run_time=0.5)
        total = Rectangle(width=5.0, height=0.36, stroke_color=GREY_B, stroke_width=2).set_fill(GREY_D, 1).move_to([3.4, -0.5, 0])
        part = Rectangle(width=5.0 * 0.0186, height=0.36, stroke_width=0).set_fill(YELLOW, 1).align_to(total, LEFT).set_y(total.get_y())
        pct = Tx(r"$1.86\%$ of $1.19$ billion", 0.75, YELLOW).next_to(total, DOWN, buff=0.3)
        self.cue("under")
        self.play(FadeIn(total), GrowFromEdge(part, LEFT), FadeIn(pct), run_time=0.7)

    # 8 ---------------------------------------------------------------------------------------------------------------
    def training(self):
        self.cue("data", lead=0.3)
        self.clear_all(0.4)
        cards = VGroup()
        for k in range(6):
            card = RoundedRectangle(width=2.6, height=1.6, corner_radius=0.12, stroke_color=GREY_B, stroke_width=2).set_fill(GREY_E, 1)
            lines = VGroup(*[RoundedRectangle(width=w, height=0.09, corner_radius=0.04, stroke_width=0).set_fill(c, 1)
                             for w, c in ((1.6, GREY_B), (2.0, BLUE), (1.2, BLUE))]).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
            lines.move_to(card)
            cards.add(VGroup(card, lines).shift(np.array([k * 0.14, -k * 0.14, 0])))
        cards.move_to([2.0, 0.2, 0])
        n = Tx(r"$1{,}216$ example conversations", 0.8).next_to(cards, DOWN, buff=0.35)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.1) for c in cards], lag_ratio=0.1), FadeIn(n), run_time=1.0)
        teacher = RoundedRectangle(width=3.4, height=1.4, corner_radius=0.15, stroke_color=PURPLE, stroke_width=2.5).set_fill(PURPLE, 0.2)
        t_lab = VGroup(Tx("Qwen3-32B", 0.85), Tx("a larger model", 0.55, GREY_B)).arrange(DOWN, buff=0.1).move_to(teacher)
        tbox = VGroup(teacher, t_lab).move_to([-3.6, 0.2, 0])
        writes = Arrow(tbox.get_right(), cards.get_left(), buff=0.2, color=GREY_B)
        self.cue("written")
        self.play(FadeIn(tbox), GrowArrow(writes), run_time=0.7)
        env = VGroup(Rectangle(width=0.7, height=0.46, stroke_color=WHITE, stroke_width=2),
                     VMobject(stroke_color=WHITE, stroke_width=2).set_points_as_corners([[-0.35, 0.23, 0], [0, -0.02, 0], [0.35, 0.23, 0]]))
        page = VGroup(Rectangle(width=0.46, height=0.6, stroke_color=WHITE, stroke_width=2),
                      *[Line([-0.15, y, 0], [0.15, y, 0], stroke_width=1.5) for y in (0.15, 0.0, -0.15)])
        sources = VGroup(VGroup(env, Tx("emails", 0.55, GREY_B)).arrange(DOWN, buff=0.1),
                         VGroup(page, Tx("Notion pages", 0.55, GREY_B)).arrange(DOWN, buff=0.1)).arrange(RIGHT, buff=0.6)
        sources.next_to(tbox, UP, buff=0.7)
        feeds = Arrow(sources.get_bottom(), tbox.get_top(), buff=0.1, color=GREY_B)
        style = Tx("in Chris's style", 0.65, PURPLE).next_to(sources, UP, buff=0.2)
        self.cue("style")
        self.play(FadeIn(sources), GrowArrow(feeds), FadeIn(style), run_time=0.7)
        # Loss only on the reply.
        self.cue("loss", lead=0.3)
        self.clear_all(0.4)
        student = Tx('student: "Hey Chris, bow, and then explain torque."', 0.7, GREY_B)
        reply = VGroup(Tx("Chris: ", 0.7, BLUE), Tx('"Sure, watch."', 0.7, BLUE), chip('<|tool_call_start|>[move(description="Bow")]<|tool_call_end|>', YELLOW, 18),
                       Tx(r"$\ldots$", 0.7, BLUE)).arrange(RIGHT, buff=0.15)
        convo = VGroup(student, reply).arrange(DOWN, buff=0.5, aligned_edge=LEFT)
        if convo.width > 12.6:
            convo.scale_to_fit_width(12.6)
        convo.move_to(UP * 1.2)
        under = Line(reply.get_corner(DL), reply.get_corner(DR), color=YELLOW, stroke_width=4).shift(DOWN * 0.15)
        counted = Tx("loss counted here", 0.6, YELLOW).next_to(under, DOWN, buff=0.15)
        ignored = Tx("not trained on", 0.55, GREY_C).next_to(student, UP, buff=0.15).align_to(student, LEFT)
        loss = Tx(r"$\mathcal{L} = -\sum_{t\,\in\,\mathrm{reply}} \log p\,(x_t \mid x_{<t})$", 1.0).move_to(DOWN * 2.0)
        self.play(FadeIn(convo), run_time=0.5)
        self.cue("counts", lead=0.3)
        self.play(Create(under), FadeIn(counted), FadeIn(ignored), Write(loss), run_time=1.0)
        # Epochs, then merge.
        self.cue("after", lead=0.3)
        self.clear_all(0.4)
        axes = Axes(x_range=[0, 3, 1], y_range=[0, 1, 0.5], x_length=4.2, y_length=2.4, tips=False,
                    axis_config={"color": GREY_B, "stroke_width": 2}).move_to([-3.6, 0.3, 0])
        curve = axes.plot(lambda e: 0.12 + 0.8 * np.exp(-2.2 * e), x_range=[0, 3], color=YELLOW)
        ax_x = Tx("epochs", 0.55, GREY_B).next_to(axes, DOWN, buff=0.15)
        ax_y = Tx("loss", 0.55, GREY_B).next_to(axes, LEFT, buff=0.15)
        ticks = VGroup(*[Tx(str(e), 0.5, GREY_B).next_to(axes.c2p(e, 0), DOWN, buff=0.1) for e in (1, 2, 3)])
        self.play(Create(axes), FadeIn(ax_x), FadeIn(ax_y), FadeIn(ticks), run_time=0.5)
        self.play(Create(curve), run_time=1.0)
        W = Square(2.0, stroke_color=GREY_B, stroke_width=2.5).set_fill(GREY_D, 0.9).move_to([2.0, 0.5, 0])
        w_lab = Tx(r"$W$", 1.0).move_to(W)
        BA = Square(2.0, stroke_color=YELLOW, stroke_width=2.5).set_fill(YELLOW, 0.3).move_to([5.0, 0.5, 0])
        ba_lab = Tx(r"$\frac{\alpha}{r}BA$", 0.9, YELLOW).move_to(BA)
        merge_eq = Tx(r"$W' = W + \frac{\alpha}{r}BA$", 0.9).move_to([3.5, 2.4, 0])
        self.cue("merge")
        self.play(FadeIn(W), FadeIn(w_lab), FadeIn(BA), FadeIn(ba_lab), Write(merge_eq), run_time=0.7)
        merged_lab = Tx(r"$W'$", 1.0).move_to(W)
        self.play(VGroup(BA, ba_lab).animate.move_to(W).set_opacity(0), W.animate.set_fill(interpolate_color(GREY_D, YELLOW, 0.25), 0.95),
                  Transform(w_lab, merged_lab), run_time=0.9)
        same = Tx("same size, same speed", 0.65, GREY_A).next_to(W, DOWN, buff=0.25)
        self.cue("size")
        self.play(FadeIn(same), run_time=0.4)
        # Four-bit quantization, onto the Uno Q.
        self.cue("shrinks", lead=0.2)
        self.play(FadeOut(VGroup(axes, curve, ax_x, ax_y, ticks, merge_eq)), VGroup(W, w_lab, same).animate.move_to([-4.2, 0.3, 0]), run_time=0.5)
        bits16 = VGroup(*[Square(0.26, stroke_width=1.5, stroke_color=GREY_B).set_fill(BLUE, 0.6) for _ in range(16)]).arrange(RIGHT, buff=0.04)
        bits4 = VGroup(*[Square(0.26, stroke_width=1.5, stroke_color=YELLOW).set_fill(YELLOW, 0.7) for _ in range(4)]).arrange(RIGHT, buff=0.04)
        bits16.move_to([1.0, 1.2, 0])
        b16 = Tx("16 bits per weight", 0.6, GREY_B).next_to(bits16, UP, buff=0.15)
        bits4.next_to(bits16, DOWN, buff=0.8).align_to(bits16, LEFT)
        b4 = Tx("4 bits", 0.6, YELLOW).next_to(bits4, RIGHT, buff=0.25)
        self.play(FadeIn(bits16), FadeIn(b16), run_time=0.4)
        self.cue("four", lead=0.1)
        self.play(TransformFromCopy(bits16[:4], bits4), FadeIn(b4), run_time=0.6)
        gguf = chip("chris-v1-Q4_0.gguf  696 MB", TEAL, 22).move_to([1.4, -1.4, 0])
        board = uno_board().scale(1.2).move_to([4.8, -1.4, 0])
        uno = Tx("Uno Q", 0.65, TEAL).next_to(board, DOWN, buff=0.2)
        self.cue("small", lead=0.2)
        self.play(FadeIn(gguf), FadeIn(board), FadeIn(uno), run_time=0.5)
        self.play(gguf.animate.scale(0.3).move_to(board).set_opacity(0), run_time=0.8)
        self.play(Flash(board, color=TEAL, line_length=0.3), run_time=0.5)

    # 9 ---------------------------------------------------------------------------------------------------------------
    def result(self):
        self.cue("now", lead=0.3)
        self.clear_all(0.4)
        title = Tx("after LoRA", 0.95).to_edge(UP, buff=0.6)
        self.play(FadeIn(title), run_time=0.4)

        def row(label, y):
            lab = Tx(label, 0.7).move_to([-4.5, y, 0])
            return lab

        tool_lab = row("tool call when needed", 1.5)
        base = Rectangle(width=0.04, height=0.42, stroke_width=0).set_fill(RED, 1).move_to([-1.7, 1.85, 0], aligned_edge=LEFT)
        tuned = Rectangle(width=5.0 * 24 / 25, height=0.42, stroke_width=0).set_fill(GREEN, 1).move_to([-1.7, 1.2, 0], aligned_edge=LEFT)
        base_t = Tx(r"base: $0/25$", 0.7, RED).next_to(base, RIGHT, buff=0.2)
        tuned_t = Tx(r"fine-tuned: $24/25$", 0.6, GREEN).next_to(tuned, RIGHT, buff=0.2)
        self.play(FadeIn(tool_lab), FadeIn(base), FadeIn(base_t), run_time=0.4)
        self.cue("24", lead=0.1)
        self.play(GrowFromEdge(tuned, LEFT), FadeIn(tuned_t), run_time=0.7)
        len_lab = row("median reply length", -0.9)
        long = Rectangle(width=5.0, height=0.42, stroke_width=0).set_fill(GREY_B, 1).move_to([-1.7, -0.55, 0], aligned_edge=LEFT)
        short = Rectangle(width=5.0 * 34 / 126, height=0.42, stroke_width=0).set_fill(GREEN, 1).move_to([-1.7, -1.2, 0], aligned_edge=LEFT)
        long_t = Tx("126 words", 0.7, GREY_B).next_to(long, RIGHT, buff=0.2)
        short_t = Tx("34 words", 0.7, GREEN).next_to(short, RIGHT, buff=0.2)
        self.cue("typical")
        self.play(FadeIn(len_lab), GrowFromEdge(long, LEFT), FadeIn(long_t), run_time=0.6)
        self.cue("34", lead=0.2)
        self.play(GrowFromEdge(short, LEFT), FadeIn(short_t), run_time=0.6)
        final = Tx(r"$W + \Delta W, \quad \Delta W$ is $1.86\%$ of the weights", 0.85, YELLOW).move_to(DOWN * 2.6)
        self.cue("same", lead=0.2)
        self.play(Write(final), run_time=1.0)
        self.until(TIMING["seconds"] - 0.6)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.5)
