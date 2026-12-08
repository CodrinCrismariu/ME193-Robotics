"""Narrated explainer of Chris's Retirement Plan (Manim Community Edition, no LaTeX).

Narration: run `python -m films.explainer.narrate` from the repo root first. It writes films/explainer/audio/beatN.wav and
audio/timing.json, including Whisper word timestamps; each beat starts its WAV and reveals things on spoken words.

    films/explainer/.venv/Scripts/manim -ql --media_dir DIR films/explainer/pipeline.py Pipeline     # quick check
    films/explainer/.venv/Scripts/manim -qh --media_dir DIR films/explainer/pipeline.py Pipeline     # final 1080p
(DIR must not contain an apostrophe: Manim's concat step breaks on it.)
"""
import json
import os
from pathlib import Path

import numpy as np
from manim import *
from PIL import Image

FONT, MONO = "Segoe UI", "Cascadia Mono"
BG, PANEL, BORDER = "#0f1419", "#151D26", "#405263"
INK, SOFT = "#EDF3F6", "#B6C2CE"
MINT, SKY, AMBER, CORAL = "#66D6BF", "#80C9EE", "#F4C766", "#F28E88"
NAME = "Chris’s Retirement Plan"
config.background_color = BG

AUDIO = Path(__file__).resolve().parent / "audio"
TIMING = json.loads((AUDIO / "timing.json").read_text())
FACE_DIR = Path(os.environ.get("FILM_FACE_DIR", Path(__file__).resolve().parent / "face"))  # films.explainer.face_frames output
FACE_FPS = 30
REFERENCE_PHOTO = Path(__file__).resolve().parents[2] / "assets/likeness/private/ceeo.png"  # Tufts CEEO faculty portrait

HI = ['.............', '...X..X...X..', '...X..X......', '...XXXX...X..', '...X..X...X..', '...X..X...X..', '...X..X...X..', '.............']


def T(s, size=26, color=INK, weight=NORMAL, **kw):
    return Text(s, font=FONT, font_size=size, color=color, weight=weight, **kw)


def M(s, size=24, color=AMBER):
    return Text(s, font=MONO, font_size=size, color=color)


def laptop():
    screen = RoundedRectangle(corner_radius=0.08, width=2.4, height=1.5, stroke_color=INK, stroke_width=2.5)
    base = Polygon([-1.35, -0.85, 0], [1.35, -0.85, 0], [1.5, -1.05, 0], [-1.5, -1.05, 0], stroke_color=INK, stroke_width=2.5).set_fill("#273440", 1)
    hinge = Line([-0.22, -0.85, 0], [0.22, -0.85, 0], stroke_color=SOFT, stroke_width=1.5)
    return VGroup(screen, base, hinge)


def uno():
    """[0] board, [1] chip, [2] 8x13 LED matrix, [3] USB socket."""
    board = RoundedRectangle(corner_radius=0.12, width=2.2, height=1.4, stroke_color=MINT, stroke_width=2.5).set_fill("#18312E", 1)
    chip = Square(0.5, stroke_color=MINT, stroke_width=1.5).move_to([-0.6, 0, 0])
    leds = VGroup(*[Dot([0.05 + c * 0.075, 0.27 - r * 0.075, 0], radius=0.022, color="#2E4A46") for r in range(8) for c in range(13)])
    usb = RoundedRectangle(corner_radius=0.05, width=0.28, height=0.18, stroke_color=MINT, stroke_width=1.5).set_fill(BG, 1).move_to([-1.1, 0, 0])
    return VGroup(board, chip, leds, usb)


def robot(color=INK):
    """G1 in profile, facing right. [0] legs; [1] upper body, rotated about the hip; [1][0] is an invisible spine."""
    def path(*pts):
        return VMobject().set_points_as_corners([np.array([x, y, 0]) for x, y in pts])
    near = path((0, 0), (0.14, -0.48), (0.02, -0.94), (0.24, -0.94))
    far = path((0, 0), (0.14, -0.48), (0.02, -0.94), (0.24, -0.94)).shift(LEFT * 0.16)
    spine = Line(ORIGIN, UP * 0.95)
    torso = Polygon([-0.12, 0.02, 0], [0.12, 0.02, 0], [0.2, 0.95, 0], [-0.2, 0.95, 0])
    head = RoundedRectangle(corner_radius=0.12, width=0.4, height=0.32).move_to([0.03, 1.18, 0])
    visor = Line([0.1, 1.2, 0], [0.21, 1.2, 0])
    arm = path((0.04, 0.86), (0.12, 0.45), (0.22, 0.1))
    fig = VGroup(VGroup(far, near), VGroup(spine, torso, head, visor, arm)).set_stroke(color, 4)
    far.set_stroke(opacity=0.45)
    visor.set_stroke(width=7)
    spine.set_stroke(width=0)
    return fig


def hip_of(fig):
    return fig[1][0].get_start()


def bow(fig, deg=40, **kw):
    return Rotate(fig[1], angle=-deg * DEGREES, about_point=hip_of(fig), **kw)


def cloud():
    c = Union(Circle(0.45).shift(LEFT * 0.5), Circle(0.6).shift(UP * 0.2), Circle(0.45).shift(RIGHT * 0.55), Rectangle(width=1.6, height=0.5).shift(DOWN * 0.2))
    return c.set_stroke(SKY, 2.5).set_fill(BG, 1)


def envelope(color=INK):
    box = Rectangle(width=0.7, height=0.45, stroke_color=color, stroke_width=2.5).set_fill(BG, 1)
    flap = VMobject(stroke_color=color, stroke_width=2.5).set_points_as_corners([[-0.35, 0.225, 0], [0, -0.02, 0], [0.35, 0.225, 0]])
    return VGroup(box, flap)


def clip_wave(width=1.4, amp=0.22, color=MINT, seed=0, stroke=3):
    """A static little waveform: a few summed sines under a smooth envelope."""
    rng = np.random.default_rng(seed)
    f = rng.uniform(14, 26, 3) / width
    ph = rng.uniform(0, TAU, 3)
    def pt(u):
        env = np.sin(np.pi * (u / width + 0.5)) ** 1.5
        return np.array([u, amp * env * sum(np.sin(fi * u + p) for fi, p in zip(f, ph)) / 2.2, 0])
    return ParametricFunction(pt, t_range=[-width / 2, width / 2], color=color, stroke_width=stroke)


def panel(width, height, center):
    return RoundedRectangle(corner_radius=0.18, width=width, height=height, stroke_color=BORDER, stroke_width=1.5).set_fill(PANEL, 1).move_to(center).set_z_index(10)


def model_box(title, note, color, x):
    box = RoundedRectangle(corner_radius=0.14, width=2.5, height=1.1, stroke_color=color, stroke_width=2.5).set_fill(BG, 1).move_to([x, 0, 0])
    return VGroup(box, T(title, 30, color, SEMIBOLD).move_to(box), T(note, 22, SOFT).move_to([x, -1.25, 0]))


def rgba(path):
    return np.array(Image.open(path).convert("RGBA"))


class Face:
    """The professor's rendered 3D face (films.explainer.face_frames), lip-syncing whatever beat is playing.

    Its frame follows the scene clock; its centre, width and border opacity are ValueTrackers, so it can glide
    between the laptop screen and the corner without freezing the mouth."""

    def __init__(self, scene, center, width):
        self.scene, self.neutral, self.shown = scene, rgba(FACE_DIR / "neutral.jpg"), None
        self.x, self.y, self.w, self.edge = ValueTracker(center[0]), ValueTracker(center[1]), ValueTracker(width), ValueTracker(0)
        self.alpha = ValueTracker(0)  # fades go through this: Manim cannot copy an updater that holds the scene
        self.image = ImageMobject(self.neutral).set_z_index(12)
        self.image.add_updater(lambda image, dt: self.update(image))  # time-based, so waits redraw every frame instead of freezing
        self.border = always_redraw(lambda: RoundedRectangle(corner_radius=0.06, width=self.image.width + 0.08, height=self.image.height + 0.08,
                                                             stroke_color=BORDER, stroke_width=2, stroke_opacity=self.edge.get_value())
                                    .move_to(self.image).set_z_index(12))
        self.group = Group(self.image, self.border)
        self.update(self.image)

    def update(self, image):
        beat = getattr(self.scene, "beat", None)
        path = None
        track = FACE_DIR / "track" / f"{int(self.scene.renderer.time * FACE_FPS):05d}.jpg"
        if track.is_file():  # continuous film-time track: mouth, blinks and idle head motion
            path = track
        elif beat is not None:  # per-beat mouth only (first pass, before the beat start times are known)
            n = int((self.scene.renderer.time - beat[1]) * FACE_FPS)
            candidate = FACE_DIR / f"b{beat[0]}" / f"{n:04d}.jpg"
            path = candidate if n >= 0 and candidate.is_file() else None
        if path != self.shown:
            image.pixel_array = rgba(path) if path else self.neutral
            self.shown = path
        image.set_width(self.w.get_value()).move_to([self.x.get_value(), self.y.get_value(), 0]).set_opacity(self.alpha.get_value())

    def to(self, center, width, edge=0.0):
        return [self.x.animate.set_value(center[0]), self.y.animate.set_value(center[1]), self.w.animate.set_value(width),
                self.edge.animate.set_value(edge)]


class Pipeline(MovingCameraScene):
    # Narration timing -------------------------------------------------------
    def say(self, beat):
        self.add_sound(str(AUDIO / f"beat{beat}.wav"))
        self.beat = (beat, self.renderer.time)
        self.starts = getattr(self, "starts", {}) | {beat: self.renderer.time}

    def until(self, t):
        if t - self.renderer.time > 1 / 60:
            self.wait(t - self.renderer.time)

    def on(self, word, nth=1, lead=0.15):
        """Wait until the nth time `word` is spoken in the current beat (Whisper word timestamps), minus `lead`."""
        beat, t0 = self.beat
        hits = [w for w in TIMING[str(beat)]["words"] if w[0] == word]
        if len(hits) < nth:
            raise KeyError(f"beat {beat}: no word {word!r} #{nth} in: {TIMING[str(beat)]['heard']}")
        self.until(t0 + hits[nth - 1][1] - lead)

    def end(self, pad=0.3):
        beat, t0 = self.beat
        self.until(t0 + TIMING[str(beat)]["seconds"] + pad)

    # Film ---------------------------------------------------------------------
    def construct(self):
        self.wait(0.3)
        # 0. Title, then the three parts, which stay on screen for the whole film.
        self.say(0)
        title = T(NAME, 58, weight=SEMIBOLD)
        self.play(FadeIn(title, shift=UP * 0.1), run_time=0.55)
        lap = laptop().move_to([-4.6, -0.3, 0])
        board = uno().move_to([0, -0.5, 0])
        bot = robot().move_to([4.6, -0.2, 0])
        names = VGroup(*[T(s, 28, SOFT).move_to([x, -1.95, 0]) for s, x in (("Laptop", -4.6), ("Arduino Uno Q", 0), ("Unitree G1 (simulated)", 4.6))])
        small = T(NAME, 22, SOFT).to_corner(UL, buff=0.4)
        self.on("laptop", lead=0.6)
        self.play(ReplacementTransform(title, small), run_time=0.6)
        self.play(Create(lap), FadeIn(names[0], shift=UP * 0.1), run_time=0.7)
        home, corner = lap[0].get_center(), [5.75, 2.98, 0]
        face = Face(self, home, 2.28)
        self.add(face.image, face.border)
        self.play(face.alpha.animate.set_value(1), run_time=0.4)
        self.on("arduino")
        self.play(Create(board), FadeIn(names[1], shift=UP * 0.1), run_time=0.7)
        self.on("simulated")
        self.play(Create(bot), FadeIn(names[2], shift=UP * 0.1), run_time=0.8)
        self.end()

        # 1. Two ways in: speech to the laptop, MQTT to the Uno Q.
        self.say(1)
        said = T("“Hey Chris, bow and then\nexplain torque”", 28).move_to([-4.6, 2.3, 0])
        self.play(FadeIn(said, shift=DOWN * 0.15), run_time=0.6)
        self.on("whisper")
        typed = T("“bow and then explain torque”", 20, AMBER).next_to(lap[0], UP, buff=0.22)
        self.play(ReplacementTransform(said, typed), run_time=0.9)
        self.on("sends")
        a_voice = Arrow(lap[0].get_right(), board[0].get_left() + UP * 0.15, buff=0.15, color=INK, stroke_width=3.5)
        l_voice = T("speech → text", 22, SOFT).next_to(a_voice, UP, buff=0.12)
        self.play(GrowArrow(a_voice), FadeIn(l_voice), run_time=0.7)
        self.on("network")
        sky = cloud().move_to([0, 2.55, 0])
        topic = M("ME193/q/codrin/cmd", 20, SKY).next_to(sky, LEFT, buff=0.35)
        env = envelope(SKY).move_to(sky.get_bottom() + DOWN * 0.1)
        a_mqtt = Arrow(sky.get_bottom(), board[0].get_top(), buff=0.12, color=SKY, stroke_width=3.5)
        l_mqtt = T("MQTT", 24, SKY, SEMIBOLD).next_to(a_mqtt, LEFT, buff=0.2).shift(UP * 0.3)
        self.play(Create(sky), FadeIn(topic), run_time=0.6)
        self.play(FadeIn(env), run_time=0.2)
        self.play(env.animate.move_to(board[0].get_top() + UP * 0.35), GrowArrow(a_mqtt), FadeIn(l_mqtt), run_time=0.9)
        self.play(FadeOut(env, scale=0.5), run_time=0.3)
        self.end(0.2)

        # 2. The brain: the Uno Q opens into the fine-tuned LLM, which writes a tool call inside its reply.
        dim = FullScreenRectangle(stroke_width=0).set_fill(BG, 0.96).set_z_index(5)
        self.say(2)
        brain = panel(10.6, 4.5, [0, -0.25, 0])
        self.play(FadeIn(dim), ReplacementTransform(board[0].copy().set_z_index(10), brain), *face.to(corner, 2.6, 1), run_time=0.7)
        head = T("LLM on the Uno Q", 34, INK, SEMIBOLD).move_to([0, 1.5, 0])
        sub = T("LFM2.5 · 1.2 billion parameters", 24, SOFT).next_to(head, DOWN, buff=0.15)
        VGroup(head, sub).set_z_index(11)
        self.play(FadeIn(head, shift=UP * 0.1), FadeIn(sub), run_time=0.6)
        self.on("lora")
        lora = T("LoRA fine-tune on ~1,200 example replies", 26, MINT).move_to([0, 0.35, 0]).set_z_index(11)
        self.play(FadeIn(lora, shift=UP * 0.1), run_time=0.5)
        self.on("shorter", lead=0.4)
        s1 = VGroup(T("median reply", 22, SOFT), T("126 → 34 words", 26, INK, SEMIBOLD)).arrange(DOWN, buff=0.08)
        s2 = VGroup(T("tool call when needed", 22, SOFT), T("0/25 → 24/25", 26, INK, SEMIBOLD)).arrange(DOWN, buff=0.08)
        stats = VGroup(s1, s2).arrange(RIGHT, buff=1.6).move_to([0, -0.4, 0]).set_z_index(11)
        self.play(FadeIn(s1, shift=UP * 0.1), run_time=0.5)
        self.on("calls")
        self.play(FadeIn(s2, shift=UP * 0.1), run_time=0.5)
        self.on("24", lead=0.1)
        call = M('move(description="bow")', 24, AMBER)
        reply = VGroup(T("Sure thing!", 28), call, T("Torque is a force’s twisting effect…", 28)).arrange(RIGHT, buff=0.3)
        reply.scale_to_fit_width(min(reply.width, 9.6)).move_to([0, -1.35, 0]).set_z_index(11)
        plate = SurroundingRectangle(call, color=AMBER, buff=0.09, corner_radius=0.08, stroke_width=1.5).set_fill(AMBER, 0.12).set_z_index(11)
        self.play(FadeOut(stats), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.1) for r in reply], lag_ratio=0.4), run_time=1.1)
        self.play(FadeIn(plate), run_time=0.3)
        self.end(0.0)

        # 3. Skills: each tool call drives one part of the system. The call token itself carries over.
        self.say(3)
        chips = VGroup(M('display(text="Hi")', 24, SOFT), M("read_yaw()", 24, SOFT), M('move(description="bow")', 24, AMBER)).arrange(RIGHT, buff=0.9).move_to([0, -2.95, 0])
        chips[2].set_opacity(0)
        self.play(FadeOut(VGroup(head, sub, lora, brain, dim, plate, reply[0], reply[2])), call.animate.match_height(chips[2]).move_to(chips[2]),
                  FadeIn(chips[:2]), *face.to(home, 2.28), run_time=0.9)
        call.set_z_index(0)
        chips.remove(chips[2])
        chips.add(call)
        self.on("display")
        lit = [board[2][r * 13 + c] for r in range(8) for c in range(13) if HI[r][c] == "X"]
        self.play(chips[0].animate.set_color(AMBER), LaggedStart(*[d.animate.set_color(AMBER).scale(1.4) for d in lit], lag_ratio=0.05), run_time=1.1)
        self.on("read")
        dial = VGroup(Circle(0.5, stroke_color=INK, stroke_width=2.5),
                      *[Line(UP * 0.41, UP * 0.5, stroke_width=2).rotate(a * DEGREES, about_point=ORIGIN) for a in range(0, 360, 45)]).move_to([2.6, 2.3, 0])
        needle = Line(dial.get_center(), dial.get_center() + UP * 0.4, color=CORAL, stroke_width=4)
        needle.rotate(50 * DEGREES, about_point=dial.get_center())
        yaw = VGroup(T("yaw −3.9°", 24), T("simulated IMU", 20, SOFT)).arrange(DOWN, aligned_edge=LEFT, buff=0.08).next_to(dial, RIGHT, buff=0.25)
        self.play(chips[1].animate.set_color(AMBER), FadeIn(dial), FadeIn(needle), run_time=0.4)
        self.play(Rotate(needle, angle=-53.9 * DEGREES, about_point=dial.get_center(), rate_func=rate_functions.ease_out_back), FadeIn(yaw), run_time=0.9)
        self.on("move", lead=0.3)
        self.play(FadeOut(VGroup(chips[0], chips[1], dial, needle, yaw)), call.animate(path_arc=-PI / 2).move_to(lap[0].get_top() + UP * 0.45), FadeOut(typed), run_time=0.9)
        self.end(0.1)

        # 4. Motion: the laptop invents the bow, then SONIC makes the robot perform it.
        self.say(4)
        stage = panel(11, 4.6, [0, -0.1, 0])
        call.set_z_index(11)
        self.play(FadeIn(dim), ReplacementTransform(lap[0].copy().set_z_index(10), stage), call.animate.move_to(stage.get_top() + DOWN * 0.45), *face.to(corner, 2.6, 1), run_time=0.7)
        rng = np.random.default_rng(3)
        noise = VGroup(*[Dot([rng.uniform(-5, 5), rng.uniform(-1.6, 1.2), 0], radius=0.03, color=SOFT) for _ in range(160)]).set_z_index(11)
        self.play(FadeIn(noise, lag_ratio=0.01), run_time=0.5)
        figs = VGroup()
        for i in range(10):
            f = robot().scale(0.65)
            figs.add(f.shift(np.array([-4.3 + i * 0.95, -0.55, 0]) - hip_of(f)))
        figs.set_z_index(11)
        l_cand = T("10 candidate motions, made from noise", 26, SOFT).next_to(stage.get_bottom(), UP, buff=0.3).set_z_index(11)
        self.on("10")
        self.play(FadeOut(noise, scale=0.8), LaggedStart(*[FadeIn(f, shift=UP * 0.1) for f in figs], lag_ratio=0.12), FadeIn(l_cand), run_time=1.2)
        depth = [38, -15, 42, 34, 8, 40, 46, 36, 62, 41]
        self.play(*[bow(f, d) for f, d in zip(figs, depth)], run_time=1.0)
        self.on("checked")
        bad = VGroup(figs[1], figs[4], figs[8])
        self.play(bad.animate.set_color(CORAL), run_time=0.4)
        self.play(bad.animate.set_stroke(opacity=0.12), *[f.animate.set_stroke(opacity=0.25) for i, f in enumerate(figs) if i not in (1, 4, 6, 8)], run_time=0.5)
        best = figs[6]
        l_best = T("checked for the action and balance · best kept", 26, AMBER).next_to(stage.get_bottom(), UP, buff=0.3).set_z_index(11)
        self.on("best")
        self.play(best.animate.set_color(AMBER).scale(1.5).move_to([0, -0.2, 0]), ReplacementTransform(l_cand, l_best), run_time=0.8)
        self.on("sonic", lead=0.6)
        self.play(FadeOut(VGroup(stage, call, l_best, *[f for i, f in enumerate(figs) if i != 6]), dim), *face.to(home, 2.28), run_time=0.6)
        ghost = robot(AMBER).move_to(bot).shift(LEFT * 0.05).set_stroke(opacity=0.5)
        self.play(ReplacementTransform(best.set_z_index(0), ghost, path_arc=-PI / 2.5), run_time=0.8)
        l_sonic = T("SONIC tracks the target and\nkeeps the G1 balanced in MuJoCo", 24, AMBER).move_to([4.0, 2.35, 0])
        self.play(FadeIn(l_sonic), run_time=0.4)
        self.play(AnimationGroup(bow(ghost, 40), bow(bot, 38), lag_ratio=0.3), run_time=1.3)
        self.play(AnimationGroup(bow(ghost, -40), bow(bot, -38), lag_ratio=0.3), run_time=1.1)
        self.end(0.0)
        self.play(FadeOut(ghost), FadeOut(l_sonic), run_time=0.4)

        # 5. The voice: a large model clones the professor, a small model is fine-tuned on its clips.
        self.say(5)
        vstage = panel(12, 4.6, [0, -0.1, 0])
        vhead = T("The voice", 34, INK, SEMIBOLD).next_to(vstage.get_top(), DOWN, buff=0.3)
        self.play(FadeIn(dim), ReplacementTransform(lap[0].copy().set_z_index(10), vstage), *face.to(corner, 2.6, 1), run_time=0.7)
        real = VGroup(clip_wave(1.6, 0.3, INK, seed=1, stroke=3.5).move_to([-4.4, 0, 0]), T("5 s recording\n+ transcript", 22, SOFT).move_to([-4.4, -1.25, 0]))
        VGroup(vhead, real).set_z_index(11)
        self.play(FadeIn(vhead, shift=UP * 0.1), Create(real[0]), FadeIn(real[1]), run_time=0.8)
        self.on("large", lead=0.8)
        qwen = model_box("Qwen3-TTS", "large\nteacher", MINT, -1.35).set_z_index(11)
        a1 = Arrow(real[0].get_right(), qwen[0].get_left(), buff=0.2, color=SOFT, stroke_width=2.5).set_z_index(11)
        self.play(GrowArrow(a1), FadeIn(qwen), run_time=0.7)
        self.on("hundreds")
        clips = VGroup(*[clip_wave(1.1, 0.11, MINT, seed=10 + i) for i in range(5)]).arrange(DOWN, buff=0.1).move_to([1.45, 0, 0]).set_z_index(11)
        l_clips = T("hundreds of\nnew lines", 22, SOFT).move_to([1.45, -1.25, 0]).set_z_index(11)
        a_q = Arrow(qwen[0].get_right(), clips.get_left(), buff=0.15, color=SOFT, stroke_width=2.5).set_z_index(11)
        self.play(GrowArrow(a_q), run_time=0.35)
        self.play(LaggedStart(*[Create(c) for c in clips], lag_ratio=0.2), FadeIn(l_clips), run_time=1.1)
        self.on("pocket")
        pocket = model_box("Pocket TTS", "small, fast\nstudent", AMBER, 4.25).set_z_index(11)
        a2 = Arrow(clips.get_right(), pocket[0].get_left(), buff=0.2, color=SOFT, stroke_width=2.5).set_z_index(11)
        tune = T("LoRA, rank 8\non 640 clips", 22, AMBER).next_to(pocket[0], UP, buff=0.3).set_z_index(11)
        self.play(GrowArrow(a2), FadeIn(pocket), run_time=0.7)
        self.on("640", lead=0.3)
        self.play(LaggedStart(*[c.copy().animate.move_to(pocket[0]).scale(0.3).set_opacity(0) for c in clips], lag_ratio=0.15), FadeIn(tune), run_time=1.3)
        self.on("partly", lead=0.4)
        l_hist = T("trained with partly generated audio history", 22, SOFT).next_to(vstage.get_bottom(), UP, buff=0.35).set_z_index(11)
        self.play(FadeIn(l_hist, shift=UP * 0.1), run_time=0.5)
        # Back to the laptop: the student speaks there, and its audio drives the face's mouth.
        self.on("now", nth=1, lead=0.4)
        self.play(FadeOut(VGroup(vstage, vhead, real, a1, qwen, a_q, clips, l_clips, a2, tune, l_hist, pocket, dim)), *face.to(home, 2.28), run_time=0.8)
        l_rt = T("INT8 · live on the laptop CPU", 22, AMBER).next_to(lap[0], UP, buff=0.3)
        self.play(FadeIn(l_rt), run_time=0.5)
        self.end(0.0)
        self.play(FadeOut(l_rt), run_time=0.3)

        # 6. The face: the 3D model on the laptop, up close.
        self.say(6)
        fhead = T("The face", 34, INK, SEMIBOLD)
        notes = [("premade", "started from a premade Blender model,\nreshaped to match the original picture of Chris"),
                 ("10", "10 blend shapes: jaw, lips, corners, eyelids"),
                 ("speech", "audio → mouth model → shapes, 25× a second"),
                 ("webcam", "webcam → the eyes follow the viewer")]
        rows = VGroup(*[T(text, 22, INK) for _, text in notes]).arrange(DOWN, aligned_edge=LEFT, buff=0.4)
        if rows.width > 6.2:  # keep a margin to the frame's right edge (x = 7.1)
            rows.scale_to_fit_width(6.2)
        rows.next_to([0.4, 0.0, 0], RIGHT, buff=0).set_y(-0.35).set_z_index(11)
        fhead.next_to(rows, UP, buff=0.5, aligned_edge=LEFT)
        photo = ImageMobject(str(REFERENCE_PHOTO)).set_height(2.5).move_to([-5.65, -0.1, 0]).set_z_index(12)
        photo_frame = SurroundingRectangle(photo, buff=0.04, color=BORDER, stroke_width=2, corner_radius=0.04).set_z_index(12)
        photo_note = T("reference photo", 20, SOFT).next_to(photo, DOWN, buff=0.2).set_z_index(12)
        to_face = Arrow([-4.5, -0.1, 0], [-4.0, -0.1, 0], buff=0, color=SOFT, stroke_width=3, max_tip_length_to_length_ratio=0.5).set_z_index(12)
        self.play(FadeIn(dim), *face.to([-1.9, -0.1, 0], 3.9, 1), FadeIn(fhead.set_z_index(11)), run_time=0.9)
        for (word, _), row_text in zip(notes, rows):
            self.on(word, lead=0.3)
            self.play(FadeIn(row_text, shift=RIGHT * 0.15), run_time=0.5)
            if word == "premade":
                self.on("picture", lead=0.35)
                self.play(FadeIn(photo, shift=RIGHT * 0.2), FadeIn(photo_frame, shift=RIGHT * 0.2), FadeIn(photo_note), GrowArrow(to_face), run_time=0.6)
        self.end(0.1)
        self.play(FadeOut(Group(rows, fhead, dim, photo, photo_frame, photo_note, to_face)), *face.to(home, 2.28), run_time=0.8)

        # 7. Timing: speech after the action, or during it, the way it was asked for.
        self.say(7)
        guide = DashedLine([-0.2, -1.6, 0], [-0.2, -3.55, 0], color=BORDER, stroke_width=1.5)
        def row(label, y, together):
            name = T(label, 28, SOFT).move_to([-3.2, y, 0])
            b1 = Rectangle(width=1.6, height=0.32, stroke_width=0).set_fill(MINT, 1).move_to([0.6, y, 0])
            b2 = Rectangle(width=2.6, height=0.32, stroke_width=0).set_fill(AMBER, 1)
            b2.move_to([-0.2 + 1.3, y - 0.38, 0] if together else [1.5 + 1.3, y, 0])
            return name, b1, T("bow", 22, BG, SEMIBOLD).move_to(b1), b2, T("speech", 22, BG, SEMIBOLD).move_to(b2)
        r1, r2 = row("“bow, then explain”", -1.95, False), row("“bow while explaining”", -3.0, True)
        self.play(FadeOut(names), FadeIn(guide), run_time=0.5)
        self.on("bow", nth=1)
        self.play(FadeIn(r1[0]), GrowFromEdge(r1[1], LEFT), bow(bot, 38), run_time=0.8)
        self.play(FadeIn(r1[2]), bow(bot, -38), run_time=0.5)
        self.play(GrowFromEdge(r1[3], LEFT), run_time=1.1)
        self.play(FadeIn(r1[4]), run_time=0.2)
        self.on("bow", nth=3)
        self.play(FadeIn(r2[0]), GrowFromEdge(r2[1], LEFT), GrowFromEdge(r2[3], LEFT), bow(bot, 38), run_time=1.0)
        self.play(FadeIn(r2[2]), FadeIn(r2[4]), bow(bot, -38), run_time=0.6)
        self.end(0.1)
        self.play(FadeOut(VGroup(*r1, *r2, guide)), FadeIn(names), run_time=0.5)

        # 8. MQTT status and reply, then the name, with the face.
        self.say(8)
        a_reply = Arrow(board[0].get_top() + RIGHT * 0.45, sky.get_bottom() + RIGHT * 0.45 + UP * 0.05, buff=0.12, color=AMBER, stroke_width=3.5)
        status = VGroup(envelope(SKY), M("status: idle", 22, SKY)).arrange(RIGHT, buff=0.2).next_to(sky, RIGHT, buff=0.35)
        done = VGroup(envelope(AMBER), T("I am done", 24, AMBER)).arrange(RIGHT, buff=0.2).next_to(a_reply.get_start(), RIGHT, buff=0.25).shift(UP * 0.2)
        self.on("status", lead=0.3)
        self.play(FadeIn(status, shift=RIGHT * 0.15), run_time=0.5)
        self.on("replies")
        self.play(GrowArrow(a_reply), FadeOut(status), run_time=0.5)
        self.on("i", lead=0.2)
        self.play(FadeIn(done, scale=0.6), run_time=0.3)
        self.play(done.animate.next_to(sky, RIGHT, buff=0.35), run_time=0.9)
        self.on("that", lead=0.35)
        diagram = Group(*[m for m in self.mobjects if m not in (small, face.image, face.border) and not isinstance(m, ValueTracker)])
        final = T(NAME, 48, weight=SEMIBOLD).move_to([2.75, 0.25, 0])
        credit = T("ME193 final project", 25, SOFT).next_to(final, DOWN, buff=0.28)
        self.play(FadeOut(diagram), FadeOut(small), *face.to([-3.6, 0, 0], 5.2, 1), run_time=0.6)
        self.play(FadeIn(final, shift=UP * 0.1), FadeIn(credit), run_time=0.6)
        self.end(0.0)
        self.wait(2.2)
        if config.frame_rate >= 60:  # the face track is rendered against the final film's clock
            (AUDIO / "film_clock.json").write_text(json.dumps(dict(starts=self.starts, seconds=self.renderer.time), indent=1))
