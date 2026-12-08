"""Benchmark live text-to-motion generation for the must-have demo actions.

For each action and caption, generate motion with the laptop's learned action model, replay it through
SONIC in MuJoCo from the standing pose (the same check the live demo uses), and judge the executed motion
with simple geometric tests. Writes a JSON report and prints a pass table.

    python -m professor_action.action_bench --samples 20 --out runs/action-bench/edge-motion
"""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import mujoco
import numpy as np
from scipy.signal import find_peaks

from professor_action.kimodo_bridge import Reference, assemble, assess
from motion.sonic import ASSETS, FPS, G1Simulation, REST, body_metrics, rollout, session

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "runs/uno-face/build/edge-motion"

# Captions the tutor is likely to produce for each requested action.
ACTIONS = {
    "bow": ["Bow forward and straighten up", "Take a bow"],
    "wave": ["Wave hello with the right hand", "Wave to the student"],
    "high_five": ["Give a high five with the right hand", "Raise the right palm for a high five"],
    "point": ["Point at the student with the right hand", "Point forward"],
    "nod": ["Nod", "Nod in agreement"],
    "shrug": ["Shrug with both arms", "Shrug"],
    "clap": ["Clap both hands", "Clap your hands together"],
    "beckon": ["Beckon the student to come closer", "Wave the student over with one hand"],
}

# New phrasings that are not in the v2 training captions (professor_action/action_captions.py).
HELDOUT = {
    "bow": ["Give everyone a gracious bow", "Do a bow for the class"],
    "wave": ["Say hi with a wave of your hand", "Wave at me"],
    "high_five": ["High five me with your hand up", "Give me five"],
    "point": ["Point at me", "Aim your finger forward at the crowd"],
    "nod": ["Give me a nod", "Nod your head yes"],
    "shrug": ["Shrug like you don't know", "Do a shrug"],
    "clap": ["Give a round of applause", "Clap for the students"],
    "beckon": ["Gesture for me to come over", "Tell me to come closer with your hand"],
}

# Fresh confirmation set (2026-12-07): written after the selection settings were tuned on HELDOUT, used only to
# confirm the frozen setup. Not in the training captions or aliases.
HELDOUT2 = {
    "bow": ["Bow for the audience please", "Show us a respectful bow"],
    "wave": ["Wave goodbye to everyone", "Give the crowd a wave"],
    "high_five": ["Slap me a high five", "Let's high five"],
    "point": ["Point straight at the camera", "Show me which way is forward by pointing"],
    "nod": ["Nod if you agree", "Give a quick nod"],
    "shrug": ["Shrug your shoulders at me", "Act like you have no idea with a shrug"],
    "clap": ["Clap like you are impressed", "Applaud for me"],
    "beckon": ["Motion me to come closer", "Call me over with a hand gesture"],
}

def start_pose():
    return np.r_[[0, 0, .789, 1, 0, 0, 0], REST]


def execute(model, decoder, encoder, reference, start):
    sim = G1Simulation(model, decoder)
    sim.data.qpos[:] = start
    mujoco.mj_forward(model, sim.data)
    poses = [start.copy()]
    for i in range(len(reference.joints)):
        sim.step(reference.token(i, sim.orientation(), encoder))
        poses.append(sim.data.qpos.copy())
    return np.asarray(poses)


def judge(model, poses, action, contact=0.):
    """Return (passed, details). Body frame: x forward, y left, z up (pelvis-relative).

    `contact`: for kinematic references, the closest the hands can physically get (their collision shapes meet at
    ~5.5 cm in the simulator), so a clap that only closes past it is not counted."""
    m = body_metrics(model, poses)
    local, world = m["local"], m["points"]
    pitch = np.rad2deg(m["pitch"] - m["pitch"][0])
    sh_l, sh_r, wr_l, wr_r = local[:, 2], local[:, 3], local[:, 4], local[:, 5]
    rise_l, rise_r = wr_l[:, 2] - sh_l[:, 2], wr_r[:, 2] - sh_r[:, 2]
    d = dict(min_pelvis_m=float(poses[:, 2].min()),
             max_joint_step_deg=float(np.rad2deg(np.max(np.abs(np.diff(poses[:, 7:], axis=0))))),
             torso_pitch_peak_deg=float(pitch.max()), torso_pitch_final_deg=float(abs(pitch[-1])),
             left_wrist_rise_m=float(rise_l.max()), right_wrist_rise_m=float(rise_r.max()))
    balanced = d["min_pelvis_m"] > .60 and d["max_joint_step_deg"] <= 18 and d["torso_pitch_final_deg"] < 12
    d["balanced"] = bool(balanced)

    def side_of_active():
        return 1 if rise_r.max() >= rise_l.max() else 0

    ok = False
    if action == "bow":
        ok = pitch.max() >= 15 and abs(pitch[-1]) < 10
        d["margin"] = float(pitch.max())
    elif action == "nod":
        peaks, props = find_peaks(pitch, height=3, prominence=2.5)
        d["nod_peaks"] = int(len(peaks))
        d["margin"] = float(find_peaks(pitch, prominence=0)[1]["prominences"].max(initial=0))
        ok = len(peaks) >= 1 and pitch.max() < 25
    elif action in ("wave", "beckon"):
        s = side_of_active()
        wrist, rise = (wr_r, rise_r) if s else (wr_l, rise_l)
        other = rise_l if s else rise_r
        axis = 1 if action == "wave" else 0  # wave sweeps sideways, beckon pulls toward the body
        signal = wrist[:, axis]
        raised = rise > (-.05 if action == "wave" else -.25)
        sweep = signal[raised] if raised.sum() > 20 else signal
        peaks, _ = find_peaks(sweep, prominence=.03, distance=8)
        d.update(active_side="right" if s else "left", sweeps=int(len(peaks)), active_rise_m=float(rise.max()))
        sizes = np.sort(find_peaks(sweep, prominence=0, distance=8)[1]["prominences"])[::-1]
        d["margin"] = float(sizes[1]) if len(sizes) > 1 else 0.  # size of the second-biggest sweep
        if action == "wave":
            ok = rise.max() > .05 and rise.max() > other.max() + .07 and len(peaks) >= 2
        else:
            ok = wrist[:, 0].max() > .25 and len(peaks) >= 2
    elif action == "high_five":
        s = side_of_active()
        wrist, rise, other = (wr_r, rise_r, rise_l) if s else (wr_l, rise_l, rise_r)
        apex = int(np.argmax(rise))
        d.update(active_side="right" if s else "left", apex_forward_m=float(wrist[apex, 0]))
        ok = rise[apex] > .12 and rise[apex] - other[apex] > .15 and wrist[apex, 0] > .15
        d["margin"] = float(rise[apex] - other[apex])
    elif action == "point":
        reach = np.maximum(wr_l[:, 0], wr_r[:, 0])
        held = np.sum(reach > .40)
        level = np.where(wr_r[:, 0] >= wr_l[:, 0], rise_r, rise_l)
        d.update(max_forward_reach_m=float(reach.max()), frames_extended=int(held))
        ok = reach.max() > .40 and held >= 25 and -.25 < float(level[np.argmax(reach)]) < .30
        d["margin"] = float(held + 100 * (reach.max() - .40))
    elif action == "clap":
        gap = np.maximum(np.linalg.norm(wr_l - wr_r, axis=1), contact)
        front = np.minimum(wr_l[:, 0], wr_r[:, 0]) > .15
        closes, _ = find_peaks(-gap, height=-.12, prominence=.05, distance=8)
        closes = [c for c in closes if front[c]]
        d.update(min_hand_gap_m=float(gap.min()), claps=len(closes))
        ok = len(closes) >= 2
        d["margin"] = float(len(closes))
    elif action == "shrug":
        spread = np.abs(wr_l[:, 1]) + np.abs(wr_r[:, 1])
        lift = np.minimum(rise_l, rise_r)
        d.update(spread_gain_m=float(spread.max() - spread[0]), both_wrist_lift_m=float(lift.max() - lift[0]))
        ok = spread.max() - spread[0] > .10 and lift.max() - lift[0] > .08
        d["margin"] = float(min(spread.max() - spread[0] - .10, lift.max() - lift[0] - .08))
    d["right_action"] = bool(ok)
    return bool(ok and balanced), d


class EdgeMotion:
    name = "edge-motion action diffusion (laptop CPU)"

    def __init__(self):
        from head_display.motion import Motion
        self.tmp = tempfile.TemporaryDirectory(prefix="action-bench-")
        scratch = Path(self.tmp.name)
        folder = scratch / "assets/edge-motion"
        folder.mkdir(parents=True)
        (scratch / "data").mkdir()
        for name in ("speech-cond.onnx", "speech-velocity.onnx", "action-cond.onnx", "action-denoise.onnx", "scales.npz"):
            os.link(BUNDLE / name, folder / name)
        os.link(ROOT / "data/tokenizer.json", scratch / "data/tokenizer.json")
        self.motion = Motion(scratch)

    def generate(self, caption, rng, model, decoder):
        tokens = self.motion.action(caption, rng)
        return rollout(tokens, model, decoder), 50


class EdgeMotionV2:
    """Action diffusion v2: MiniLM caption embedding, trained on physics-filtered Kimodo takes."""

    def __init__(self, bundle, guidance=2.0, candidates=1, snap=False, iterations=18, first=None):
        from head_display.action_v2 import ActionV2
        from head_display.motion import control_rate
        self.model, self.control_rate = ActionV2(bundle, guidance=guidance, iterations=iterations), control_rate
        self.count, self.snap, self.first, self.sampled = candidates, snap, first, candidates
        if candidates > 1:
            from professor_action.action_select import FamilyIndex
            self.index = FamilyIndex(bundle)
        self.name = f"action diffusion v2 ({bundle}, guidance {guidance}, best of {candidates})"

    def generate(self, caption, rng, model, decoder):
        if self.model.target == "motion" and self.count > 1:
            # Same selection as the live worker: family from the caption text, kinematic check per candidate.
            from professor_action.action_select import choose, rank
            if self.snap:
                if not hasattr(self, "sim"):
                    self.sim = (decoder, session("model_encoder"))  # physics check for VERIFY families
                ranked, self.sampled = choose(self.model, self.index, model, caption, rng, start_pose(), self.count,
                                              self.first, self.sim)
                return ranked[0][0]
            family, _, _ = self.index.lookup(caption)
            return rank(model, self.model.candidates(caption, rng, self.count), family, start_pose())[0][0]
        if self.model.target == "motion":
            return self.model.qpos(caption, rng)  # tracked once by execute(), like the teacher's takes
        tokens = self.control_rate(self.model.sample(caption, rng, n=1)[0])
        return rollout(tokens, model, decoder), 50


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--actions", nargs="*", default=list(ACTIONS))
    parser.add_argument("--out", type=Path, default=ROOT / "runs/action-bench/edge-motion")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generator", choices=("v1", "v2"), default="v1")
    parser.add_argument("--bundle", type=Path, default=ROOT / "checkpoints/action-v2")
    parser.add_argument("--captions", choices=("bench", "heldout", "heldout2"), default="bench")
    parser.add_argument("--guidance", type=float, default=2.0, help="classifier-free guidance scale (v2)")
    parser.add_argument("--candidates", type=int, default=1, help="v2 motion: best of N by the runtime selection")
    parser.add_argument("--snap", action="store_true", help="v2 motion: blend the caption with its nearest training caption")
    parser.add_argument("--iterations", type=int, default=18, help="v2: denoising steps")
    parser.add_argument("--first", type=int, default=None, help="v2 snap: sample this many first; the rest only if none passes")
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(ASSETS / "robot/scene.xml"))
    decoder, encoder = session("model_decoder"), session("model_encoder")
    generator = EdgeMotion() if args.generator == "v1" else EdgeMotionV2(args.bundle, args.guidance, args.candidates, args.snap, args.iterations, args.first)
    start = start_pose()
    limits = model.jnt_range[1:]
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, table = [], {}
    for action in args.actions:
        captions = dict(bench=ACTIONS, heldout=HELDOUT, heldout2=HELDOUT2)[args.captions][action]
        passed = 0
        for k in range(args.samples):
            caption = captions[k % len(captions)]
            began = time.monotonic()
            try:
                qpos, rate = generator.generate(caption, rng, model, decoder)
                gen_s = time.monotonic() - began
                reference = assemble(qpos, rate, start, limits)
                poses = execute(model, decoder, encoder, reference, start)
                good, detail = judge(model, poses, action)
                np.save(args.out / f"{action}-{k:02d}.npy", poses.astype("f4"))
            except ValueError as error:
                gen_s, good, detail = time.monotonic() - began, False, dict(error=str(error))
            passed += good
            rows.append(dict(action=action, caption=caption, sample=k, passed=good, generate_s=round(gen_s, 3), sampled=getattr(generator, 'sampled', 1), **detail))
            print(json.dumps(rows[-1]), flush=True)
        table[action] = dict(passed=passed, samples=args.samples,
                             median_generate_s=float(np.median([r["generate_s"] for r in rows if r["action"] == action])))
    report = dict(generator=generator.name, samples=args.samples, table=table, rows=rows)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print("\nACTION        PASS   GEN(s)")
    for action, t in table.items():
        print(f"{action:12s} {t['passed']:2d}/{t['samples']:<3d} {t['median_generate_s']:.2f}")


if __name__ == "__main__":
    main()
