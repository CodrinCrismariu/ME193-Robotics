"""Choose among several generated action candidates before the physics preflight.

The tutor's free-text description is matched to the nearest training caption (same MiniLM embedding the model is
conditioned on) to find which action family it asks for. Each candidate's kinematic reference is then checked with
that family's geometric test from action_bench (sweeps for a wave, two hand closures for a clap, ...). This uses only
the description, never a benchmark label, so the live system and the benchmark select the same way.

    python -m professor_action.action_select --data data/action-v2.npz --bundle checkpoints/action-v2m-30k
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

INDEX = "family-index.npz"


class FamilyIndex:
    """Description -> (action family, cosine similarity) via the nearest training caption."""

    def __init__(self, folder, threshold=.55):
        from head_display.action_text import CaptionEncoder
        with np.load(Path(folder) / INDEX) as z:
            self.embeddings, self.families = z["embeddings"].astype("f4"), z["families"]
        self.text = CaptionEncoder(threads=1)
        self.threshold = threshold

    def __call__(self, caption):
        family, similarity, _ = self.lookup(caption)
        return family, similarity

    def lookup(self, caption):
        """(family or None, similarity, conditioning embedding). With a confident match the description's
        embedding is blended with its nearest training caption, pulling unusual wording toward one the model knows."""
        own = self.text(caption)
        similarity = self.embeddings @ own
        best = int(np.argmax(similarity))
        if similarity[best] < self.threshold:
            return None, float(similarity[best]), own
        blend = own + self.embeddings[best]
        return str(self.families[best]), float(similarity[best]), (blend / np.linalg.norm(blend)).astype("f4")


def reference_poses(qpos, rate, start, limits):
    """The tracker's kinematic target (approach, motion, return) as qpos rows."""
    from professor_action.kimodo_bridge import assemble
    reference = assemble(qpos, rate, start, limits)
    quat = Rotation.from_matrix(reference.rotations).as_quat()[:, [3, 0, 1, 2]]
    return np.column_stack((np.tile(start[:3], (len(quat), 1)), quat, reference.joints))


# Early stop: the smallest kinematic margin at which >= ~92% of references kept the action through physics
# (calibrated on HELDOUT captions, runs/action-bench/margin-calib.json). Families not listed stop on a pass.
STRONG = {"wave": .072, "beckon": .048, "point": 135., "high_five": .61}
# The kinematic test does not predict these through tracking (clap: hand contact and fast closes are lost at random),
# so the top candidates are simulated and the first that keeps the action is chosen.
VERIFY = {"clap"}


def scored(model, candidates, family, start):
    """[(key, candidate, passed, margin)] best first. Without a known family only balance is checked."""
    from professor_action.action_bench import ACTIONS, judge
    limits = model.jnt_range[1:]
    rows = []
    for i, (qpos, rate) in enumerate(candidates):
        try:
            poses = reference_poses(qpos, rate, start, limits)
        except ValueError:
            continue
        if family in ACTIONS:
            passed, detail = judge(model, poses, family)
        else:
            passed, detail = judge(model, poses, "bow")
            passed = bool(detail["balanced"])
            detail["margin"] = 0.  # balance only; the bow depth must not decide an unrelated movement
        # Passing first, then the largest margin over the family's test (a wave with the biggest sweeps keeps
        # them through tracking; preferring smooth candidates picked the weakest motions).
        margin = detail.get("margin", 0.)
        rows.append(((not passed, -margin, detail["max_joint_step_deg"], i), candidates[i], passed, margin))
    rows.sort(key=lambda row: row[0])
    return rows


def rank(model, candidates, family, start):
    """Candidates [(qpos, rate)] sorted best first, with whether each passed the family's kinematic test."""
    return [(candidate, passed) for _, candidate, passed, _ in scored(model, candidates, family, start)]


def confident(rows, family):
    return bool(rows) and rows[0][2] and rows[0][3] >= STRONG.get(family, -np.inf)


def verify(model, sim, rows, family, start, top=3):
    """Simulate the top passing candidates in rank order and move the first that keeps `family` in physics to the
    front (one at a time: the simulation holds the GIL, so threads gave no speed-up). `sim` = (decoder, encoder).
    Returns rows and the number simulated."""
    from professor_action.action_bench import execute, judge
    from professor_action.kimodo_bridge import Reference, assemble
    limits = model.jnt_range[1:]
    tried = 0
    for row in [row for row in rows if row[2]][:top]:
        tried += 1
        qpos, rate = row[1]
        try:
            reference = assemble(qpos, rate, start, limits)
            # The family's movement ends 15 frames into the return to rest (approach 30 + motion + follow 30 +
            # hold 30 frames); the rest of the return is not simulated.
            reference = Reference(reference.joints[:-45], reference.rotations[:-45])
            kept = judge(model, execute(model, *sim, reference, start), family)[0]
        except ValueError:
            kept = False
        if kept:
            return [row] + [other for other in rows if other is not row], tried
    return rows, tried


def choose(generator, index, model, caption, rng, start, total=10, first=None, sim=None):
    """Best candidate for a description: [(candidate, passed)] best first, and how many were sampled.

    With `first`, sample that many and stop when the best clears the family's STRONG margin; only otherwise sample
    the remaining `total - first`. With `sim` (decoder, encoder), VERIFY families are checked in physics."""
    family, _, embedding = index.lookup(caption)  # snapped toward the nearest known caption
    batch = generator.candidates(caption, rng, first or total, embedding)
    rows = scored(model, batch, family, start)
    if first and first < total and not confident(rows, family):
        batch += generator.candidates(caption, rng, total - first, embedding)
        rows = scored(model, batch, family, start)
    if sim is not None and family in VERIFY:
        rows, _ = verify(model, sim, rows, family, start)
    return [(candidate, passed) for _, candidate, passed, _ in rows], len(batch)


def build(data, bundle):
    d = np.load(data)
    families, aliases = d["families"], d["alias_matrix"]
    votes = [Counter() for _ in d["captions"]]
    for row, family in zip(aliases, families):
        for j in row[row >= 0]:
            votes[j][family] += 1
    labels = np.array([v.most_common(1)[0][0] for v in votes])
    np.savez(Path(bundle) / INDEX, embeddings=d["embeddings"].astype("f4"), families=labels, captions=d["captions"])
    return len(labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/action-v2.npz"))
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.data, args.bundle), "captions ->", args.bundle / INDEX)


if __name__ == "__main__":
    main()
