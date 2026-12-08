"""Filter Kimodo v2 teacher takes through SONIC physics and encode the keepers for action diffusion v2.

Each take is replayed by the real SONIC controller in MuJoCo from the standing pose (same path as the live demo)
and judged with action_bench's geometric tests for its family (demo families) or for balance only (the others).
Sided captions must also use the named hand. Accepted reference motions are resampled to 4 s at 50 Hz and encoded
into 50 native SONIC tokens; their left/right mirrors are added with the caption's side swapped.

    python -m professor_action.kimodo_v2_data --takes data/professor-action/kimodo-v2 --out data/action-v2.npz
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re

import numpy as np

FRAMES, STRIDE = 200, 4
_state = {}


def _init():
    import mujoco
    from motion.sonic import ASSETS, session
    model = mujoco.MjModel.from_xml_path(str(ASSETS / "robot/scene.xml"))
    _state.update(model=model, decoder=session("model_decoder"), encoder=session("model_encoder"),
                  limits=model.jnt_range[1:])


def judge_take(path):
    from professor_action.action_bench import ACTIONS, execute, judge, start_pose
    from professor_action.kimodo_bridge import assemble
    with np.load(path) as z:
        qpos, fps, meta = z["qpos"].astype(np.float64), float(z["fps"]), json.loads(str(z["meta"]))
    family, side = meta["families"][0], meta["side"]
    row = dict(path=str(path), id=meta["id"], family=family, side=side, caption=meta["texts"][0],
               sample=meta.get("sample"))
    try:
        start = start_pose()
        reference = assemble(qpos, fps, start, _state["limits"])
        poses = execute(_state["model"], _state["decoder"], _state["encoder"], reference, start)
        demo = family if family in ACTIONS else "balance"
        good, detail = judge(_state["model"], poses, demo if demo != "balance" else "bow")
        if demo == "balance":
            good = bool(detail["balanced"])
        if good and side in ("left", "right") and detail.get("active_side") not in (None, side):
            good, detail["wrong_side"] = False, True
        row.update(passed=bool(good), **{k: v for k, v in detail.items() if not isinstance(v, (list, dict))})
    except ValueError as error:
        row.update(passed=False, error=str(error))
    return row


def resample(q, fps):
    from training.prepare_motion import sampled
    seconds = (len(q) - 1) / fps
    phase = np.linspace(0, len(q) - 1, FRAMES) if seconds <= 4.0 else np.arange(FRAMES) * fps / 50.
    return sampled(q, np.clip(phase, 0, len(q) - 1))


def swap_side(text):
    return re.sub(r"\b(left|right)\b", lambda m: "right" if m.group(1) == "left" else "left", text)


def aliases_for(row, table):
    """Casual captions for an accepted take: its family's spoken aliases, sided ones on the hand the take used."""
    hand = row["side"] if row["side"] in ("left", "right") else row.get("active_side")
    out = []
    for caption in table.get(row["family"], []):
        if "{side}" in caption:
            if hand in ("left", "right"):
                out.append(caption.format(side=hand))
        else:
            out.append(caption)
    return out


def alias_matrix(alias_sets, vocab):
    """[examples, most aliases] caption indices, padded with -1; the trainer samples one valid column per step."""
    lookup = {t: i for i, t in enumerate(vocab)}
    matrix = -np.ones((len(alias_sets), max(len(a) for a in alias_sets)), np.int32)
    for i, names in enumerate(alias_sets):
        matrix[i, :len(names)] = [lookup[n] for n in names]
    return matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--takes", type=Path, nargs="+", default=[Path("data/professor-action/kimodo-v2")])
    parser.add_argument("--out", type=Path, default=Path("data/action-v2.npz"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    paths = sorted(p for folder in args.takes for p in folder.glob("*.npz") if not p.name.endswith(".part.npz"))
    cached = args.out.with_suffix(".judged.json")
    known = {}
    if cached.exists():  # Judging is the slow part (about 1.5 s per take); reuse earlier verdicts.
        known = {r["path"]: r for r in json.loads(cached.read_text())}
    todo = [p for p in paths if str(p) not in known]
    with ProcessPoolExecutor(args.workers, initializer=_init) as pool:
        rows = []
        for i, row in enumerate(pool.map(judge_take, todo, chunksize=4)):
            rows.append(row)
            if (i + 1) % 50 == 0:
                print(i + 1, "/", len(todo), "judged", flush=True)
    rows += [known[str(p)] for p in paths if str(p) in known]
    cached.write_text(json.dumps(rows, default=str))
    report = defaultdict(Counter)
    for r in rows:
        report[r["family"]]["takes"] += 1
        report[r["family"]]["passed"] += r["passed"]
    print("\nFAMILY        PASS / TAKES (Kimodo teacher through SONIC physics)")
    for family, c in sorted(report.items()):
        print(f"{family:13s} {c['passed']:4d} / {c['takes']}")

    from training.prepare_motion import BatchEncoder, reflected
    from motion.sonic import g1_observations
    from head_display.action_text import CaptionEncoder
    encoder, captions = BatchEncoder(), CaptionEncoder(threads=4)
    sample_frames = np.arange(0, FRAMES, STRIDE)
    from professor_action.action_captions import ALIASES
    from head_display.motion_features import to_features
    tokens, motion, texts, families, sources, mirrored, alias_sets = [], [], [], [], [], [], []
    for r in rows:
        if not r["passed"]:
            continue
        with np.load(r["path"]) as z:
            q = resample(z["qpos"].astype(np.float64), float(z["fps"]))
        for flip in (False, True):
            take = reflected(q) if flip else q
            obs = g1_observations(take[:, 7:], take[:, 3:7], sample_frames)
            tokens.append(encoder(obs))
            motion.append(to_features(take[::2]))  # 100 kinematic frames at 25 Hz
            names = [r["caption"]] + aliases_for(r, ALIASES)
            names = [swap_side(n) for n in names] if flip else names
            texts.append(names[0])
            alias_sets.append(list(dict.fromkeys(names)))
            families.append(r["family"])
            sources.append(r["id"])  # a caption's takes and mirrors stay in the same split
            mirrored.append(flip)
    vocab = sorted({n for names in alias_sets for n in names})
    embeddings = np.stack([captions(t) for t in vocab])
    np.savez_compressed(args.out, tokens=np.asarray(tokens, np.float16), motion=np.asarray(motion, np.float32), text_index=np.array([vocab.index(t) for t in texts]),
                        captions=np.array(vocab), embeddings=embeddings, families=np.array(families),
                        sources=np.array(sources), mirrored=np.array(mirrored), alias_matrix=alias_matrix(alias_sets, vocab))
    args.out.with_suffix(".report.json").write_text(json.dumps(dict(
        table={f: dict(c) for f, c in report.items()}, rows=rows), indent=1, default=str))
    print(len(tokens), "encoded examples,", len(vocab), "captions ->", args.out)


if __name__ == "__main__":
    main()
