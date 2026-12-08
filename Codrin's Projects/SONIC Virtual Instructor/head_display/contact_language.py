"""Run a learned contact-language model and materialize its geometry primitives."""
from __future__ import annotations

import json
from pathlib import Path
import re
import time

import numpy as np
import onnxruntime as ort

ROUTES = ("speech", "legacy", "contact")
HANDS = ("left", "right", "both")
KINDS = ("head", "torso", "pelvis", "shoulder", "elbow", "knee", "hip")
SIDES = ("mid", "left", "right", "bilateral")
RELATIONS = ("near", "front", "back", "top", "bottom", "outer", "inner")
CLASSES = (ROUTES, HANDS, KINDS, SIDES, RELATIONS)
WINDOW = 42
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
MID = {"head", "torso", "pelvis"}


def tokenize(text):
    return WORD.findall(text.casefold().replace("’", "'"))


def encode(text, vocabulary):
    words = tokenize(text)[:WINDOW - 1]
    ids = [vocabulary[word] if word in vocabulary else 1 for word in words]
    return np.asarray([2, *ids, *([0] * (WINDOW - len(ids) - 1))], dtype=np.int64)


def build_contacts(slots, geometry):
    hand, kind, side, relation = slots
    selected = HANDS[:2] if hand == "both" else (hand,)
    if (kind in MID and side != "mid") or (kind not in MID and side == "mid") or (side == "bilateral" and hand != "both"):
        raise ValueError("Inconsistent landmark side and effector count")
    if side == "mid" and relation in ("outer", "inner"):
        raise ValueError("Lateral relation requires a sided landmark")
    contacts = []
    for effector in selected:
        landmark_side = effector if side == "bilateral" else side
        anchor = kind if side == "mid" else f"{landmark_side}_{kind}"
        half_width = geometry["palm_half_width_m"]
        if relation in ("near", "front", "back"):
            axis, sign = 0, -1 if relation == "back" else 1
        elif relation in ("top", "bottom"):
            axis, sign = 2, -1 if relation == "bottom" else 1
        else:
            axis, sign = 1, (1 if landmark_side == "left" else -1) * (1 if relation == "outer" else -1)
        offset = np.zeros(3)
        # One primitive for every landmark. Dimensions come from the robot mesh.
        surface = geometry["surface_support_m"][anchor][axis][int(sign > 0)]
        offset[axis] = sign * (surface + geometry["palm_half_thickness_m"])
        if hand == "both" and side != "bilateral":
            spread_axis = 0 if axis == 1 else 1
            offset[spread_axis] = half_width * (1 if effector == "left" else -1)
        if not np.isfinite(offset).all() or np.max(np.abs(offset)) > .45:
            raise ValueError("Morphology returned an invalid contact offset")
        contacts.append(dict(hand=effector, anchor=anchor, offset=np.round(offset, 5).tolist()))
    return contacts


def cue_anchor(utterance, token_scores, vocabulary):
    """Use the learned anchor attention on the original utterance's visible words."""
    words = tokenize(utterance)[:WINDOW - 1]
    if not words:
        return None, None
    learned = [(float(token_scores[i + 1]), i, word) for i, word in enumerate(words) if word in vocabulary]
    if not learned:
        return None, None
    score, index, word = max(learned)
    return word, dict(method="learned anchor attention", word_index=index, attention=score)


class ContactLanguage:
    def __init__(self, folder):
        folder = Path(folder)
        self.folder = folder
        config = json.loads((folder / "contact-language.json").read_text(encoding="utf-8"))
        self.vocabulary = config["vocabulary"]
        self.geometry = config["geometry"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(str(folder / "contact-language.onnx"), options, providers=["CPUExecutionProvider"])

    def predict(self, prompt):
        values, attention = self.net.run(None, {"ids": encode(prompt, self.vocabulary)[None, :]})
        scores = []
        decoded = []
        index = 0
        for labels in CLASSES:
            logits = values[0, index:index + len(labels)]
            weight = np.exp(logits - logits.max())
            label = int(np.argmax(logits))
            decoded.append(labels[label])
            scores.append(float(weight[label] / weight.sum()))
            index += len(labels)
        return decoded, scores, attention[0]

    def parse(self, prompt, utterance=""):
        started = time.perf_counter()
        labels, confidence, _ = self.predict(prompt)
        route, *slots = labels
        cue, provenance = None, None
        error = None
        if route == "contact":
            try:
                contacts = build_contacts(slots, self.geometry)
                if utterance:
                    utterance_labels, _, utterance_attention = self.predict(utterance)
                    if utterance_labels[2] == slots[1]:
                        cue, provenance = cue_anchor(utterance, utterance_attention[2], self.vocabulary)
                goals = dict(mode="reach", intent="contact", contacts=contacts, cue=cue)
            except (ValueError, KeyError) as exc:
                goals = None
                error = str(exc)
        else:
            goals = dict(mode="ordinary", intent=route, contacts=[], cue=None)
        return dict(goals=goals, error=error, slots=slots if route == "contact" else None,
                    confidence=dict(zip(("route", "effector", "landmark", "side", "relation"), confidence)),
                    cue_provenance=provenance, input_tokens=min(WINDOW, len(tokenize(prompt)) + 1),
                    elapsed_seconds=time.perf_counter() - started)
