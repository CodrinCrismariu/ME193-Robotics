"""Bind contact arguments using learned span roles and the existing route and landmark parser."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from head_display.contact_language import ContactLanguage, MID, tokenize

MAX_WORDS = 56
TAG = ("none","hand-left","hand-right","hand-both","body-left","body-right",
       "body-same","body-opposite","body-bilateral","body-mid")
ANCHOR = "zzlandmark"


def anonymize(words, aliases):
    tokens = []
    i = 0
    while i < len(words):
        match = next((span for span in aliases if words[i:i+len(span)]==span), None)
        if match:
            tokens.append(ANCHOR)
            i += len(match)
        else:
            tokens.append(words[i])
            i += 1
    return tokens


def encode(words,vocabulary):
    ids = np.zeros(MAX_WORDS,dtype=np.int64)
    ids[:min(MAX_WORDS,len(words))] = [vocabulary.get(w,1) for w in words[:MAX_WORDS]]
    return ids


def decode(values,kind,defaults):
    # Role scores compete with unrelated-token evidence on the same span.
    score = values[:,1:]-values[:,:1]
    hand_index = 1+int(score[:,:3].max(0).argmax())
    hand = TAG[hand_index].split("-")[-1]
    if kind in MID:
        return hand,"mid",score.max(0)
    allowed = [4,5,8] if hand=="both" else [4,5,6,7]
    strength = score[:,np.asarray(allowed)-1].max(0)
    side = TAG[allowed[int(strength.argmax())]].split("-")[-1]
    if side=="same":
        side=hand
    elif side=="opposite":
        side="right" if hand=="left" else "left"
    old_hand,old_side=defaults
    if score[:,hand_index-1].max() <= 0:
        hand=old_hand
        if old_side in ("left","right") or old_side=="bilateral" and hand=="both":
            side=old_side
        elif side=="bilateral" and hand!="both":
            side=hand
    return hand,side,score.max(0)


class BindingLanguage(ContactLanguage):
    """Replace only effector and anchor side on existing contact-route predictions."""
    def __init__(self, base, binding):
        super().__init__(base)
        binding=Path(binding)
        config=json.loads((binding/"contact-bind.json").read_text(encoding="utf-8"))
        if config["tags"]!=list(TAG):
            raise ValueError("The binding checkpoint tag schema differs")
        self.binding_vocabulary=config["vocabulary"]
        self.aliases=config["aliases"]
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=opt.inter_op_num_threads=1
        opt.add_session_config_entry("session.intra_op.allow_spinning","0")
        self.binding=ort.InferenceSession(str(binding/"contact-bind.onnx"),opt,
                                          providers=["CPUExecutionProvider"])

    def predict(self,prompt):
        labels,confidence,attention=super().predict(prompt)
        if labels[0]!="contact":
            return labels,confidence,attention
        words=anonymize(tokenize(prompt),self.aliases)
        if not words:
            return labels,confidence,attention
        ids=encode(words,self.binding_vocabulary)
        values=self.binding.run(None,{"ids":ids[None]})[0][0,:len(words)]
        labels[1],labels[3],_=decode(values,labels[2],(labels[1],labels[3]))
        # Expose v1 confidence only for the unchanged fields.
        confidence[1]=confidence[3]=None
        return labels,confidence,attention

