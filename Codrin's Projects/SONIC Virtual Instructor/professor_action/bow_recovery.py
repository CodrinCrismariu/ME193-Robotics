"""Guard the relaxed recovery of a plain bow."""
import re

import numpy as np

from motion.sonic import body_metrics


PLAIN_BOW = re.compile(
    r"(?:bend forward into a bow|(?:perform )?(?:a )?bow(?: forward| from the waist)?)"
    r"(?:,? (?:and |then )?(?:return upright|straighten up|stand back up))?[.!]?$",
    re.IGNORECASE,
)
RETURN = re.compile(r"(?:return upright|straighten up|stand back up)[.!]?$", re.IGNORECASE)
WRIST_LIMIT = .02


def relaxed_bow_requested(description, texts):
    """Recognize a plain bow or its two-step equivalent."""
    if len(texts) == 1:
        return bool(PLAIN_BOW.fullmatch(description.strip()))
    return (len(texts) == 2 and bool(PLAIN_BOW.fullmatch(texts[0].strip()))
            and bool(RETURN.fullmatch(texts[1].strip()))
            and bool(PLAIN_BOW.fullmatch(description.strip())))


def recovery_keys(final):
    return [dict(fraction=when,qpos=final.tolist(),effectors=["LeftHand","RightHand"])
            for when in (.59,.74)]


def shorten_recovery(model,qpos,fps):
    """Keep the completed bow if its native tail adds a second, unrequested gesture."""
    m=body_metrics(model,qpos)
    pitch=np.rad2deg(m["pitch"])
    wrists=m["points"][:,4:6,2]-m["points"][:,2:4,2]
    apex=int(np.argmax(pitch))
    if pitch[apex]-pitch[0]<15 or not (wrists[apex:].max()>WRIST_LIMIT):
        return qpos,None
    lift=apex+int(np.flatnonzero((wrists[apex:]>WRIST_LIMIT).any(axis=1))[0])
    count=max(2,round(.10*fps))
    relaxed=(abs(pitch)<=9.) & (wrists<-.14).all(axis=1)
    for stop in range(apex+count,lift):
        begin=stop-count+1
        if relaxed[begin:stop+1].all():
            return qpos[:stop+1],dict(native_bow_apex_frame=apex,removed_after_frame=stop,
                                       first_unrequested_lift_frame=lift)
    return qpos,None
