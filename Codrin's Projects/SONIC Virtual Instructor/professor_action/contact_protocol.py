"""Frozen contact language benchmark labels, independent of all pose evaluators."""
# Slots are effector, landmark kind, landmark side, and displacement primitive.
# The tuples distinguish an unqualified joint contact from an explicit spatial relation.
ORIGINAL = {
    "behind-1": ("both", "pelvis", "mid", "back"),
    "behind-2": ("both", "pelvis", "mid", "back"),
    "knee-1": ("left", "knee", "right", "near"),
    "knee-2": ("left", "knee", "right", "near"),
    "crown-1": ("both", "head", "mid", "top"),
    "crown-2": ("both", "head", "mid", "top"),
    "shoulder-1": ("left", "shoulder", "right", "near"),
    "shoulder-2": ("left", "shoulder", "right", "near"),
}
PRIOR_FRESH = {
    "palms-posterior": ("both", "pelvis", "mid", "back"),
    "contralateral-knee": ("left", "knee", "right", "front"),
    "upper-head": ("both", "head", "mid", "top"),
    "contralateral-shoulder": ("left", "shoulder", "right", "near"),
    "own-elbow": ("right", "elbow", "left", "outer"),
    "both-lateral-hips": ("both", "hip", "bilateral", "outer"),
}
NEW = {
    "waist-posterior-new": ("At the small of your back, join your two palms and pause.", ("both", "pelvis", "mid", "back")),
    "knee-mirror-new": ("With the right palm, make contact with the opposite knee.", ("right", "knee", "left", "near")),
    "head-pair-new": ("Raise your two palms to the uppermost surface of your head and leave them there briefly.", ("both", "head", "mid", "top")),
    "shoulder-mirror-new": ("Give your left shoulder a light tap using only the right hand.", ("right", "shoulder", "left", "near")),
    "hip-back-new": ("Place one palm behind each hip joint.", ("both", "hip", "bilateral", "back")),
    "elbow-top-new": ("Use your left palm on the upper side of your right elbow.", ("left", "elbow", "right", "top")),
    "chest-forward-new": ("Hold your right palm a little forward of the middle of your chest.", ("right", "torso", "mid", "front")),
    "head-low-new": ("Put the left palm underneath your chin.", ("left", "head", "mid", "bottom")),
    "speech-no-demo-new": ("Could you explain how people put a hand on a shoulder, without acting it out?", "speech"),
    "speech-verb-new": ("Describe the purpose of a knee brace. Keep both hands at rest.", "speech"),
    "speech-general-new": ("Why does a lower gear increase torque at the wheels?", "speech"),
    "legacy-bow-new": ("Take a short bow before answering the question.", "legacy"),
    "legacy-step-new": ("Make two short steps to the left.", "legacy"),
    "legacy-wave-new": ("Greet the audience with a wave of your raised right hand.", "legacy"),
}


def signature(slots):
    hand, anchor, side, relation = slots
    if hand == "both":
        binding = side if side in ("mid", "bilateral") else "one_side"
    elif side == "mid":
        binding = "mid"
    else:
        binding = "same" if hand == side else "opposite"
    return hand == "both", anchor, binding, relation


# Block the complete semantic combinations and their mirror forms in all train
# and development examples. List transport-only JSON units outside this code.
EXCLUDED = {signature(item) for item in (*ORIGINAL.values(), *PRIOR_FRESH.values(),
             *(expect for _, expect in NEW.values() if isinstance(expect, tuple)))}
