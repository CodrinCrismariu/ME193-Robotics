"""Common two-pass inference on the workstation and the UNO Q's Linux processor."""


def should_expand(reply):
    return bool(reply and not reply.startswith(("I will ","Hello!","I can help with robotics")))


def teaching_prompt(prompt,draft):
    question=" ".join(prompt.strip().split()[:22])
    return "Draft: "+draft+" Question: "+question


def choose_explanation(original,candidate):
    # A partial token limit completion is unsuitable for speech.
    if not candidate or candidate[-1] not in ".?!" or "<" in candidate:
        return original
    return candidate

