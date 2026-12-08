"""Professor playback activity from actual PCM and its scheduled audio clock."""
from dataclasses import dataclass
import re
import wave

import numpy as np


RATE = 50
HEARTBEAT_LIFETIME = .36


def cue_time(words,cue,*,last_match=False):
    def terms(text):
        return re.findall(r"[a-z0-9']+",text.lower().replace("’","'"))
    query=terms(cue)
    tokens=[v for a,b,w in words for v in [(a,b,terms(w))] if v[2]]
    matches=[(tokens[i][0],tokens[i+len(query)-1][1]) for i in range(len(tokens)-len(query)+1)
             if [x[2] for x in tokens[i:i+len(query)]]==[[q] for q in query]] if query else []
    if not matches or (len(matches)!=1 and not last_match):
        raise ValueError("Could not verify the requested spoken cue exactly once")
    a,b=matches[-1] if last_match else matches[0]
    return .5*(a+b)


def samples_mask(samples, rate):
    """Return one Boolean per 20 ms of mono PCM, including a partial last tick.

    RMS attack is -40.9 dBFS. After attack, a lower release threshold and up
    to 120 ms of hold bridge syllables. One 20 ms tick of lookahead covers onset.
    Neither hold nor lookahead extends beyond this PCM clip.
    """
    audio = np.asarray(samples)
    if audio.ndim != 1 or rate < RATE or audio.dtype.kind not in "if":
        raise ValueError("Speech activity requires mono signed PCM or floating-point audio")
    if not len(audio):
        return np.empty(0, dtype=bool)
    scale = float(-np.iinfo(audio.dtype).min) if audio.dtype.kind == "i" else 1.
    frames = (len(audio) * RATE + rate - 1) // rate
    edges = np.minimum(len(audio), (np.arange(frames + 1) * rate + RATE // 2) // RATE)
    cumulative = np.r_[0., np.cumsum(np.square(audio.astype("float64") / scale))]
    levels = np.diff(cumulative[edges]) / np.maximum(1, np.diff(edges))
    attack, release = 10 ** (-40.9 / 10), 10 ** (-46 / 10)
    result = np.empty(frames, dtype=bool)
    held = 0
    for index, level in enumerate(levels):
        if level >= (release if held else attack):
            held = 7
        result[index] = held > 0
        held = max(0, held - 1)
    result[:-1] |= result[1:]
    return result


def wav_mask(path):
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError("Professor playback must be 16-bit mono PCM")
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
        return samples_mask(samples, source.getframerate())


@dataclass(frozen=True)
class PlaybackWindow:
    mask: np.ndarray
    start: float
    seconds: float
    offset: float = 0.

    def speaking(self, now):
        if now < self.start or now >= self.start + self.seconds:
            return False
        elapsed = now - self.start
        tick = int((self.offset + elapsed) * RATE + 1.e-9)
        return tick < len(self.mask) and bool(self.mask[tick])


def browser_window(mask, seconds, update, received):
    """Translate an owner's Web Audio schedule into the server monotonic clock."""
    if update.get("playing") is False:
        return None
    if update.get("playing") is not True:
        raise ValueError("Expected a playback state")
    offset, delay, rtt = (update.get(key, 0.) for key in ("offset", "delay", "rtt"))
    if not all(type(value) in (float, int) and np.isfinite(value) for value in (offset, delay, rtt)):
        raise ValueError("Invalid playback timing")
    if not 0 <= offset <= seconds + .1 or not 0 <= delay <= 1 or not 0 <= rtt <= 2:
        raise ValueError("Playback timing is out of range")
    if offset >= seconds:
        return None
    duration = seconds - offset
    if update.get("clockHeartbeat") is True:
        duration = min(duration, HEARTBEAT_LIFETIME)
    return PlaybackWindow(mask, received + delay - min(.15, rtt / 2), duration, offset)


class PlaybackActivity:
    """Independently track audio windows by turn and reserved reference offset."""

    def __init__(self):
        self.windows = {}
        self.source_turn = None
        self.sources = {}

    def remember(self, turn, part, data, cancelled):
        # Retain just the current turn, including data whose reservation expired
        # while the tablet was priming or its audio device was suspended.
        if turn != self.source_turn:
            self.sources.clear()
            self.source_turn = turn
        self.sources[part] = (data,cancelled)

    def playhead(self, now):
        for (turn,part),window in self.windows.items():
            if turn != self.source_turn or part not in self.sources:
                continue
            if window.start <= now < window.start+window.seconds:
                index = int((window.offset+now-window.start)*RATE + 1.e-9)
                data,cancelled = self.sources[part]
                if not cancelled.is_set() and 0 <= index < len(data):
                    return turn,part,data,index
        return None

    def update(self, turn, part, window):
        key = (turn, part)
        if window is None:
            self.windows.pop(key, None)
        else:
            self.windows[key] = window

    def clear(self, turn):
        for key in tuple(self.windows):
            if key[0] == turn:
                del self.windows[key]

    def speaking(self, now):
        result = False
        for key, window in tuple(self.windows.items()):
            if now >= window.start + window.seconds:
                del self.windows[key]
            elif window.speaking(now):
                result = True
        return result
