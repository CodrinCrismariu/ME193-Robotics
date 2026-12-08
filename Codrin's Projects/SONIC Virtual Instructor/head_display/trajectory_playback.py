"""Map committed words and PCM onto look-ahead for the closed-loop motion generator."""
from dataclasses import dataclass
import json
import re

import numpy as np

from head_display.speech_activity import wav_mask
from head_display.trajectory import BLOCK, BLOCKS, CONTROL_HZ, FEATURES
from motion.speech_features import acoustic, estimate_words, waveform


@dataclass(frozen=True)
class MotionPart:
    features: np.ndarray
    voiced: np.ndarray
    instruction: np.ndarray
    cue_tick: int | None


def words_in(value):
    return re.findall(r"[\w']+", value.lower())


def action_embedding(meaning, description):
    terms = description.split()
    if not terms:
        return np.zeros(384,"f4")
    values = meaning.encode([(0.,0.,w) for w in terms])
    vector = values.mean(axis=0)
    return vector/max(float(np.linalg.norm(vector)),1.e-8)


def motion_part(folder, text, meaning, instruction, phrase, first):
    mask = wav_mask(folder/"voice.wav")
    samples = waveform(folder/"voice.wav")
    clock = folder/"voice-words.json"
    words = json.loads(clock.read_text()) if clock.is_file() else []
    if not words:
        words = estimate_words(text,len(samples)/16000)
    times = np.arange(0,len(mask),BLOCK)/CONTROL_HZ
    features = np.column_stack((meaning.frames(words,times),acoustic(samples,times,words))).astype("f2")
    terms = words_in(phrase)
    heard = [w.lower() for _,_,w in words]
    cue = 0 if first and not terms else None
    if terms:
        for i in range(len(heard)-len(terms)+1):
            if heard[i:i+len(terms)]==terms:
                a,b = words[i][0],words[i+len(terms)-1][1]
                cue = min(len(mask)-1,max(0,round((a+b)*CONTROL_HZ/2)))
                break
    return MotionPart(features,mask,instruction,cue)


def silent_part(instruction, ticks):
    return MotionPart(np.zeros(((ticks+BLOCK-1)//BLOCK,FEATURES),"f2"),np.zeros(ticks,bool),instruction,0)


class TrajectoryPlayback:
    def __init__(self):
        self.programs = {}
        self.turn = None
        self.parts = {}
        self.cue = None
        self.instruction = np.zeros(384,"f4")
        self.frame = None
        self.end_tick = None
        self.progress = 0.
        self.preview = np.arange(BLOCKS)*BLOCK

    def add(self, turn, offset, part):
        if turn not in self.programs:
            self.programs = {key:track for key,track in self.programs.items() if key==self.turn}
            self.programs[turn] = {}
        self.programs[turn][offset] = part

    def finish(self, turn, tick):
        if turn==self.turn:
            self.end_tick = tick
        else:
            self.programs.pop(turn,None)

    def inputs(self, turn, frame, tick):
        if frame>=0 and turn in self.programs and turn!=self.turn:
            self.turn = turn
            self.parts = self.programs[turn]
            self.end_tick = None
        live = turn==self.turn and frame>=0
        if live:
            self.frame = frame
        if self.frame is None:
            return None
        end = self.end_tick is not None and tick>=self.end_tick
        data = np.zeros((BLOCKS,FEATURES),"f4")
        voiced = np.zeros(BLOCKS,bool)
        event = np.zeros(BLOCKS,"f4")
        indices = self.frame+self.preview
        part = next(iter(self.parts.values()))
        self.cue = min((i+x.cue_tick for i,x in self.parts.items() if x.cue_tick is not None),default=None)
        instruction = (part.instruction if not end and self.cue is not None and self.cue<=indices[-1]+BLOCK
                       else self.instruction)
        self.progress = (self.frame-self.cue)/CONTROL_HZ if self.cue is not None else 0.
        if live and not end:
            for offset, part in self.parts.items():
                local = indices-offset
                valid = (local>=0)&(local<len(part.voiced))
                data[valid] = part.features[local[valid]//BLOCK]
                voiced[valid] = [part.voiced[i:i+BLOCK].any() for i in local[valid]]
            if self.cue is not None:
                event[(indices<=self.cue)&(self.cue<indices+BLOCK)] = 1
        return data,instruction,voiced,end,event
