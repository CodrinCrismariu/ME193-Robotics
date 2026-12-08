"""Transcribe digitally generated prompt WAVs on the Uno Q."""
import json
from pathlib import Path
import time
from urllib.request import Request,urlopen
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd
from head_display.voice import recognizer

ROOT=Path.home()/"sonic-instructor"
folder=ROOT/"checks/action-head"
model=recognizer(ROOT)
rows=[]
for name in ("echo","ice","sensor","quantum","circuit","command","definition"):
    row={"id":name}
    for kind in ("source",):
        samples,sr=sf.read(folder/"questions"/f"{name}-{kind}.wav",dtype="float32")
        g=gcd(sr,16000);samples=resample_poly(samples,16000//g,sr//g).astype("f4")
        st=model.create_stream();t=time.monotonic()
        st.accept_waveform(16000,samples);model.decode_stream(st)
        row[kind]=st.result.text.strip()
        row[kind+"_asr_s"]=round(time.monotonic()-t,3)
    rows.append(row)
    print(row,flush=True)
(folder/"results/questions.json").write_text(json.dumps(rows,indent=2))

