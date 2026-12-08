"""Score paired private voice recordings with the staged independent Whisper model."""
import argparse
from collections import Counter
import json
from math import gcd
from pathlib import Path
import re

import sherpa_onnx
from scipy.signal import resample_poly
import soundfile as sf


NUMBERS=dict(zip("one two three four five six seven eight nine ten".split(),map(str,range(1,11))))
TECHNICAL=set("accelerometer calibrated encoder feedback gear gyroscope imu latency matrix "
              "microphone milliamps motor mqtt quaternion stereo torque transformer yaw".split())


def normalized(text):
    text=text.lower()
    for original,replacement in (("m q t t","mqtt"),("i m u","imu"),("milli amps","milliamps")):
        text=re.sub(r"\b"+original+r"\b",replacement,text)
    return [NUMBERS.get(word,word) for word in re.findall(r"[a-z0-9]+(?:'[a-z]+)?",text)]


def edit_count(a,b):
    previous=list(range(len(b)+1))
    for i,left in enumerate(a,1):
        row=[i]
        for j,right in enumerate(b,1):
            row.append(min(row[-1]+1,previous[j]+1,previous[j-1]+(left!=right)))
        previous=row
    return previous[-1]


def occurrences(expected, heard, predicate):
    wanted=Counter(word for word in expected if predicate(word))
    actual=Counter(word for word in heard if predicate(word))
    return sum((wanted&actual).values()),sum(wanted.values())


def run(args):
    model=args.model
    recognizer=sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=str(model/"tiny.en-encoder.int8.onnx"), decoder=str(model/"tiny.en-decoder.int8.onnx"),
        tokens=str(model/"tiny.en-tokens.txt"), language="en", num_threads=2,
    )
    rows=[json.loads(line) for line in args.lines.read_text(encoding="utf8").splitlines()]
    report={}
    for take in args.take:
        label,folder=take.split("=",1)
        folder=Path(folder)
        details=[]
        for row in rows:
            audio,rate=sf.read(folder/(row["id"]+".wav"),dtype="float32")
            divisor=gcd(rate,16000)
            audio=resample_poly(audio,16000//divisor,rate//divisor)
            stream=recognizer.create_stream()
            stream.accept_waveform(16000,audio)
            recognizer.decode_stream(stream)
            heard=stream.result.text
            expected,actual=normalized(row["text"]),normalized(heard)
            matches,total=occurrences(expected,actual,TECHNICAL.__contains__)
            numeric,figures=occurrences(expected,actual,str.isdigit)
            details.append(dict(id=row["id"], heard=heard, expected_words=len(expected),
                                word_errors=edit_count(expected,actual),technical_matches=matches,
                                technical_count=total,numeric_matches=numeric,numeric_count=figures))
        measures={key:sum(row[key] for row in details) for key in
                  ("expected_words","word_errors","technical_matches","technical_count","numeric_matches","numeric_count")}
        report[label]=dict(lines=len(details),wer=measures["word_errors"]/measures["expected_words"],
                           **measures,details=details)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print({label:{key:value for key,value in data.items() if key!="details"} for label,data in report.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("model","lines","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--take",action="append",required=True)
    run(parser.parse_args())
