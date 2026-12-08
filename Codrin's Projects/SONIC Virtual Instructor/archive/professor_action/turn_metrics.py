"""Summarize original browser playback times for fresh, digitally supplied speech turns."""
import argparse
import json
from pathlib import Path
import numpy as np

def measure(folder):
    rows=json.loads((folder/"timings.json").read_text())
    tests=[]
    for r in rows:
        browser=r["browser"];events=json.loads((folder/r["label"]/"timings.json").read_text())
        marks={}
        for e in events:marks.setdefault(e["event"],e["t"])
        longest=streak=0.;gaps=[]
        for j,v in enumerate(browser):
            gap=0. if not j else max(0.,v["epoch"]-(browser[j-1]["epoch"]+browser[j-1]["seconds"]))
            if j:gaps.append(gap)
            if gap>.020:streak=0.
            streak+=v["seconds"];longest=max(longest,streak)
        receipt=dict(label=r["label"],heard=r["heard"],first_word_s=r["first_word_s"],parts=len(browser),
                     playback_duration_s=sum(v["seconds"] for v in browser),largest_extra_gap_s=max(gaps,default=0.),
                     longest_playback_without_extra_gap_over_20ms_s=longest,wall_from_upload_to_plan_s=marks.get("planning_complete"),
                     first_committed_text_s=marks.get("first_text"),first_motion_s=marks.get("first_motion_block"),
                     motion_packets_received=r["received_packets"],motion_packets_offered=r["offered_packets"])
        tests.append(receipt)
    values=[r["first_word_s"] for r in tests]
    result=dict(turns=len(tests),median_question_end_to_first_audible_word_s=float(np.median(values)),p90_s=float(np.quantile(values,.9)),
                under_five=sum(x<5 for x in values),turns_with_20s_uninterrupted=sum(r["longest_playback_without_extra_gap_over_20ms_s"]>=20 for r in tests),
                rule="A playback gap is elapsed time beyond the scheduled end of the previous part. Twenty milliseconds is one SONIC tick.",details=tests)
    (folder/"summary.json").write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k not in ("details","rule")})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);measure(p.parse_args().folder)

