"""Write the final course validation report from persisted audio schedules and G1 traces."""
import argparse
import json
from pathlib import Path

import numpy as np
from professor_action.turn_metrics import measure


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def generate(base):
    final=base/"final-validation";controls=base/"command-controls";board=final/"board"
    measure(controls/"board")
    criteria=read(controls/"criteria.json")
    control_rows=[]
    for receipt in read(controls/"board/timings.json"):
        label=receipt["label"];target=criteria[label];stages=receipt["result"].get("motion_generation",{}).get("guided_stages",[])
        predicted=[row["family"] for row in stages]
        control_rows.append(dict(label=label,kind=target["kind"],heard=receipt["heard"],target=target["expected"],
                                 published_stages=predicted,stage_labels_match=predicted==target["expected"]))
    (final/"command-controls.json").write_text(json.dumps(control_rows,indent=2))
    timed=read(board/"summary.json")["details"]
    first_ten=[line["first_word_s"] for line in timed[:10]]
    long=next(v for v in timed if v["label"]=="long")
    zero=read(final/"results.json");dialogue=read(final/"conversation-check.json");hand=dialogue["turns"]["handshake"]
    stage=hand["stages"][0] if hand["stages"] else {}
    sequence=dialogue["turns"]["sequence"]["stages"]
    voices=read(base/"piper/final-scores/scores.json")["piper70"]
    votes=read(base/"piper/listening/decoded-ratings.json")
    speech=read(base/"native-review/heldout.json")["medians"]
    plans=sum(row["stage_labels_match"] for row in control_rows);words=[row for row in control_rows if row["kind"]=="speech only"]
    failed=[r for r in zero["trials"] if r["guided_families"]]
    model_dir=Path("checkpoints/professor-action/state-native")
    state=read(model_dir/"training.json")
    source=read(final/"training-geometry.json")
    gap=max(t["largest_extra_gap_s"] for t in timed[:10]);first=float(np.median(first_ten));quiet=sum(not r["published_stages"] for r in words)
    proof=read(board/"mix-verification.json")
    checks=dict(median_first_10=first,first_10_under_5=sum(t<5 for t in first_ten),largest_gap_first_10=gap,
        novel_physical_pass=zero["passed"],novel_total=zero["total"],controls_with_matching_stage_labels=plans,control_count=len(control_rows),
        speech_only_without_demonstration=quiet,speech_only_count=len(words),long=long,
        total_action_trials=zero["total"]+len(control_rows)+2)
    (final/"outcomes.json").write_text(json.dumps(checks,indent=2))
    def delay(c,key):
        v=c.get(key)
        return f"{v:+.2f} s" if v is not None else "unavailable"
    lines=[
        "# Professor voice and SONIC motion on the Uno Q","",
        "The Uno generated each answer from a fresh scripted digital recording. A 1.2B LFM tutor produced the words. A separate action transformer generated two motion tokens per 80 ms, expanded them into four 64-value SONIC references, and conditioned each update on the measured G1 joints and velocities. The laptop ran one uninterrupted MuJoCo simulation through every turn.","",
        "## Action generalization","",
        f"The final frozen model met the physical criterion in **{zero['passed']} of {zero['total']}** trials across four unfamiliar action families. Each family had two wordings. The evaluation accepted a pose only if the simulated palms met its geometric bounds for 280 ms. Each requested pose passed a separate joint-limit reachability check. The motion generator had no access to the scoring code.","",
        f"The training audit covered {sum(source['clips'].values())} motion tracks and 395 distinct training descriptions. None of the four target holds occurred at the recorded sampling rates. The claim applies to the project's fine-tuning data. The complete historical training data for third-party backbones is unknown.","",
        "| Action | Physical passes |","| --- | --- |",
        *[f"| {name} | {sum(x['passed'] for x in zero['trials'] if x['target']==key)} / 2 |" for key,name in [
            ("shoulder","Left hand to right shoulder"),("behind","Hands together behind lower back"),("knee","Left hand to right knee"),("crown","Both palms on crown of head")]],"",
        "The first broader test also asked for folded arms, covered ears, and hands on hips. Corresponding postures occurred incidentally in six, four, and one training recordings respectively. Those three families are excluded from this strict score.","",
        f"The ten additional controls matched the requested *stage labels* in {plans} of {len(control_rows)} turns. {quiet} of {len(words)} speech-only requests suppressed the deliberate demonstration. Stage labels describe the publisher's choices. The eight unfamiliar-action scores above use physical palm positions. The two familiar demonstration controls below bring the total to {checks['total_action_trials']} action requests.","",
        "[Muted two-camera trials](unseen-actions.mp4) · [Physical measurements](results.json) · [Control prompts and generated stages](command-controls.json) · [Training geometry](training-geometry.json) · [Reachability](reachability.json)","",
        "## Word timing and motion continuity","",
        f"During the handshake turn, the publisher first guided the gesture at **{delay(stage,'delay_from_waveform_alignment_s')}** relative to the word measured by the independent waveform aligner. Its offset against the voice model's own phoneme clock was **{delay(stage,'delay_s')}**. The ordinary opening elicited conversational motion. The G1's right wrist advanced {hand['measured_movement'][0]['max_right_wrist_forward_m']:.2f} m in the 3.2 seconds after guidance began." if hand["measured_movement"] else "The handshake never reached the deliberate stage in this run.","",
        "For the high-five sequence, the signed timing offsets relative to independently aligned words were "+", ".join(c['word']+" "+delay(c,'delay_from_waveform_alignment_s') for c in sequence)+". The second movement can lag a word while the previous movement finishes.","",
        f"The earlier recording reset a joint by 73.5 degrees between turns. The final recording carried the same physical pose across the turn boundary. Its measured boundary jump was {dialogue['max_pose_jump_between_turns_deg']:.2f} degrees. Median wrist speed over ten held-out BEAT2 windows was {speech['Measured body']['wrist_m_s']:.3f} m/s with feedback, compared with {speech['Captured speech through SONIC']['wrist_m_s']:.3f} m/s in the source reconstructions. The generated conversational movements remain subdued.","",
        f"The feedback decoder has {state['trained_parameters']:,} trainable parameters. It saw {state['train_clips']['beat50']} BEAT2 training clips and {state['train_clips']['kimodo-validated']} validated Kimodo clips. On the held-out reference prediction task, its mean absolute error was {state['heldout_reference_mae']['measured']:.4f} with measured pose and {state['heldout_reference_mae']['body_shuffled']:.4f} when body observations were shuffled.","",
        f"The uncut two-turn video uses the original recorded Web Audio from the session. Continuous recorder verification was {proof['continuous_opus']}, with minimum waveform correlation {proof['minimum_waveform_correlation']:.3f} and maximum clock deviation {proof['max_clock_deviation_s']*1000:.0f} ms.","",
        "[Uncut conversation](uncut-demo.mp4) · [Word-level measurements](conversation-check.json) · [Matched Qwen audio and motion comparison](../native-review/matched-professor.mp4)","",
        "## Professor voice and playback","",
        f"The selected Piper student has 15.7M parameters. Its final articulation run used 2,649 optimization utterances from the Qwen teacher. It received two preferences over Pocket on three blind items. Neither student matched on the third. On 30 additional Uno recordings the mean line word-error rate was {100*voices['mean_line_wer']:.1f}%. Same-text median WavLM cosine against Qwen was {voices['median_same_text_teacher_cosine']:.3f}. The source voice was used with permission.","",
        f"The first ten uncached turns reached audible speech in a median of **{first:.2f} s**. {checks['first_10_under_5']} of 10 met the five-second target. The largest extra gap was {gap:.2f} s. The separate eight-sentence request produced {long['playback_duration_s']:.2f} s of speech, with a longest uninterrupted interval of {long['longest_playback_without_extra_gap_over_20ms_s']:.2f} s using a 20 ms gap threshold. The buffered comparison eliminated most scheduling gaps at the expense of a 22.28 s median first word on three turns.","",
        "[Playback measurements](board/summary.json) · [Blind listening panel](../piper/listening/listen.html) · [Voice checkpoint](../../../checkpoints/professor-action/piper-070) · [Motion checkpoint](../../../checkpoints/professor-action/state-native)","",
        "## Remaining limitations","",
        "The learned cue model routes demonstrations through action families represented in its training set. Conversational gestures continue when it fails to ground an unfamiliar command. A word-aligned gesture onset does not establish that the intended final posture was achieved. The physical G1 was offline for these tests.","",
        "A follow-up experiment would replace the fixed family gate with continuous text-to-motion alignment, train on broader unrelated demonstrations, and reserve fresh entire families before training. The speech pipeline also needs sustained text and audio generation above playback rate before it can deliver both a five-second response and uninterrupted long answers.","",
        "[Reproduction instructions](../../../professor_action/README.md)"]
    (final/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(checks,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("base",type=Path);generate(p.parse_args().base)

