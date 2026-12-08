"""Replay archived Uno phrase arrivals under a measured change in synthesis time."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from head_display.streaming import responsive_buffer_budget


def read_turns(root):
    for path in sorted(root.glob("*/presentation.json")):
        presentation = json.loads(path.read_text())
        events = defaultdict(list)
        for event in json.loads(path.with_name("timings.json").read_text()):
            events[event["event"]].append(event)
        browser = presentation["browser"]
        opens = events["opening_pcm_ready"]
        if len(browser) != len(opens) + len(events["motion_ready"]):
            raise ValueError(f"Playback and producer records differ for {path.parent.name}")
        yield path.parent.name, presentation, events


def arrivals(events):
    return [row["t"] for row in events["opening_pcm_ready"] + events["motion_ready"]]


def calibration(turns):
    startup, underrun = [], []
    for _, p, events in turns:
        ready = arrivals(events)
        first_delay = p["first_word_s"] - (p["upload_epoch"] - p["speech_end_epoch"])
        startup.append(first_delay - ready[0])
        scheduled = {row["part"]: row["start"] for row in events["scheduled"]}
        for row, available in zip(p["browser"][1:], ready[1:]):
            if row["gap"] > .08:
                underrun.append(scheduled[row["part"]] - available)
    return median(startup), median(underrun)


def changed_arrivals(events, opening_ratio, first_ratio, later_ratio):
    ready = arrivals(events)
    starts = events["voice_start"]
    voiced = events["voice_ready"]
    body = events["motion_ready"]
    if not len(starts) == len(voiced) == len(body):
        raise ValueError("Expected one synthesis and motion result per text phrase")
    for i, entry in enumerate(events["opening_pcm_ready"]):
        # Leave a margin for motion blocks and facial articulation in the opening.
        acceleration = max(0, entry["t"] - starts[0]["t"] - .3) * (1 - opening_ratio)
        ready[i] -= acceleration
    offset = len(events["opening_pcm_ready"])
    voice_end = motion_end = 0
    for i, (start, voice, motion) in enumerate(zip(starts, voiced, body)):
        old_start = start["t"]
        if i and old_start - voiced[i-1]["t"] < .10:
            # Preserve the queue handoff. Larger intervals may be text or playback backpressure.
            new_start = voice_end + max(0, old_start - voiced[i-1]["t"])
        else:
            new_start = max(old_start, voice_end)
        ratio = (first_ratio if i == 0 else later_ratio) if not voice.get("cached") else 1
        voice_end = new_start + (voice["t"] - old_start) * ratio
        old_body_start = max(voice["t"], body[i-1]["t"] if i else 0)
        motion_end = max(voice_end, motion_end) + max(0, motion["t"] - old_body_start)
        ready[offset+i] = motion_end
    return ready


def playback(ready, p, startup, underrun):
    first = ready[0] + startup
    end = first + p["browser"][0]["seconds"]
    gap = 0
    continuous_start = first
    longest = end - first
    for available, clip in zip(ready[1:], p["browser"][1:]):
        start = max(end, available + underrun)
        gap = max(gap, start - end)
        if start - end > .02:
            continuous_start = start
        end = start + clip["seconds"]
        longest = max(longest, end - continuous_start)
    return (first + p["upload_epoch"] - p["speech_end_epoch"], gap), longest


def responsive_startup(ready, events, startup):
    first_available = ready[0]
    full_phrase_available = ready[len(events["opening_pcm_ready"])]
    early = max(full_phrase_available - first_available, responsive_buffer_budget(True))
    savings = responsive_buffer_budget(False) - min(early, responsive_buffer_budget(False))
    return startup - savings


def evaluate(args):
    startup, underrun = calibration(read_turns(args.calibration))
    rows = []
    for label, p, events in read_turns(args.validation):
        observed = p["first_word_s"], max(clip["gap"] for clip in p["browser"])
        ready = arrivals(events)
        improved = changed_arrivals(events, args.opening_ratio, args.first_ratio, args.later_ratio)
        baseline, baseline_run = playback(ready, p, startup, underrun)
        candidate, candidate_run = playback(improved, p, startup, underrun)
        responsive, responsive_run = playback(ready, p, responsive_startup(ready, events, startup), underrun)
        combined, combined_run = playback(
            improved, p, responsive_startup(improved, events, startup), underrun)
        rows.append(dict(
            label=label, observed=observed, baseline=baseline, estimate=candidate,
            responsive=responsive, combined=combined,
            error=tuple(abs(a-b) for a, b in zip(observed, baseline)),
            longest_continuous_s=dict(baseline=baseline_run, estimate=candidate_run,
                                      responsive=responsive_run, combined=combined_run),
        ))
    scenarios = ("baseline", "estimate", "responsive", "combined")
    return dict(
        calibration=str(args.calibration),
        validation=str(args.validation),
        assumptions=dict(
            opening_pcm_time_ratio=args.opening_ratio,
            first_synthesis_time_ratio=args.first_ratio,
            later_synthesis_time_ratio=args.later_ratio,
            fixed_waveform_durations=True,
            unchanged_turn_detection_text_release_and_transport=True,
        ),
        units="seconds, [question end to first word, largest between-clip scheduling gap]",
        description=dict(
            observed="saved Uno Q browser trace",
            baseline="replay of its original phrase arrivals and one-second startup budget",
            estimate="split-VITS speed estimate at fixed clip durations",
            responsive="opt-in startup budget change at fixed clip durations and arrivals",
            combined="estimated split-VITS speed and opt-in startup budget changes",
        ),
        startup_overhead_s=startup, underrun_overhead_s=underrun,
        medians={key: [median(r[key][i] for r in rows) for i in (0,1)]
                 for key in ("observed", *scenarios, "error")},
        mean_absolute_error=[sum(r["error"][i] for r in rows)/len(rows) for i in (0,1)],
        under_five_seconds={key: sum(r[key][0] < 5 for r in rows) for key in ("observed", *scenarios)},
        turns_with_20_seconds_continuous={key: sum(r["longest_continuous_s"][key] >= 20 for r in rows)
                                          for key in scenarios},
        responsive_longer_gap_turns=sum(r["responsive"][1] - r["baseline"][1] > .02 for r in rows),
        turns=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("--opening-ratio", type=float, required=True, help="Local new/old time to opening PCM")
    parser.add_argument("--first-ratio", type=float, required=True, help="Local new/old first phrase synthesis time")
    parser.add_argument("--later-ratio", type=float, required=True, help="Local new/old later phrase synthesis time")
    print(json.dumps(evaluate(parser.parse_args()), indent=2))
