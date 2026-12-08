"""Run the selected language and cue models on the actual archived browser playback times."""
import argparse
import json
from pathlib import Path

from head_display.reach_clock import spoken_cue
from professor_action.spatial_turn import language_model


def main(args):
    parser = language_model(args.language, args.binding)
    if args.cases:
        cases = json.loads(args.cases.read_text(encoding="utf-8"))
        rows = {}
        for label, (text, _) in cases.items():
            parsed = parser.parse(text)
            rows[label] = dict(prompt=text, goals=parsed["goals"], error=parsed["error"])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(rows=rows), indent=2))
        return
    clock = json.loads(args.clocks.read_text(encoding="utf-8"))
    rows = {}
    for label, turn in clock["turns"].items():
        parsed = parser.parse(turn["prompt"])
        cue = spoken_cue(parser, parsed, turn["clips"], turn["words"])
        rows[label] = dict(prompt=turn["prompt"], goals=parsed["goals"], error=parsed["error"],
                           cue_start_s=None if cue is None else cue["start_s"], trigger=cue)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(rows=rows, clock=clock["clock"]), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("language", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--clocks", type=Path)
    mode.add_argument("--cases", type=Path)
    p.add_argument("--binding", type=Path)
    main(p.parse_args())
