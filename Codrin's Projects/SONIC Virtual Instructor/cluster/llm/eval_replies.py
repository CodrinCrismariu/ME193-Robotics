"""Behaviour check for tutor fine-tunes: tool calls where needed, none in plain talk, short first sentence, no stage
directions. Uses the live system prompt and the Uno's sampling settings (temperature 0.3, 260 new tokens).

    python cluster/llm/eval_replies.py --models LiquidAI/LFM2.5-1.2B-Instruct checkpoints/llm/chris-v1/merged ...
"""
import argparse
import json
from pathlib import Path
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LIVE_SYSTEM = ("You are Chris, a robotics professor, talking out loud through a humanoid robot body "
               "to a student at a class demo.")
CALL = re.compile(r"<\|tool_call_start\|>\s*\[(\w+)\((.*?)\)\]\s*<\|tool_call_end\|>", re.S)
STAGE = re.compile(r"(^|\s)\*[^*]+\*|\((?:[a-z][^)]*)\)|\b(?:lights up|smiles|gestures|nods|bows|waves)\b[^.]*\.\s*$"
                   r"|^\s*\[[^\]]+\]", re.I)
PROBES = [("action", "Hey Chris, can you bow for us?"), ("action", "Give me a high five!"),
          ("action", "Can you wave to my friend?"), ("device", "What's your yaw right now?"),
          ("device", "Show hi on your LED display."), ("course", "What is reinforcement learning?"),
          ("general", "What is MQTT?"), ("social", "Who made you?")]
NEEDS = {"action": {"move"}, "device": {"display", "read_yaw", "mqtt_ack"}}


def first_sentence_words(text):
    spoken = CALL.sub(" ", text).strip()
    head = re.split(r"(?<=[.!?])\s", spoken, maxsplit=1)[0]
    return len(head.split())


def score(category, reply):
    calls = [m.group(1) for m in CALL.finditer(reply)]
    broken = "tool_call_start" in reply and not calls
    if category in NEEDS:
        tools_ok = bool(set(calls) & NEEDS[category]) and not broken
    elif category in ("refuse", "boundary", "garbled"):
        tools_ok = not broken  # either is acceptable
    else:
        tools_ok = not calls and not broken
    spoken = CALL.sub(" ", reply)
    return dict(tools_ok=tools_ok, calls=calls, first_words=first_sentence_words(reply),
                stage=bool(STAGE.search(spoken)), words=len(spoken.split()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--val", type=Path, default=Path("data/llm-b/val.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("logs/llm-eval.json"))
    args = ap.parse_args()
    cases = [(r["category"], r["messages"][1]["content"]) for r in map(json.loads, args.val.open())] + PROBES
    report = {}
    for name in args.models:
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()
        torch.manual_seed(193)
        rows = []
        for category, prompt in cases:
            ids = tok.apply_chat_template([{"role": "system", "content": LIVE_SYSTEM}, {"role": "user", "content": prompt}],
                                          add_generation_prompt=True, return_tensors="pt").cuda()
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=260, do_sample=True, temperature=.3,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            reply = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)
            reply = re.split(r"<\|im_end\|>|<\|endoftext\|>", reply)[0]
            rows.append(dict(category=category, prompt=prompt, reply=reply, **score(category, reply)))
        needs = [r for r in rows if r["category"] in NEEDS]
        plain = [r for r in rows if r["category"] in ("course", "general", "social")]
        summary = dict(tool_needed_ok=f"{sum(r['tools_ok'] for r in needs)}/{len(needs)}",
                       plain_no_tools=f"{sum(r['tools_ok'] for r in plain)}/{len(plain)}",
                       first_sentence_le7=f"{sum(r['first_words'] <= 7 for r in rows)}/{len(rows)}",
                       stage_directions=sum(r["stage"] for r in rows),
                       median_words=sorted(r["words"] for r in rows)[len(rows) // 2])
        print(name, json.dumps(summary), flush=True)
        for r in rows[-len(PROBES):]:
            print("   ", r["prompt"], "->", r["reply"][:220].replace("\n", " "), flush=True)
        report[name] = dict(summary=summary, rows=rows)
        del model
        torch.cuda.empty_cache()
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
