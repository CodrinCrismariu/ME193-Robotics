"""LoRA fine-tune of LFM2.5-1.2B-Instruct on the live professor dataset, then merge into full weights.

Loss is computed only on the assistant reply. The merged model is what gets converted to GGUF for the Uno Q.

    python cluster/llm/train_lora.py --data data/llm --out checkpoints/llm/professor-lora-v1
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# fp32 on GPUs without bf16 (V100, RTX 6000): the 1.2B model still fits easily.
DTYPE = torch.bfloat16 if DEVICE == "cpu" or torch.cuda.get_device_capability()[0] >= 8 else torch.float32


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def encode(tok, messages, max_len):
    """Token ids with labels masked to the assistant reply (including its end-of-turn token)."""
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(messages, tokenize=False)
    if not full.startswith(prompt):
        raise ValueError("chat template prefix mismatch")
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    f = tok(full, add_special_tokens=False)["input_ids"]
    if f[:len(p)] != p:
        raise ValueError("tokenization prefix mismatch")
    f = f[:max_len]
    labels = [-100] * len(p) + f[len(p):]
    return f, labels[:len(f)]


def batches(rows, size, rng, shuffle=True):
    order = list(range(len(rows)))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), size):
        yield [rows[j] for j in order[i:i + size]]


def collate(batch, pad):
    width = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), width), pad)
    labels = torch.full((len(batch), width), -100)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x)
        labels[i, :len(y)] = torch.tensor(y)
        mask[i, :len(x)] = 1
    return ids, labels, mask


@torch.no_grad()
def evaluate(model, rows, pad, size=16):
    model.eval()
    total, count = 0., 0
    for batch in batches(rows, size, None, shuffle=False):
        ids, labels, mask = (t.to(DEVICE) for t in collate(batch, pad))
        out = model(input_ids=ids, attention_mask=mask, labels=labels)
        n = (labels[:, 1:] != -100).sum().item()
        total += out.loss.item() * n
        count += n
    model.train()
    return total / max(1, count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="LiquidAI/LFM2.5-1.2B-Instruct")
    parser.add_argument("--data", type=Path, default=Path("data/llm"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=768)
    args = parser.parse_args()
    torch.manual_seed(193)
    rng = random.Random(193)
    tok = AutoTokenizer.from_pretrained(args.base)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    start_id = tok.convert_tokens_to_ids("<|tool_call_start|>")
    if start_id is None or start_id == tok.unk_token_id:
        raise SystemExit("Tokenizer has no native tool-call token")
    train = [encode(tok, r["messages"], args.max_len) for r in load(args.data / "train.jsonl")]
    val = [encode(tok, r["messages"], args.max_len) for r in load(args.data / "val.jsonl")]
    with_tool = sum(start_id in ids for ids, _ in train)
    print(f"train {len(train)} (with tool calls {with_tool}), val {len(val)}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=DTYPE).to(DEVICE)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    config = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=.05, target_modules="all-linear",
                        task_type="CAUSAL_LM")
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    steps = math.ceil(len(train) / args.batch * args.epochs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.)
    sched = get_cosine_schedule_with_warmup(opt, max(10, steps // 20), steps)
    history = [dict(step=0, val_loss=evaluate(model, val, pad))]
    print(history[-1], flush=True)
    step, began = 0, time.time()
    while step < steps:
        for batch in batches(train, args.batch, rng):
            ids, labels, mask = (t.to(DEVICE) for t in collate(batch, pad))
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0:
                print(dict(step=step, loss=round(loss.item(), 4), lr=sched.get_last_lr()[0],
                           minutes=round((time.time() - began) / 60, 1)), flush=True)
            if step % 200 == 0 or step == steps:
                history.append(dict(step=step, val_loss=evaluate(model, val, pad)))
                print(history[-1], flush=True)
            if step >= steps:
                break
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out / "adapter")
    merged = model.merge_and_unload()
    merged.save_pretrained(args.out / "merged", safe_serialization=True)
    tok.save_pretrained(args.out / "merged")
    (args.out / "train.json").write_text(json.dumps(dict(vars(args) | dict(data=str(args.data), out=str(args.out)),
                                                         history=history, train=len(train), val=len(val)), indent=1))
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
