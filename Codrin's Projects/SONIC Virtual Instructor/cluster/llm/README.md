# The tutor language model and its LoRA fine-tune

The professor's "brain" is a small language model, **LFM2.5-1.2B-Instruct**, that runs on the Arduino UNO Q. It writes
the spoken reply and, in the same stream of text, short **tool calls** that make the robot bow, write on the LED matrix,
read its yaw or send an MQTT message. This folder holds everything that turns the stock model into the fine-tuned
`chris-v1`: dataset generation, LoRA training, export to the UNO Q's file format, and the behaviour test.

Explainer film (LLM internals and LoRA, about the same material as this page):
[films/llm_lora/LLM_and_LoRA.gif](../../films/llm_lora/LLM_and_LoRA.gif) (silent preview; the MP4 with sound is kept off git) (script and fact sheet:
[films/llm_lora/script.md](../../films/llm_lora/script.md)).

| File | What it does |
|---|---|
| [setup_env.sh](setup_env.sh) | Builds the Python env (vLLM, transformers, PEFT) in the project directory |
| [build_llamacpp.sh](build_llamacpp.sh) | Builds llama.cpp at release `b12847`, the same build the UNO Q runs |
| [make_dataset.py](make_dataset.py) + [dataset.sbatch](dataset.sbatch) | A large teacher model writes the training conversations |
| [train_lora.py](train_lora.py) + [train.sbatch](train.sbatch) | LoRA fine-tune, merge, GGUF conversion, quantization |
| [train-smoke-cpu.sbatch](train-smoke-cpu.sbatch) | CPU smoke test of the whole train → GGUF chain on fake rows |
| [eval_replies.py](eval_replies.py) + [eval.sbatch](eval.sbatch) | Behaviour test: tool calls, reply length, stage directions |

Runtime side (laptop + board): [head_display/tutor.py](../../head_display/tutor.py),
[head_display/tutor_tools.py](../../head_display/tutor_tools.py), [head_display/live_turn.py](../../head_display/live_turn.py).

---

## 1. Pipeline at a glance

```mermaid
flowchart LR
    subgraph Tufts["Tufts HPC (training only)"]
        P["Private professor text<br/>(not in repo)"] --> T["Teacher: Qwen3-32B<br/>make_dataset.py"]
        T -->|"JSON segments<br/>validated + rendered"| D["data/llm/train.jsonl<br/>val.jsonl"]
        D --> L["LoRA training<br/>train_lora.py"]
        B["LFM2.5-1.2B-Instruct"] --> L
        L --> M["merge W + BA<br/>→ merged/"]
        M --> G["convert_hf_to_gguf<br/>llama-quantize Q4_0"]
        M --> E["eval_replies.py"]
    end
    G -->|"chris-v1-Q4_0.gguf"| U["UNO Q<br/>llama-server :18487"]
    subgraph Laptop
        S["tutor.live_stream<br/>(splits text / tool calls)"] --> V["voice + face"]
        S --> A["move → live motion → SONIC/G1"]
        S --> X["display / read_yaw / mqtt_ack"]
    end
    U -->|"streamed tokens<br/>(SSH tunnel)"| S
```

---

## 2. The model

| Property | Value | Source |
|---|---|---|
| Base model | `LiquidAI/LFM2.5-1.2B-Instruct` | [train_lora.py](train_lora.py) `--base` |
| Blocks | 16: 10 short-convolution blocks + 6 attention blocks (attention at layers 3, 6, 9, 11, 13, 15, counting from 1) | GGUF metadata of `checkpoints/llm/chris-v1/chris-v1-Q4_0.gguf` (`lfm2.block_count`, per-layer `head_count_kv`) |
| Width | 2048 hidden, feed-forward 8192, 32 query heads, 8 key/value heads | same GGUF metadata |
| Vocabulary | 65,536 tokens | same GGUF metadata |
| Parameters | 1,170,340,608 (sum of tensor sizes in the merged GGUF) | computed from the GGUF tensor shapes |
| Shipped file | Q4_0 GGUF, 695,754,784 bytes | `checkpoints/llm/chris-v1/chris-v1-Q4_0.gguf` |

**Hybrid conv/attention, in plain words.** Most blocks are cheap *short convolutions*: each token only mixes with its
2 neighbours (`lfm2.shortconv.l_cache = 3`). Only 6 blocks do full *attention*, where every token looks back over the
whole conversation. Fewer attention blocks means less memory and less compute per token, which is why a 1.2B model is
usable on the UNO Q's CPU.

**Native tool-call tokens.** The tokenizer has two special tokens, `<|tool_call_start|>` and `<|tool_call_end|>`, each a
single token id. Anything between them is a Python-style list of calls. The model can put them anywhere in its reply:

```text
That's a great question. Now I'll bow. <|tool_call_start|>[move(description="Bow")]<|tool_call_end|> Quantum ...
```

Because each delimiter is one token id, the laptop can spot a tool call by id, without guessing from text
(`_ensure_delimiters` in [tutor.py](../../head_display/tutor.py) refuses to run a model that lacks them).

The four live tools ([tutor_tools.py](../../head_display/tutor_tools.py) `LIVE_TOOLS`):

| Tool | Arguments | Meaning |
|---|---|---|
| `move` | `description` (required) | Make the body do a visible action |
| `display` | `text` (required) | Write short text on the LED matrix |
| `read_yaw` | none | Read the G1's IMU yaw and say it |
| `mqtt_ack` | `topic`, `message` (optional) | Send an MQTT message after everything else |

---

## 3. Why fine-tune

The stock model was measured with [eval_replies.py](eval_replies.py) (numbers from the 2026-12-07 entry in
[docs/REDESIGN_GOAL.md](../../docs/REDESIGN_GOAL.md)):

- It **never** called a tool when the request needed one: **0/25**.
- Replies were long: **median 126 words**, too slow to speak at ~7.6 tokens/s on the board.
- It wrote **51 stage directions** (`*smiles*`, `(nods)`) and markdown/emoji that a voice can't say (the 2026-12-06
  log entry notes the markdown/emoji, which the laptop now strips).
- Its first sentence was often long (**41/72** at ≤ 7 words). A short first sentence lets the voice start sooner.

So we teach the behaviour with a small fine-tune instead of hoping the prompt gets it.

---

## 4. The dataset ([make_dataset.py](make_dataset.py))

**Intuition.** We want ~1,000 examples of "student says X → professor says Y, with tool calls in the right spots".
Writing them by hand is too slow, so a much bigger model (the *teacher*) writes them, and strict code checks throw
out the bad ones.

### Inputs

The teacher is given the professor's own writing so the replies sound like him. **These inputs are private and are not
in the repo**: `data/professor-text/emails.md`, `notion/*.txt`, `style_rules.txt` and `blocked_names.txt` (see the
docstring of [make_dataset.py](make_dataset.py)). This page does not describe their content.

### Step 1: invent student utterances

The teacher (temperature 0.9) writes lists of things a student might say, per category:

| Category | What the teacher is asked for |
|---|---|
| `course` | Questions about each course page |
| `general` | 10 topics (physics, sensors, ML, LLMs, careers, math, vision, motors/IMU/control, …) |
| `social` | Greetings, "who are you", thanks, jokes, goodbye |
| `action` | 18 safe actions (bow, wave, high five, point, nod, shrug, clap, beckon, …), alone or with a question |
| `refuse` | 16 unsafe/impossible actions (backflip, jump, run, sit, climb, …) |
| `device` | LED text, yaw, MQTT messages and combinations |
| `garbled` | Broken speech-recognition transcripts |
| `boundary` | Grades, homework answers, rude or harmful requests |

Duplicates (case- and punctuation-insensitive) are removed.

### Step 2: the professor's reply, as JSON segments

For each utterance the teacher (temperature 0.7) writes the reply as a list of **segments**, not raw text:

```json
{"segments": [{"say": "Sure, watch this."}, {"move": "Bow forward and straighten up"},
              {"say": "A bow shows respect."}, {"mqtt_ack": {"topic": "codrin", "message": "I am done"}}]}
```

The reply rules (`REPLY_RULES` in the script) ask for: spoken English only, a length that fits the request, a first
sentence of 2–5 words, `move` only when the student asked for a body action, kind refusals of unsafe actions,
`read_yaw` without ever saying a number, and `mqtt_ack` last.

### Step 3: validate and reject

Asking for JSON segments means code, not the teacher, decides the exact tool-call syntax. A reply is **rejected**
(written to `rejected.jsonl` with the reason) if any check fails:

| Check (function) | Rejects |
|---|---|
| `render` | 0 or > 12 segments; speech with symbols outside plain punctuation; speech like "45 degrees"; `move` captions over 10 words or containing say/explain/tell/talk; `display` text over 20 chars; a bad MQTT topic; no speech; > 140 spoken words; any blocked real name |
| `check_category` | First sentence > 7 words; an `action` request with no `move`; an unsafe flip/fly/jump that was performed; a `move` nobody asked for; a yaw request without `read_yaw`; a yaw number spoken after `read_yaw` |

The last rule was added after training `chris-v1`: 4 of 16 yaw training examples had an invented number, and the model
learned to do it too (REDESIGN_GOAL, 2026-12-07). The live turn also guards against it (§9).

### Step 4: render into Liquid's native format

`render` turns accepted segments into exactly the text the model must produce: speech as plain text, consecutive calls
grouped into one `<|tool_call_start|>[...]<|tool_call_end|>` block, `mqtt_ack` moved to the end. Each kept example is a
3-message chat: the fixed live system prompt (must match `LIVE_SYSTEM` in [tutor.py](../../head_display/tutor.py)
character for character), the student line, the rendered reply. 30 % of student lines are lower-cased with punctuation
removed (`asr_noise`) to look like speech recognition output. The split is 5 % validation, at least 50 rows.

**The chris-v1 dataset** (Tufts job 7949307, `data/llm-b`, checked in the job log on 2026-12-08): the teacher was
`Qwen/Qwen3-32B-AWQ` split over 2 GPUs (`--tp 2`). It wrote 1,493 unique student lines from 94 requests; 1,280 replies
were kept and 213 rejected. Kept by category: course 577, general 267, action 236, social 59, device 56, garbled 36,
refuse 30, boundary 19. Split: 1,216 train (298 with a tool call) / 64 val.

**A flaw found afterwards:** the "device" request above gives the teacher an example containing "on topic fred". The
teacher copied `mqtt_ack(topic="fred", message="I am done")` into replies to requests like "High five me." or "Do a
quick wave for fun.": 67 of the 70 training examples with an `mqtt_ack` come from requests that never mention MQTT
or name a different topic. That is why chris-v1 sends unrequested MQTT messages to "fred" (see section 10).
`render()` now rejects an `mqtt_ack` unless the request says "MQTT", and rejects a topic the request did not name.
That leaves only 3 good acknowledgement examples, so the next round needs more MQTT requests (raise the
device count or add an MQTT-only request).

---

## 5. LoRA, intuition first

**Intuition.** Fine-tuning normally changes every weight. But the behaviour we want (short replies, tool calls) is a
small *nudge* to a model that already speaks English. LoRA bets that this nudge, for each weight matrix, can be written
with very few numbers. We freeze the original weights and train only a thin correction.

**How it works.** For a frozen weight matrix `W` (size d_out × d_in), LoRA adds two thin trainable matrices:

```text
h = W x + (alpha / r) · B (A x)
        A: r × d_in   (squeezes the input down to r numbers)
        B: d_out × r  (expands it back)
```

- `r` is the **rank**, the width of the bottleneck. Here r = 32.
- **B starts at zero**, so `B A = 0` at step 0: training starts from *exactly* the original model and only moves away
  as the gradient asks it to. (A starts random; if both started at zero, neither would get a gradient.)
- `alpha / r` scales the correction; here alpha = 2r = 64, so the scale is 2.
- After training, `W + (alpha/r)·B A` is computed once and saved as a normal matrix ("merge"). The deployed model has the
  same size and speed as the original.

**Concrete example from this model.** An attention output projection is 2048 × 2048:

| | Numbers to train |
|---|---|
| Full matrix `W` | 2048 × 2048 = **4,194,304** |
| LoRA, r = 32: `A` (32 × 2048) + `B` (2048 × 32) | 32 × (2048 + 2048) = **131,072** (3.1 %) |

Across every linear layer of the model this adds up to **22,216,704 trainable parameters, 1.86 %** of the
1,192,557,312 total that PEFT reports while the adapter is attached. Source: the training-log figure recorded in
[films/llm_lora/script.md](../../films/llm_lora/script.md); I re-derived it from the GGUF tensor shapes
(sum of 32 × (d_in + d_out) over the q, k, v, output, conv in/out and FFN gate/up/down projections of all 16 blocks),
and 1,170,340,608 base + 22,216,704 adapter = 1,192,557,312 matches.

---

## 6. Training ([train_lora.py](train_lora.py))

| Setting | Value | Where |
|---|---|---|
| Rank `r` | 32 | `--rank` default |
| `lora_alpha` | 2 × r = 64 | `LoraConfig` |
| Dropout | 0.05 | `LoraConfig` |
| Target modules | `"all-linear"` (every linear layer; the embedding/LM head is left alone by PEFT) | `LoraConfig` |
| Epochs | 3 | `--epochs` default |
| Learning rate | 2e-4, AdamW, no weight decay, cosine schedule, warm-up max(10, 5 % of steps) | `--lr`, `main()` |
| Batch | 16 sequences, max 768 tokens each | `--batch`, `--max-len` |
| Gradient clip | 1.0 | `main()` |
| Precision | bf16 (fp32 on GPUs without bf16) | `DTYPE` |
| Seed | 193 | `main()` |

**What chris-v1 actually used** (its `train.json` and job log on Tufts, checked 2026-12-08). Command:

```bash
sbatch -p preempt --requeue --gres=gpu:1 cluster/llm/train.sbatch chris-v1 --data data/llm-b   # job 7949386, A100 40 GB
```

That is the script defaults: base `LiquidAI/LFM2.5-1.2B-Instruct`, 3 epochs, lr 2e-4, rank 32, batch 16, max length
768. The saved adapter config confirms r 32, alpha 64, dropout 0.05 on every linear layer (`q_proj`, `k_proj`,
`v_proj`, `out_proj`, `in_proj`, `w1`, `w2`, `w3`): 22,216,704 trainable of 1,192,557,312 parameters (1.86 %).
Training took 228 steps, about 1 minute of GPU time (2 min 43 s for the whole job including merge and export).

| Step | Training loss | Validation loss |
|---|---|---|
| 0 | | 2.712 |
| 100 | 0.61 | |
| 200 | 0.24 | 1.264 |
| 228 (end) | 0.30 (step 225) | **1.253** |

Two shorter runs on the same data were trained in parallel (jobs 7949428/7949429) and tested next to it (eval job
7949432). Lower validation loss did **not** mean better behaviour:

| Run | Epochs | Final val loss | Tool call when needed | No tools in plain talk | First sentence ≤ 7 words |
|---|---|---|---|---|---|
| base model | – | – | 0/25 | 44/44 | 41/72 |
| `chris-v1-e1` | 1 | **0.992** | 22/25 | 42/44 | 72/72 |
| `chris-v1-e2` | 2 | 1.008 | 22/25 | 42/44 | 72/72 |
| **`chris-v1`** (deployed) | 3 | 1.253 | **24/25** | **43/44** | 71/72 |

Validation loss rises after the first epoch because the model grows more confident about the teacher's exact
wording, which costs it on the 64 held-out replies. The tool-call behaviour, which is what the demo needs, keeps
improving, so the 3-epoch run was chosen on the behaviour tests, not on loss. Example from the eval log: asked
"What's your yaw right now?", e1 calls `move("turn right slightly")`, e2 invents "my yaw is 0 degrees", and only
chris-v1 calls `read_yaw()`.

**Masked loss: train only on the reply.** `encode()` renders the chat twice, once without the reply and once with it.
Every token of the system prompt and student line gets label `-100` (PyTorch ignores it), so the loss only counts the
professor's reply plus its end-of-turn token. The model learns *how to answer*, not how to predict student questions.
The script also checks that `<|tool_call_start|>` is a real token and prints how many training rows contain a tool call.

**Outputs** (in `--out`): `adapter/` (LoRA weights only), `merged/` (full merged model + tokenizer), `train.json`.

---

## 7. Merge and export to GGUF

The UNO Q runs [llama.cpp](https://github.com/ggml-org/llama.cpp), which reads **GGUF** files. [train.sbatch](train.sbatch)
does the whole chain after training:

1. `train_lora.py` → `merged/` (`merge_and_unload()` folds `B A` into `W`).
2. `convert_hf_to_gguf.py merged --outtype f16` → `model-f16.gguf`.
3. `llama-quantize` → `model-Q4_0.gguf`, `model-Q4_K_M.gguf`, `model-Q8_0.gguf`.

**Q4_0** stores each weight in 4 bits with one scale per block of 32 weights. It is the one shipped: 696 MB. The tools
come from [build_llamacpp.sh](build_llamacpp.sh), pinned to llama.cpp `b12847`, the same release as the board's
`llama-server` (`bin/llama-b12847/` in [tutor.py](../../head_display/tutor.py)), so the file format matches.

---

## 8. Evaluation ([eval_replies.py](eval_replies.py))

The test uses the **live** system prompt and the board's sampling (temperature 0.3, up to 260 new tokens). Cases: every
validation row (64) plus 8 hand-written probes (bow, high five, wave, yaw, LED "hi", RL question, MQTT question,
"who made you") = 72.

| Metric | How it is scored |
|---|---|
| Tool call when needed | `action` rows need a `move`; `device` rows need `display`, `read_yaw` or `mqtt_ack`; a broken call fails |
| No tools in plain talk | `course` / `general` / `social` rows must have no call |
| First sentence ≤ 7 words | speech before the first `.`, `!` or `?` |
| Stage directions | regex for `*...*`, `(lowercase ...)`, "smiles/nods/…" endings, `[...]` |
| Median words | spoken words, calls removed |

### Measured results (base → chris-v1)

From the 2026-12-07 entry of [docs/REDESIGN_GOAL.md](../../docs/REDESIGN_GOAL.md):

| Metric | Base LFM2.5-1.2B | chris-v1 |
|---|---|---|
| Tool call when needed | 0/25 | **24/25** |
| No tools in plain talk | 44/44 | 43/44 |
| First sentence ≤ 7 words | 41/72 | **71/72** |
| Stage directions | 51 | **0** |
| Median reply length | 126 words | **34 words** |
| Speed on the UNO Q | — | 7.6 tokens/s |

The ship rule is criterion A8 ("≥ base model on A5 and tool-call fixture"); chris-v1 was installed on the board after
this test (the full A5 20-turn run is still listed as open).
Live follow-ups from later in the log: MQTT spec commands through the real fine-tuned tutor passed 20/20 (A6). Known
weak spots: "explain X while you bow" once put the call at the end of the reply and once left it out, and the model
sometimes invents a yaw number (both listed as the next LoRA round).

---

## 9. Serving on the UNO Q

The board runs `llama-server` as the user service
[head_display/sonic-instructor-tutor.service](../../head_display/sonic-instructor-tutor.service):

```text
llama-server -m models/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf --host 127.0.0.1 --port 18487
  -t 4 -tb 4 -c 2048 -np 1 -b 128 --no-webui --poll 0 --poll-batch 0 --no-warmup
  --slot-save-path %t/sonic-instructor-tutor --log-disable
```

4 CPU threads, a 2048-token context and one conversation slot. The fine-tuned model is selected by a systemd drop-in,
`sonic-instructor-tutor.service.d/model.conf`, pointing at `models/chris-v1-Q4_0.gguf`; deleting it, `daemon-reload`
and a restart roll back to the stock model ([board/README.md](../../board/README.md)). The drop-in file itself lives
only on the board, not in the repo. The laptop reaches port 18487 through an SSH tunnel
([head_display/README.md](../../head_display/README.md)).

**Sampling** ([tutor.py](../../head_display/tutor.py) `_live_body`): `LIVE_TEMPERATURE = 0.3`, `top_p = 0.9`,
`LIVE_MAX_TOKENS = 260`, streamed from `/completion` with `return_tokens=True`, so the laptop gets token ids, not just
text.

**Prompt-cache priming** (`prime_live`). On a 1.2B CPU model, reading the system prompt costs real time on every
question. So at startup the laptop:

1. Renders the chat template for two dummy questions and keeps the longest common token prefix: that is the system
   prompt plus the start of the user turn, identical for every question.
2. Runs that prefix through the model once (`n_predict=1`) and saves the server's memory state (the KV cache) to a file
   with `/slots/0?action=save`. The file name carries a hash of the model name and the prefix, so a changed prompt or
   model never reuses a stale file.
3. On each question, `/slots/0?action=restore` loads that state, and the request sends token ids. The server only
   processes the new question tokens.

If any of this fails, the request simply runs without the cache.

---

## 10. The live turn on the laptop

### Splitting speech from tool calls (`GeneralTutor.live_stream`)

The stream is read event by event (one token each). A small state machine:

- token id == `<|tool_call_start|>` → start collecting the call text;
- token id == `<|tool_call_end|>` → parse what was collected with `parse_live`, yield `("call", ToolCall)`;
- any other token → if collecting, add it to the call; otherwise yield `("text", fragment)` to the voice.

`parse_live` ([tutor_tools.py](../../head_display/tutor_tools.py)) parses the call list with Python's `ast` (never
`eval`): 1–5 calls, only the 4 known tools, only literal arguments, required arguments present, text length limits,
MQTT topic pattern, and `mqtt_ack` only last. A malformed call is dropped and reported as `("error", ...)`, and speech
continues. Timing (first token, token count, total) is recorded in `last_live`.

### Running the calls (`run_live` in [live_turn.py](../../head_display/live_turn.py))

Spoken text first passes through `Spoken` (strips markdown, list numbers, emoji) and `YawGuard`, then goes to the voice
phrase by phrase. Each call is anchored to the number of words spoken so far.

| Tool | What happens | When |
|---|---|---|
| `move` | Motion is generated from the description on the laptop (`LiveActions`, live text-to-motion) and physics-checked, then played on the simulated G1 | **"while" requests** (`while`, `during`, `as you`, `at the same time`, …): starts as soon as it is generated; speech continues. **Otherwise** ("bow and then explain", "bow"): the words before the call are voiced, the reply holds during the action, and the next phrase is synthesized meanwhile and starts in the body's final 0.3 s (`hold_until`) |
| `display` | Text sent to the LED matrix in a background thread | Immediately; must confirm before any MQTT "done" |
| `read_yaw` | Measured yaw from the simulated IMU is spoken: "My yaw is … degrees." `YawGuard` then drops any later sentence where the model states its own number | In place, mid-reply |
| `mqtt_ack` | Published after the reply has played and the display confirmed; if the request came over MQTT and asked for yaw, the measured value replaces the model's wording | After everything else |

**Unrequested MQTT messages.** chris-v1 adds `mqtt_ack(topic="fred", message="I am done")` to some ordinary spoken replies
(e.g. "Can you wave at me and say hi?", 2/2 tries on 2026-12-08) and uses topic "fred" even when asked to "send I'm done over
MQTT". A runtime guard (`spoken_ack` in `live_turn.py`) fixes both: a spoken turn publishes only if the user said "MQTT", on
the topic the user named (default `codrin`), never on the model's. Commands that arrive over MQTT keep their own reply topic.
The cause is the training set: 67 of its 70 `mqtt_ack` examples were unrequested or used a topic the student never
named (section 4). `make_dataset.py` now rejects those, so the next LoRA round will not learn it.

Measured live timings (REDESIGN_GOAL, 2026-12-07): first audio about 2.0 s after the command reaches the laptop;
sequential "bow and then explain" resumes speech 0.38 s before the bow ends; "nod/wave while you …" kept 5.3–5.9 s of
speech during the action; MQTT commands took 5–12 s each.

---

## 11. Reproduce

All jobs run on the Tufts cluster from the repo checkout in the private project directory
(`/cluster/tufts/c26fa1me0193/ccrism01`; [film-qwen.sbatch](../film-qwen.sbatch) names the checkout
`$B/sonic-virtual-instructor`). Paths below are relative to that checkout. Use **one low-priority GPU at a time**. Every
job sets `--nice=10000`; `eval.sbatch` uses the `preempt` partition with `--requeue`.
**Note:** `dataset.sbatch` and `train.sbatch` as committed request the `gpu` partition (dataset: one H200). To follow the
preempt rule, override at submit time: `sbatch --partition=preempt --requeue ...`.

```bash
# 0. One-time setup (login node): env + llama.cpp b12847
bash cluster/llm/setup_env.sh
bash cluster/llm/build_llamacpp.sh

# Teacher and base model must be in $HF_HOME already: the jobs run with HF_HUB_OFFLINE=1.
# Private inputs go in data/professor-text/ (not in the repo).

# 1. Dataset -> data/llm/{train,val,rejected}.jsonl, log in logs/llm-data-<job>.out
sbatch --partition=preempt --requeue cluster/llm/dataset.sbatch
#    (chris-v1 used an AWQ copy of Qwen3-32B: pass --teacher <path or id> to override the FP8 default)

# 2. Optional CPU smoke test of train -> merge -> GGUF -> Q4_0 (needs data/llm-fake)
sbatch cluster/llm/train-smoke-cpu.sbatch

# 3. LoRA train + merge + GGUF -> checkpoints/llm/<name>/{adapter,merged,train.json,model-*.gguf}
sbatch --partition=preempt --requeue cluster/llm/train.sbatch chris-v1

# 4. Behaviour test, base vs fine-tune -> logs/llm-eval-<job>.json
#    (eval_replies.py reads --val data/llm-b/val.jsonl by default; pass the dataset you trained on)
sbatch cluster/llm/eval.sbatch LiquidAI/LFM2.5-1.2B-Instruct checkpoints/llm/chris-v1/merged
```

Then copy `model-Q4_0.gguf` to the laptop (`checkpoints/llm/chris-v1/chris-v1-Q4_0.gguf`), check free space on the
board, install it in `~/sonic-instructor/models/` and point the `model.conf` drop-in at it. Keep the previous model
until the new one passes the live checks.

---

## 12. Privacy

The professor's emails, course notes, style rules, the blocked-name list, the generated dataset, the adapter and the
merged weights are private. They are not in the repo and must stay in the Tufts project directory or on the laptop.

## Not verified here

- The chris-v1 facts above (command, settings, losses, dataset counts, teacher `Qwen/Qwen3-32B-AWQ`, `data/llm-b`)
  were read from the run's files on Tufts on 2026-12-08. The defaults in `dataset.sbatch` (`Qwen3-32B-FP8`) and the
  script (`Qwen3-32B`) differ from what was actually passed.
- That `model.conf` on the board points at `chris-v1-Q4_0.gguf` is taken from the docs; the board was not contacted.
