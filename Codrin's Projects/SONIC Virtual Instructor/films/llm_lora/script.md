# Inside Chris's Brain — voiceover script

A Manim film on how the Uno Q's language model works and how LoRA fine-tuned it. Target length under 3:00.
About 450 words, which is roughly 2:50 to 3:00 at a calm pace (150 to 160 words per minute).

## How to record

- **One file per scene:** `scene01.wav` … `scene09.wav`, in `films/llm_lora/voice/`. Retakes are easier and I can sync each one separately. One long file also works.
- **Format:** any common format (wav, m4a, mp3). A quiet room, about 20 cm from the mic.
- **Pacing:** read at a relaxed pace. Pause briefly at each `/`. The animation follows your timing, so you don't need to hit a target length.
- **Wording:** you can reword lines to sound like you. Keep the **bold** words, because animations are timed to them. If you change one, tell me.
- **Numbers:** say them as written. "twenty forty-eight" is fine for 2,048.

---

### 1 · The question (≈15 s)

> When a student says / "Hey Chris, **bow**, and then explain torque," / the **language model** on the **Uno Q** has to decide / **what to say**, / and **which tool** to call. / Here's what happens inside it.

*Visual: the sentence types out. It splits into two arrows, "speech" and "tool", and the camera dives into a chip.*

### 2 · Tokens become vectors (≈20 s)

> First, the text is cut into **tokens**, / from a vocabulary of **sixty-five thousand**. / Each token becomes a **vector** of two thousand and forty-eight numbers, / so the sentence becomes a **matrix**, / one row per token.

*Visual: the sentence breaks into token chips with their IDs. Each chip turns into a column of colored cells, and the columns stack into a matrix X.*

### 3 · The stack (≈22 s)

> That matrix flows through **sixteen blocks**. / This model, **LFM 2.5**, is a **hybrid**: / ten **convolution** blocks mix each token with its neighbors, / and six **attention** blocks look across the whole conversation. / Each block adds its result back onto its **input**.

*Visual: a tower of 16 slabs: 10 teal "conv" and 6 amber "attention", in the real order (attention at layers 3, 6, 9, 11, 13 and 15). A small window slides over neighbors for conv. Lines fan across all tokens for attention. A skip arrow shows the residual.*

### 4 · Attention: Q, K, V (≈38 s)

> In attention, / each token is multiplied by three learned matrices / to get a **query**, / a **key**, / and a **value**. / The query asks, "what am I looking for?" / The key says, "what do I contain?" / Every query times every key gives a **score** for each pair of tokens. / Divide by the square root of **sixty-four**, / apply **softmax** so each row sums to one, / and use those weights to **average the values**. / A **mask** hides the future, / and this runs in **thirty-two heads** at once.

*Visual: X times W_Q, W_K and W_V gives Q, K and V. Then QKᵀ becomes a heat map, divided by √64. The upper triangle greys out (causal mask), softmax is applied row by row, and the result times V gives the output. The formula assembles on screen: softmax(QKᵀ/√d)·V. Finally the head splits into 32 small copies.*

### 5 · Next token, and tool calls (≈30 s)

> At the end, / the last token becomes a score for **every word** in the vocabulary. / **Softmax** turns those into probabilities, / the model picks one, / appends it, / and runs again. / A **tool call** is just more tokens: / a special **start** token, / move, description equals bow, / and an **end** token. / The Uno Q **catches** that text, / and the robot **bows**.

*Visual: a probability bar chart over candidate next tokens, then an autoregressive loop that appends one token at a time. The tokens `<|tool_call_start|>` `[move(description="Bow")]` `<|tool_call_end|>` light up amber, and a parser bracket pulls them out. A small G1 bows.*

### 6 · The problem (≈15 s)

> Out of the box, though, / it called a tool when needed **zero** times out of twenty-five, / and its typical reply ran **a hundred twenty-six** words. / Far too long to speak.

*Visual: a red "0 / 25" and a long scrolling reply that runs off the screen.*

### 7 · LoRA (≈40 s)

> Retraining all one point two **billion** weights is expensive, / so we used **LoRA**. / We **freeze** each weight matrix, W, / and learn a small correction, / **B times A**. / A squeezes the input down to **thirty-two** numbers, / and B expands it back. / For a two-thousand by two-thousand matrix, / that's **a hundred thirty-one thousand** numbers / instead of **four million**. / B starts at **zero**, / so training begins from the original model. / Across **every linear layer**, / that's **twenty-two million** parameters, / under **two percent** of the model.

*Visual: a big grey frozen W, with a lock icon. Beside it a thin A (32×2048) and a thin B (2048×32) multiply into a full-size ΔW, which starts blank (B = 0) and fills in as training runs. The equation h = Wx + (α/r)·BAx assembles. A parameter-count bar shows 4.2 M against 131 k. All the linear layers in the tower light up.*

### 8 · Training it (≈28 s)

> The data was about **twelve hundred** example conversations, / written by a larger model, **Qwen3 32B**, / in the style of Chris's own emails. / The loss only counts the **reply**. / After **three** epochs, / we **merge** B times A into W, / so the model keeps its size and speed, / and shrink it to **four bits**, / small enough for the **Uno Q**.

*Visual: a stack of chat cards with the reply portion highlighted (masked loss). A loss curve falls. BA slides into W and merges. Then a 16-bit → 4-bit squeeze, and a 696 MB file drops onto the Uno Q board.*

### 9 · The result (≈18 s)

> Now it calls a tool when needed **twenty-four** times out of twenty-five, / and the typical reply dropped from a hundred twenty-six words / to **thirty-four**. / Same model, / plus a **two percent** correction.

*Visual: before/after bars (0 → 24 of 25, 44 → 43 of 44, 126 → 34 words). The film ends on the full pipeline: student → Uno Q → tool call → G1.*

---

## Fact sheet (where each number comes from)

| Claim | Value | Source |
|---|---|---|
| Base model | LiquidAI/LFM2.5-1.2B-Instruct | `cluster/llm/train_lora.py` |
| Blocks | 16: 10 short-conv + 6 grouped-query attention (layers 3, 6, 9, 11, 13, 15, counting from 1) | GGUF metadata of `chris-v1-Q4_0.gguf` |
| Width, heads | 2048 hidden, 32 query heads of size 64, 8 key/value heads, FFN 8192 | GGUF metadata |
| Vocabulary | 65,536 tokens | GGUF metadata |
| Tool-call tokens | `<\|tool_call_start\|>[move(description="…")]<\|tool_call_end\|>` | `head_display/tutor_tools.py` |
| LoRA | rank 32, alpha 64, dropout 0.05, all linear layers, lr 2e-4, cosine, 3 epochs | `train_lora.py` defaults; chris-v1 used them |
| Trainable params | 22,216,704 of 1,192,557,312 (1.86 %) | training log from an earlier session |
| Data | 1,216 train / 64 val; teacher Qwen3-32B; loss on the reply only | `REDESIGN_GOAL.md`, `make_dataset.py` |
| Results (base → chris-v1) | tool when needed 0/25 → 24/25; no tool in plain talk 44/44 → 43/44; median 126 → 34 words | `REDESIGN_GOAL.md` |
| On the Uno Q | Q4_0 GGUF, 696 MB, about 7.6 tokens/s | file size; `REDESIGN_GOAL.md` |

Simplifications the narration makes on purpose:
- It doesn't explain grouped-query attention (8 key/value heads shared by 32 query heads). That is shown only on screen.
- It doesn't explain the conv block's gating.
- It skips RMSNorm and rotary position encoding.
