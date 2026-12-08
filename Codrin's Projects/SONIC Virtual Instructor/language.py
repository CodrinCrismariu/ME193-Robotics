"""Small autoregressive transformer. All parameters are trained in this project."""
from dataclasses import asdict, dataclass
import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 4096
    width: int = 320
    heads: int = 5
    layers: int = 8
    context: int = 192


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        self.norm1 = nn.LayerNorm(cfg.width)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width, bias=False)
        self.proj = nn.Linear(cfg.width, cfg.width, bias=False)
        self.mlp = nn.Sequential(nn.Linear(cfg.width, 4 * cfg.width), nn.GELU(approximate="tanh"),
                                 nn.Linear(4 * cfg.width, cfg.width))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.norm2(x))


class LanguageModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.tokens = nn.Embedding(cfg.vocab, cfg.width)
        self.position = nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.Sequential(*(Block(cfg) for _ in range(cfg.layers)))
        self.final = nn.LayerNorm(cfg.width)
        nn.init.normal_(self.tokens.weight, std=0.02)
        nn.init.normal_(self.position.weight, std=0.02)

    def forward(self, ids):
        h = self.tokens(ids) + self.position(torch.arange(ids.size(1), device=ids.device))
        return F.linear(self.final(self.blocks(h)), self.tokens.weight)

    @classmethod
    def load(cls, path, device="cpu"):
        state = torch.load(path, map_location=device, weights_only=True)
        model = cls(Config(**state["config"])).to(device)
        model.load_state_dict(state["model"])
        return model.eval()

    def snapshot(self):
        return {"config": asdict(self.config), "model": self.state_dict()}

    @torch.inference_mode()
    def answer(self, tokenizer, prompt):
        prefix = tokenizer.encode("<user> " + prompt.strip().casefold() + " <assistant>").ids
        if len(prefix) > self.config.context - 50:
            raise ValueError("Please use a shorter instruction.")
        ids = torch.tensor([prefix], device=self.tokens.weight.device)
        output = []
        for _ in range(min(96, self.config.context - len(prefix))):
            next_id = self(ids)[:, -1].argmax(-1, keepdim=True)
            token = next_id.item()
            if token == tokenizer.token_to_id("<eos>"):
                break
            output.append(token)
            ids = torch.cat((ids, next_id), dim=1)
        raw = tokenizer.decode(output, skip_special_tokens=False)
        reply, sep, motion = raw.partition("<motion>")
        return {"reply": reply.strip(), "motion": motion.strip() if sep else "", "raw": raw}
