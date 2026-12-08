"""Sentence embedding for move descriptions: all-MiniLM-L6-v2 (the laptop's semantics model), mean pooled.

Used both to build the v2 action training set and at runtime, so the two always match.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ASSETS = Path(__file__).resolve().parents[1] / "assets/semantics"


class CaptionEncoder:
    def __init__(self, threads=1):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.model = ort.InferenceSession(str(ASSETS / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(ASSETS / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(64)
        self.embed = lru_cache(maxsize=1024)(self._embed)

    def _embed(self, text):
        encoded = self.tokenizer.encode(" ".join(text.strip().split()).casefold())
        ids = np.asarray(encoded.ids, np.int64)[None]
        feeds = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
        hidden = self.model.run(None, {i.name: feeds[i.name] for i in self.model.get_inputs()})[0][0]
        vector = hidden.mean(axis=0)
        return (vector / max(1e-6, float(np.linalg.norm(vector)))).astype(np.float32)

    def __call__(self, text):
        return self.embed(text)
