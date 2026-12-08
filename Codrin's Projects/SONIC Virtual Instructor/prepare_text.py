"""Fit a new BPE tokenizer and pack public conversations for causal pretraining."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pyarrow.parquet as pq
from tokenizers import ByteLevelBPETokenizer
from fetch_assets import download, ROOT

SPECIAL = ["<pad>", "<user>", "<assistant>", "<motion>", "<done>", "<eos>"]
REV = "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc"
URL = f"https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk/resolve/{REV}/data/train-00000-of-00004.parquet"


def texts(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=["messages"]):
        for row in batch.to_pylist():
            messages = row["messages"]
            parts = ["<" + m["role"] + "> " + m["content"].strip() for m in messages
                     if m["role"] in ("user", "assistant")]
            yield " ".join(parts) + " <eos>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=18000000)
    args = parser.parse_args()
    dest = ROOT / "data"
    dest.mkdir(exist_ok=True)
    source = download((URL, ROOT / "assets/smoltalk_train.parquet"))
    from itertools import islice
    tok = ByteLevelBPETokenizer(add_prefix_space=False)
    tok.train_from_iterator(islice(texts(source), 12000), vocab_size=4096, min_frequency=2,
                            special_tokens=SPECIAL)
    tok.save(str(dest / "tokenizer.json"))
    count = 0
    with (dest / "pretrain.u16").open("wb") as stream:
        batch = []
        for document in texts(source):
            batch.append(document)
            if len(batch) < 128:
                continue
            ids = np.asarray([i for e in tok.encode_batch(batch) for i in e.ids], dtype="<u2")
            ids = ids[:args.tokens - count]
            ids.tofile(stream)
            count += len(ids)
            batch.clear()
            if count >= args.tokens:
                break
    manifest = {"source": URL, "tokens": count, "vocab": tok.get_vocab_size(),
                "tokenizer_sha256": hashlib.sha256((dest/"tokenizer.json").read_bytes()).hexdigest()}
    (dest / "pretrain.json").write_text(json.dumps(manifest, indent=2))
    print(manifest, flush=True)


if __name__ == "__main__":
    main()
