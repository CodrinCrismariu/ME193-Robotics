"""Stage the official Kimodo and LLM2Vec weights. Private access is passed through stdin once."""
import os
import sys
from huggingface_hub import snapshot_download
from pathlib import Path

def main():
    os.umask(0o077)
    token=sys.stdin.readline().strip()
    if not token:raise RuntimeError("Expected Hugging Face access on standard input")
    cache=Path("assets/hf-kimodo/hub").resolve()
    for repo in ["nvidia/Kimodo-G1-RP-v1","McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
                 "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised",
                 "meta-llama/Meta-Llama-3-8B-Instruct"]:
        snapshot_download(repo,token=token,cache_dir=str(cache),ignore_patterns=["original/*","*.pth","*.bin"],
                          max_workers=3)
        print("Staged "+repo,flush=True)
if __name__=="__main__":main()

