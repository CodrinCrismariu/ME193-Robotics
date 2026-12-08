"""Convert the publisher's GLM-4 BPE vocabulary, including the additional acoustic codes."""
import json
from pathlib import Path
import runpy
import sys

base=Path("assets/backbone-trials").resolve()
src=base/"llama-src"
sys.path[:0]=[str(src),str(src/"gguf-py")]
import gguf
from conversion.chatglm import ChatGLMModel


def audio_vocab(self):
    model=json.loads((self.dir_model/"tokenizer.json").read_text(encoding='utf8'))
    n=self.hparams["padded_vocab_size"]
    tokens=[f"[PAD{i}]" for i in range(n)]
    types=[gguf.TokenType.UNUSED]*n
    for word,i in model["model"]["vocab"].items():
        tokens[i]=word;types[i]=gguf.TokenType.NORMAL
    for item in model["added_tokens"]:
        i=item["id"];tokens[i]=item["content"]
        types[i]=gguf.TokenType.CONTROL if item["special"] else gguf.TokenType.USER_DEFINED
    writer=self.gguf_writer
    writer.add_tokenizer_model("gpt2");writer.add_tokenizer_pre("chatglm-bpe")
    writer.add_token_list(tokens);writer.add_token_types(types)
    writer.add_token_merges([" ".join(m) if isinstance(m,list) else m for m in model["model"]["merges"]])
    writer.add_eos_token_id(tokens.index("<|endoftext|>"))
    writer.add_eot_token_id(tokens.index("<|user|>"))
    writer.add_unk_token_id(tokens.index("<|endoftext|>"))


if __name__=="__main__":
    ChatGLMModel.set_vocab=audio_vocab
    sys.argv=[str(src/"convert_hf_to_gguf.py"),str(base/"vibes"),"--outfile",str(base/"vibes-deploy-f16.gguf"),"--outtype","f16"]
    runpy.run_path(sys.argv[0],run_name="__main__")

