"""
inference server for the full MAI (gpt2 tokenizer , 1024 token context)

the engine itself is in ../infer , this only picks the tokenizer and the defaults.

    python serve.py serve --model log/latest.pt
    python serve.py generate --prompt "The capital of France is"
    python serve.py kv-demo | attn-demo | bench
"""
import os
import sys

sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from infer.cli import main
from infer.text import Gpt2Tokens

if __name__ == "__main__":
    main(Gpt2Tokens(), prompt="The capital of France is", max_model_len=1024, dtype="bfloat16")
