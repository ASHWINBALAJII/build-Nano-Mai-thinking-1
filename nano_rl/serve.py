"""
inference server for the tiny MAI (byte tokenizer , 256 token context)

the engine itself is in ../infer , this only picks the tokenizer and the defaults.
float32 by default so the logprobs it sends the orchestrator match the trainer's exactly.

    python serve.py serve --model log/sft_model.pt --device cpu
    python serve.py generate --prompt "this movie was"
    python serve.py kv-demo | attn-demo | bench
"""
import os
import sys

sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import tokenizer
from infer.cli import main
from infer.text import ByteTokens

if __name__ == "__main__":
    main(ByteTokens(tokenizer), prompt="this movie was", max_model_len=256, dtype="float32")
