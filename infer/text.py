"""
tokenizers the engine can use , plus streaming text out of them

a tokenizer here is anything with .eot , .vocab , .encode(text) and .decode(ids) where decode
leaves eot out.
"""


class ByteTokens:
    # the tiny model , raw utf-8 bytes (wraps nano_rl/tokenizer.py)
    def __init__(self, module):
        self.m = module
        self.eot = module.EOT
        self.vocab = module.VOCAB_SIZE

    def encode(self, text):
        return self.m.encode(text)

    def decode(self, ids):
        return self.m.decode(ids)


class Gpt2Tokens:
    # the full model , gpt2 bpe from tiktoken
    def __init__(self, name: str = "gpt2"):
        import tiktoken
        self.enc = tiktoken.get_encoding(name)
        self.eot = self.enc.eot_token
        self.vocab = self.enc.n_vocab

    def encode(self, text):
        return self.enc.encode_ordinary(text)

    def decode(self, ids):
        # our vocab is padded past gpt2's , the padding ids and eot have no text
        return self.enc.decode([t for t in ids if t < self.eot])


class TextStream:
    """decodes the whole output each time and hands out what is new.
    a trailing \\ufffd means a multi byte character is only half there , hold it back"""

    def __init__(self, tokenizer):
        self.decode = tokenizer.decode
        self.shown = 0

    def push(self, ids, final: bool):
        text = self.decode(ids)
        ready = text if final else text.rstrip("\ufffd")
        new = ready[self.shown:]
        self.shown = max(self.shown, len(ready))
        return ready, new
