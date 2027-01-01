# byte level tokenizer for the tiny model
# a 50k gpt2 vocab would eat most of a tiny model just in the embedding , so we use raw utf-8 bytes
# ids 0-255 = bytes , 256 = eot (marks where each story starts) , vocab padded to 264 (multiple of 8)
EOT = 256
VOCAB_SIZE = 264

def encode(text):
    return list(text.encode("utf-8"))

def decode(ids):
    # drop eot / padding ids , bad byte sequences become "?" instead of crashing
    return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")
