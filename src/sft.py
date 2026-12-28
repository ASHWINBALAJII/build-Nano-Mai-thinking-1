# sft , step 1 of rlhf , same steps as ashwani kumar's 1-SFT notebook
# but on our pretrained MAI model with gpt2 tiktoken instead of hf gpt2
# run: python src/sft.py   (PRETRAINED=path/to/latest.pt , LOG_DIR=where to save)
import os
import torch
import tiktoken
from datasets import load_dataset
from torch.utils.data import DataLoader

#auto detect device
device = "cpu"
if torch.cuda.is_available():
    device = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = "mps"
print(f"using device: {device}")
device_type = "cuda" if device.startswith("cuda") else device
torch.manual_seed(1337)

# ---------------- tokenizer ----------------
enc = tiktoken.get_encoding("gpt2")
eot = enc.eot_token # 50256 , gpt2 has no pad token so we pad with eot like ashwani does

# encoding
text = "Hello, this is the first step of RLHF training."
tokens = enc.encode(text)
print(tokens)
# decoding
print(enc.decode(tokens))
# a batch
texts = ['Hello, this is the first step of RLHF training.', 'I have a dog', 'I also have a cat']
for tokens in enc.encode_ordinary_batch(texts):
    print(enc.decode(tokens))

# ---------------- dataset ----------------
ds = load_dataset("stanfordnlp/sst2") # movie review sentences , tiny (~3MB)
ds_train, ds_val = ds['train'], ds['validation']
print(ds_train)
print(ds_train[6])

def tokenize(batch):
    return {'input_ids': enc.encode_ordinary_batch(batch['sentence'])}

map_kwargs = {
    'batched': True,
    'batch_size': 512,
    'remove_columns': ['idx', 'sentence', 'label']
}
tokenized_train = ds_train.map(tokenize, **map_kwargs)
tokenized_val = ds_val.map(tokenize, **map_kwargs)
for i, seq in enumerate(tokenized_train[5:10]['input_ids']):
    print(f'{i+1}: {enc.decode(seq)}')

# filter out sentences shorter than 5 tokens
print(len(tokenized_train), len(tokenized_val))
tokenized_train = tokenized_train.filter(lambda x: len(x['input_ids']) > 5)
tokenized_val = tokenized_val.filter(lambda x: len(x['input_ids']) > 5)
print(len(tokenized_train), len(tokenized_val))

# ---------------- dataloader ----------------
# our model takes (x, y) with y already shifted by one , so this replaces hf's DataCollatorForLanguageModeling
# each sentence starts with eot like every doc did in pretraining
# pad on the right with eot , labels are -100 there so the loss skips them
# right padding + causal attention means real tokens never see the pads , so no attention mask needed
def collate(batch):
    seqs = [[eot] + b['input_ids'] for b in batch]
    max_len = max(len(s) for s in seqs)
    x = torch.full((len(seqs), max_len), eot, dtype=torch.long)
    y = torch.full((len(seqs), max_len), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        s = torch.tensor(s, dtype=torch.long)
        x[i, :len(s)] = s
        y[i, :len(s)-1] = s[1:]
    return x, y

dataloader_params = {
    'batch_size': 32,
    'collate_fn': collate
}
train_dataloader = DataLoader(tokenized_train, shuffle=True, **dataloader_params)
val_dataloader = DataLoader(tokenized_val, **dataloader_params)
print(len(train_dataloader), "train batches")

x, y = next(iter(train_dataloader))
print(x.shape)
print(x[0])
print(y[0])
