# sft , step 1 of rlhf , same steps as ashwani kumar's 1-SFT notebook
# but on our pretrained MAI model with gpt2 tiktoken instead of hf gpt2
# run: python src/sft.py   (PRETRAINED=path/to/latest.pt , LOG_DIR=where to save)
import os
import time
from dataclasses import asdict
import torch
import tiktoken
from datasets import load_dataset
from torch.utils.data import DataLoader
from model import MAI, MAIConfig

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

# ---------------- load the pretrained model ----------------
log_dir = os.environ.get("LOG_DIR", "log")
pretrained_path = os.environ.get("PRETRAINED", os.path.join(log_dir, "latest.pt"))
ckpt = torch.load(pretrained_path, map_location="cpu", weights_only=False)
model = MAI(MAIConfig(**ckpt['config']))
model.load_state_dict(ckpt['model'])
model.to(device)
print(f"loaded pretrained model from {pretrained_path} (step {ckpt['step']})")
del ckpt # the optimizer state in there is big and we dont need it

# ---------------- supervised fine-tuning ----------------
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
num_epochs = 1
max_steps = int(os.environ.get("MAX_STEPS", 0)) # 0 = full epoch , small number for a quick test

def validate(epoch):
    model.eval()
    total_loss = 0.0
    for x, y in val_dataloader:
        x, y = x.to(device), y.to(device)
        with torch.no_grad():
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                logits, loss, aux = model(x, y)
            total_loss += (loss - aux).item() # only the lm loss
    print(f'val_loss at {epoch} epoch:', total_loss / len(val_dataloader))

validate(0)
step = 0
for epoch in range(num_epochs):
    model.train()
    for x, y in train_dataloader:
        t0 = time.time()
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            logits, loss, aux = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        model.end_global_batch() # moe expert counts for the load balance loss
        print(f'step {step:4d} | loss: {loss.item() - aux.item():.4f} | aux: {aux.item():.4f} | dt: {(time.time()-t0)*1000:.0f}ms')
        step += 1
        if max_steps and step >= max_steps:
            break
    validate(epoch+1)

# ---------------- save the model ----------------
sft_path = os.path.join(log_dir, "sft_model.pt")
torch.save({'model': model.state_dict(), 'config': asdict(model.config)}, sft_path)
print(f"saved sft model to {sft_path}")

# load it back to check it works
sft = torch.load(sft_path, map_location="cpu", weights_only=False)
reloaded = MAI(MAIConfig(**sft['config']))
reloaded.load_state_dict(sft['model'])
print("reloaded sft model ok")
