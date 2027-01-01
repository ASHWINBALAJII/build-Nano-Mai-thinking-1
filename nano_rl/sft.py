# sft , step 1 of rlhf (ashwani kumar's 1-SFT notebook) for the tiny byte level MAI
# fine-tunes the tinystories model on sst2 movie review sentences
# run: python sft.py   (LOG_DIR has latest.pt , MAX_STEPS for a quick test , DEVICE to force cpu/mps)
import os
import time
from dataclasses import asdict
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from model import MAI, MAIConfig
import tokenizer as tok

#auto detect device
device = "cpu"
if torch.cuda.is_available():
    device = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = "mps"
device = os.environ.get("DEVICE", device)
print(f"using device: {device}")
device_type = "cuda" if device.startswith("cuda") else device
torch.manual_seed(1337)

eot = tok.EOT
print(tok.encode("Hello, this is the first step of RLHF training."))
print(tok.decode(tok.encode("Hello, this is the first step of RLHF training.")))

# ---------------- dataset ----------------
ds = load_dataset("stanfordnlp/sst2")
ds_train, ds_val = ds['train'], ds['validation']
print(ds_train[6])

# context is 256 bytes , so cut long sentences to 255 (+1 for the eot in front)
MAX_BYTES = 255
def tokenize(batch):
    return {'input_ids': [tok.encode(s)[:MAX_BYTES] for s in batch['sentence']]}

map_kwargs = {'batched': True, 'batch_size': 512, 'remove_columns': ['idx', 'sentence', 'label']}
tokenized_train = ds_train.map(tokenize, **map_kwargs)
tokenized_val = ds_val.map(tokenize, **map_kwargs)
for i, seq in enumerate(tokenized_train[5:10]['input_ids']):
    print(f'{i+1}: {tok.decode(seq)}')

# drop tiny fragments , 20 bytes is about the 5 gpt2 tokens the main repo used
print(len(tokenized_train), len(tokenized_val))
tokenized_train = tokenized_train.filter(lambda x: len(x['input_ids']) > 20)
tokenized_val = tokenized_val.filter(lambda x: len(x['input_ids']) > 20)
print(len(tokenized_train), len(tokenized_val))

# ---------------- dataloader ----------------
# eot in front like pretraining , right pad with eot , labels -100 on the pads so the loss skips them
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

train_dataloader = DataLoader(tokenized_train, batch_size=32, shuffle=True, collate_fn=collate)
val_dataloader = DataLoader(tokenized_val, batch_size=32, collate_fn=collate)
print(len(train_dataloader), "train batches")

# ---------------- load the pretrained model ----------------
log_dir = os.environ.get("LOG_DIR", "log")
pretrained_path = os.environ.get("PRETRAINED", os.path.join(log_dir, "latest.pt"))
ckpt = torch.load(pretrained_path, map_location="cpu", weights_only=False)
model = MAI(MAIConfig(**ckpt['config']))
model.load_state_dict(ckpt['model'])
model.to(device)
print(f"loaded pretrained model from {pretrained_path} (step {ckpt['step']})")
del ckpt

# ---------------- supervised fine-tuning ----------------
# tiny model trained at 2e-3 , so it needs a bigger lr than the full one (5e-5)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
num_epochs = 1
max_steps = int(os.environ.get("MAX_STEPS", 0)) # 0 = full epoch

def validate(epoch):
    model.eval()
    total_loss = 0.0
    n = 0
    for x, y in val_dataloader:
        x, y = x.to(device), y.to(device)
        with torch.no_grad():
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                logits, loss, aux = model(x, y)
            total_loss += (loss - aux).item()
            n += 1
        if max_steps and n >= 5:
            break
    print(f'val_loss at {epoch} epoch: {total_loss / n:.4f}')

def sample(prompt="the movie"):
    model.eval()
    x = torch.tensor([[eot] + tok.encode(prompt)], device=device)
    g = torch.Generator(device=device).manual_seed(42)
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
        out = model.generate(x, 60, generator=g)
    print('sample:', repr(tok.decode(out[0].tolist())))

validate(0)
sample()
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
        model.end_global_batch()
        print(f'step {step:4d} | loss: {loss.item() - aux.item():.4f} | aux: {aux.item():.4f} | dt: {(time.time()-t0)*1000:.0f}ms')
        step += 1
        if max_steps and step >= max_steps:
            break
    validate(epoch+1)
    sample()

# ---------------- save the model ----------------
sft_path = os.path.join(log_dir, "sft_model.pt")
torch.save({'model': model.state_dict(), 'config': asdict(model.config)}, sft_path)
print(f"saved sft model to {sft_path}")
sft = torch.load(sft_path, map_location="cpu", weights_only=False)
reloaded = MAI(MAIConfig(**sft['config']))
reloaded.load_state_dict(sft['model'])
print("reloaded sft model ok")
