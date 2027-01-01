# reward model , step 2 of rlhf (ashwani kumar's 2-RM notebook) for the tiny byte level MAI
# pretrained MAI + a reward head , learns if an sst2 sentence is positive (1) or negative (0)
# run: python reward_model.py   (LOG_DIR has latest.pt , MAX_STEPS for a quick test , DEVICE to force cpu/mps)
import os
import time
from dataclasses import asdict
import torch
import torch.nn as nn
from datasets import load_dataset
from torch.utils.data import DataLoader
from model import MAIConfig
from rlhf_heads import MAIRewardModel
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

# ---------------- dataset ----------------
dataset = load_dataset("stanfordnlp/sst2")
ds_train, ds_val = dataset['train'], dataset['validation']
print(ds_train[4])

# reward is read at an extra eot stuck on the end , by then the model has seen the whole sentence
REWARD_TOKEN_ID = tok.EOT
MAX_BYTES = 254 # eot + sentence + reward token fits in the 256 context

def tokenize(batch):
    outputs = {'input_ids': [], 'score': [], 'score_index': []}
    for s, label in zip(batch['sentence'], batch['label']):
        ids = [tok.EOT] + tok.encode(s)[:MAX_BYTES] + [REWARD_TOKEN_ID]
        outputs['input_ids'].append(ids)
        outputs['score'].append(float(label))
        outputs['score_index'].append(len(ids) - 1)
    return outputs

map_kwargs = {"batched": True, "batch_size": 512, "remove_columns": ['idx', 'sentence', 'label']}
tokenized_train = ds_train.map(tokenize, **map_kwargs)
tokenized_val = ds_val.map(tokenize, **map_kwargs)

# drop tiny fragments (+2 for the eot at each end)
tokenized_train = tokenized_train.filter(lambda x: len(x['input_ids']) > 22)
tokenized_val = tokenized_val.filter(lambda x: len(x['input_ids']) > 22)
print(len(tokenized_train), len(tokenized_val))

# ---------------- dataloader ----------------
# right pad with eot , causal attention means the reward token never sees the pads
def collate(batch):
    max_len = max(len(b['input_ids']) for b in batch)
    x = torch.full((len(batch), max_len), tok.EOT, dtype=torch.long)
    for i, b in enumerate(batch):
        x[i, :len(b['input_ids'])] = torch.tensor(b['input_ids'], dtype=torch.long)
    score = torch.tensor([b['score'] for b in batch])
    score_index = torch.tensor([b['score_index'] for b in batch])
    return x, score, score_index

train_dataloader = DataLoader(tokenized_train, batch_size=64, shuffle=True, collate_fn=collate)
val_dataloader = DataLoader(tokenized_val, batch_size=64, shuffle=True, collate_fn=collate)

x, score, score_index = next(iter(train_dataloader))
print(score[1], score_index[1], repr(tok.decode(x[1, :score_index[1]+1].tolist())))

# ---------------- llm with reward head ----------------
# like ashwani , starts from the pretrained model (not the sft one)
log_dir = os.environ.get("LOG_DIR", "log")
pretrained_path = os.environ.get("PRETRAINED", os.path.join(log_dir, "latest.pt"))
ckpt = torch.load(pretrained_path, map_location="cpu", weights_only=False)
config = MAIConfig(**ckpt['config'])
model = MAIRewardModel(config)
model.llm.load_state_dict(ckpt['model'])
del ckpt
print(f"loaded pretrained model from {pretrained_path}")

# ---------------- training config ----------------
model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4) # higher than the full one (1e-4) , small model
criterion = nn.BCELoss()
num_epochs = 1
max_steps = int(os.environ.get("MAX_STEPS", 0)) # 0 = full epoch

def score_at_index(x, score_index):
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
        scores, aux = model(x)
    batch_indices = torch.arange(scores.shape[0], device=scores.device)
    return scores[batch_indices, score_index], aux

def validate():
    model.eval()
    total_loss = 0
    for x, target, score_index in val_dataloader:
        x, target, score_index = x.to(device), target.to(device), score_index.to(device)
        with torch.no_grad():
            score, aux = score_at_index(x, score_index)
            total_loss += criterion(score, target).item()
    print(f'validation loss: {total_loss / len(val_dataloader):.4f}')

# ---------------- training loop ----------------
validate()
step = 0
for epoch in range(num_epochs):
    model.train()
    for x, target, score_index in train_dataloader:
        t0 = time.time()
        x, target, score_index = x.to(device), target.to(device), score_index.to(device)
        score, aux = score_at_index(x, score_index)
        loss = criterion(score, target) + aux # aux keeps the moe experts balanced
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        model.llm.end_global_batch()
        acc = ((score > 0.5).float() == target).float().mean().item()
        print(f'step {step:4d} | loss: {loss.item() - aux.item():.4f} | acc: {acc:.3f} | aux: {aux.item():.4f} | dt: {(time.time()-t0)*1000:.0f}ms')
        step += 1
        if max_steps and step >= max_steps:
            break
    validate()

rm_path = os.path.join(log_dir, "reward_model.pt")
torch.save({'model': model.state_dict(), 'config': asdict(config)}, rm_path)
print(f"saved reward model to {rm_path}")

# ---------------- confusion matrix ----------------
# rows = true label (neg , pos) , cols = predicted (neg , pos) , score > 0.5 means positive
model.eval()
cm = torch.zeros(2, 2, dtype=torch.long)
for x, target, score_index in val_dataloader:
    x, target, score_index = x.to(device), target.to(device), score_index.to(device)
    with torch.no_grad():
        score, aux = score_at_index(x, score_index)
    for t, p in zip(target.long().tolist(), (score > 0.5).long().tolist()):
        cm[t, p] += 1
print(cm)
print(f"accuracy: {(cm[0, 0] + cm[1, 1]).item() / cm.sum().item():.3f}")
