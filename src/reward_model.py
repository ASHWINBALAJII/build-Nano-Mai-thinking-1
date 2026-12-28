# reward model , step 2 of rlhf , same steps as ashwani kumar's 2-RM Training notebook
# our pretrained MAI + a reward head , trained to say if an sst2 sentence is positive (1) or negative (0)
# run: python src/reward_model.py   (PRETRAINED=path/to/latest.pt , LOG_DIR=where to save)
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

enc = tiktoken.get_encoding("gpt2")

# ---------------- dataset ----------------
dataset = load_dataset("stanfordnlp/sst2")
ds_train, ds_val = dataset['train'], dataset['validation']
print(ds_train[4])

# ---------------- tokenize ----------------
# the reward is read at an extra eot token stuck on the end , by then the model has seen the whole sentence
REWARD_TOKEN_ID = enc.eot_token
print(REWARD_TOKEN_ID)

def tokenize(batch):
    outputs = {'input_ids': [], 'score': [], 'score_index': []}
    for ids, label in zip(enc.encode_ordinary_batch(batch['sentence']), batch['label']):
        ids = [enc.eot_token] + ids + [REWARD_TOKEN_ID] # starts with eot like pretraining , ends with the reward token
        outputs['input_ids'].append(ids)
        outputs['score'].append(float(label))
        outputs['score_index'].append(len(ids) - 1)
    return outputs

map_kwargs = {
    "batched": True,
    "batch_size": 512,
    "remove_columns": ['idx', 'sentence', 'label']
}
tokenized_train = ds_train.map(tokenize, **map_kwargs)
tokenized_val = ds_val.map(tokenize, **map_kwargs)
print(tokenized_train[4])

# filter out short sentences (+2 for the eot at each end , same as ashwani's > 6 with his single eot)
tokenized_train = tokenized_train.filter(lambda x: len(x['input_ids']) > 7)
tokenized_val = tokenized_val.filter(lambda x: len(x['input_ids']) > 7)
print(len(tokenized_train), len(tokenized_val))

# ---------------- dataloader ----------------
# pad on the right with eot , causal attention means the reward token never sees the pads
def collate(batch):
    max_len = max(len(b['input_ids']) for b in batch)
    x = torch.full((len(batch), max_len), enc.eot_token, dtype=torch.long)
    for i, b in enumerate(batch):
        x[i, :len(b['input_ids'])] = torch.tensor(b['input_ids'], dtype=torch.long)
    score = torch.tensor([b['score'] for b in batch])
    score_index = torch.tensor([b['score_index'] for b in batch])
    return x, score, score_index

dataloader_params = {
    'batch_size': 64,
    'shuffle': True,
    'collate_fn': collate
}
train_dataloader = DataLoader(tokenized_train, **dataloader_params)
val_dataloader = DataLoader(tokenized_val, **dataloader_params)

x, score, score_index = next(iter(train_dataloader))
print(x[1])
print(score[1], score_index[1])
print(enc.decode(x[1, :score_index[1]+1].tolist()))
