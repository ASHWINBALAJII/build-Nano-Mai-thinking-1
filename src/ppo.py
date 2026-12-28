# ppo , step 3 of rlhf , same steps as ashwani kumar's 3-RLHF notebook
# the sft model learns to write positive sst2 sentences , scored by the reward model
# run: python src/ppo.py   (LOG_DIR has sft_model.pt and reward_model.pt , saves ppo_model.pt there)
import os
import random
import torch
import tiktoken
from datasets import load_dataset
from torch.utils.data import DataLoader
from model import MAIConfig
from rlhf_heads import MAIRewardModel, MAIWithValueHead

#auto detect device
device = "cpu"
if torch.cuda.is_available():
    device = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = "mps"
print(f"using device: {device}")
device_type = "cuda" if device.startswith("cuda") else device
torch.manual_seed(1337)
random.seed(1337)

enc = tiktoken.get_encoding("gpt2")
REWARD_TOKEN_ID = enc.eot_token
log_dir = os.environ.get("LOG_DIR", "log")

# ---------------- reward model ----------------
rm = torch.load(os.path.join(log_dir, "reward_model.pt"), map_location="cpu", weights_only=False)
reward_model = MAIRewardModel(MAIConfig(**rm['config']))
reward_model.load_state_dict(rm['model'])
reward_model.eval()
del rm

# ---------------- model with value head ----------------
# the policy starts from the sft model , the value head is new
# dropout off for ppo , otherwise the same tokens get different logprobs every pass and the ratio is noise
sft = torch.load(os.path.join(log_dir, "sft_model.pt"), map_location="cpu", weights_only=False)
model = MAIWithValueHead(MAIConfig(**{**sft['config'], 'dropout': 0.0}))
model.llm.load_state_dict(sft['model'])
del sft

# ---------------- dataset ----------------
dataset = load_dataset("stanfordnlp/sst2")
ds_train, ds_val = dataset['train'], dataset['validation']

# filtering , keep sentences with more than 8 words
print(len(ds_train))
ds_train = ds_train.filter(lambda x: len(x['sentence'].split(' ')) > 8)
ds_val = ds_val.filter(lambda x: len(x['sentence'].split(' ')) > 8)
print(len(ds_train), len(ds_val))

# the query is just the first 2-7 tokens of a sentence , the model has to finish it
input_min_token_length = 2
input_max_token_length = 8
input_token_length_range = list(range(input_min_token_length, input_max_token_length))
print(input_token_length_range)

def tokenize(sample):
    input_size = random.choice(input_token_length_range)
    sample['input_ids'] = [enc.eot_token] + enc.encode_ordinary(sample['sentence'])[:input_size] # starts with eot like pretraining
    sample['query'] = enc.decode(sample['input_ids'][1:])
    return sample

map_kwargs = {
    "batched": False,
    "remove_columns": ['idx', 'sentence', 'label']
}
tokenized_train = ds_train.map(tokenize, **map_kwargs)
tokenized_val = ds_val.map(tokenize, **map_kwargs)
print(tokenized_train[6])

batch_size = 32

def collator(batch):
    return dict((key, [torch.tensor(d[key]) if key == 'input_ids' else d[key] for d in batch]) for key in batch[0])

train_dataloader = DataLoader(tokenized_train, batch_size=batch_size, collate_fn=collator, shuffle=True)
val_dataloader = DataLoader(tokenized_val, batch_size=batch_size, collate_fn=collator, shuffle=True)

# responses are 5-15 new tokens
output_min_length = 5
output_max_length = 16

# ---------------- sample generation ----------------
model.to(device)
reward_model.to(device)

def generate(query, new_tokens):
    model.eval()
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
        return model.generate(query.unsqueeze(0), new_tokens).squeeze(0)

def score(query_response):
    # stick the reward token on the end and read the reward model there , mapped from (0, 1) to (-1, 1)
    with torch.no_grad():
        query_response_score = torch.cat([query_response, torch.tensor([REWARD_TOKEN_ID], device=device)])
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            scores, _ = reward_model(query_response_score.unsqueeze(0))
        return 2 * (scores.squeeze(0)[-1] - 0.5)

sample = torch.tensor([enc.eot_token] + enc.encode_ordinary('Hi, this'), device=device)
query_response = generate(sample, random.choice(list(range(output_min_length, output_max_length))))
print(enc.decode(query_response[1:].tolist()))
print(score(query_response))

# ---------------- batch generation ----------------
def generate_batch(batch):
    query_tensors = [q.to(device) for q in batch['input_ids']]
    response_tensors, query_response_tensors, score_tensors = [], [], []
    for query in query_tensors:
        new_tokens = random.choice(list(range(output_min_length, output_max_length)))
        query_response = generate(query, new_tokens)
        response_len = len(query_response) - len(query)
        response_tensors.append(query_response[-response_len:])
        query_response_tensors.append(query_response)
        score_tensors.append(score(query_response))
    return query_tensors, response_tensors, query_response_tensors, score_tensors

batch = next(iter(train_dataloader))
query_tensors, response_tensors, query_response_tensors, score_tensors = generate_batch(batch)
batch["response"] = [enc.decode(r.tolist()) for r in response_tensors]
for q, r, s in list(zip(batch['query'], batch['response'], score_tensors))[:4]:
    print(f"{s.item():+.3f} | {q} || {r}")
