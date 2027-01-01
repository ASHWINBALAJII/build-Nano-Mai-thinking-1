# ppo , step 3 of rlhf (ashwani kumar's 3-RLHF notebook) for the tiny byte level MAI
# the sft model learns to write positive sst2 sentences , scored by the reward model
# run: python ppo.py   (LOG_DIR has sft_model.pt and reward_model.pt , MAX_STEPS default 250 , DEVICE to force cpu/mps)
import os
import copy
import random
import time
import numpy as np
import torch
import torch.nn.functional as F
from dataclasses import asdict
from datasets import load_dataset
from torch.utils.data import DataLoader
from model import MAIConfig
from rlhf_heads import MAIRewardModel, MAIWithValueHead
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
random.seed(1337)

REWARD_TOKEN_ID = tok.EOT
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

# the query is the first 2-7 words of a sentence (a gpt2 token is about a word) , the model has to finish it
input_min_token_length = 2
input_max_token_length = 8
input_token_length_range = list(range(input_min_token_length, input_max_token_length))
print(input_token_length_range)

def tokenize(sample):
    input_size = random.choice(input_token_length_range)
    words = ' '.join(sample['sentence'].split(' ')[:input_size])
    sample['input_ids'] = [tok.EOT] + tok.encode(words) # starts with eot like pretraining
    sample['query'] = words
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

# responses are 20-60 new bytes (about the 5-15 gpt2 tokens the main repo used)
output_min_length = 20
output_max_length = 61

# ---------------- sample generation ----------------
model.to(device)
reward_model.to(device)

def generate(query, new_tokens, m=None, generator=None):
    m = m or model
    m.eval()
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
        query_response = m.generate(query.unsqueeze(0), new_tokens, generator=generator).squeeze(0)
    # stop at the first eot like hf generate does , keep the eot itself
    response = query_response[len(query):]
    eots = (response == tok.EOT).nonzero()
    if len(eots) > 0:
        query_response = query_response[:len(query) + eots[0].item() + 1]
    return query_response

def score(query_response):
    # stick the reward token on the end and read the reward model there , mapped from (0, 1) to (-1, 1)
    with torch.no_grad():
        query_response_score = torch.cat([query_response, torch.tensor([REWARD_TOKEN_ID], device=device)])
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            scores, _ = reward_model(query_response_score.unsqueeze(0))
        return 2 * (scores.squeeze(0)[-1] - 0.5)

sample = torch.tensor([tok.EOT] + tok.encode('Hi, this'), device=device)
query_response = generate(sample, random.choice(list(range(output_min_length, output_max_length))))
print(repr(tok.decode(query_response[1:].tolist())))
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
batch["response"] = [tok.decode(r.tolist()) for r in response_tensors]
for q, r, s in list(zip(batch['query'], batch['response'], score_tensors))[:4]:
    print(f"{s.item():+.3f} | {q} || {r}")

# ---------------- compute reward ----------------
# reward = score - beta * log(pi_rl / pi_sft) , the kl part stops the policy drifting too far from sft
ref_model = copy.deepcopy(model) # frozen sft copy
ref_model.eval()
for p in ref_model.parameters():
    p.requires_grad = False

def pad(seqs):
    # right pad with eot , causal attention means the real tokens never see the pads
    x = torch.full((len(seqs), max(len(q) for q in seqs)), tok.EOT, dtype=torch.long, device=device)
    for i, q in enumerate(seqs):
        x[i, :len(q)] = q
    return x

def logprobs_from_logits(logits, labels):
    logp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    return torch.gather(logp, 2, labels.unsqueeze(-1)).squeeze(-1) # b, seq

def compute_rewards(input_ids, query_tensors, response_tensors, score_tensors):
    model.eval()
    with torch.no_grad():
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            logits, values, _ = model(input_ids) # b, seq, vocab
            ref_logits, _, _ = ref_model(input_ids)
        labels = input_ids[:, 1:] # b, seq
        logp = logprobs_from_logits(logits, labels)
        ref_logp = logprobs_from_logits(ref_logits, labels)

        kl = logp - ref_logp
        beta = 0.2
        rewards = - beta * kl
        # mask = only the response tokens (labels position t predicts token t+1)
        masks = torch.zeros_like(rewards)
        values = values[:, :-1].clone()
        for j in range(len(query_tensors)):
            start = len(query_tensors[j]) - 1
            end = start + len(response_tensors[j])
            masks[j, start:end] = 1
            rewards[j, end - 1] += score_tensors[j] # the reward model score lands on the last response token
            rewards[j, :] *= masks[j, :]
            values[j, :] *= masks[j, :]
    return logp, rewards, values, masks

input_ids = pad(query_response_tensors)
logprobs, rewards, values, masks = compute_rewards(input_ids, query_tensors, response_tensors, score_tensors)
print(rewards[0])
print(input_ids[0])
print(masks[0])
print(values[0])

# ---------------- compute advantage ----------------
def masked_mean(values, mask):
    return (values * mask).sum() / mask.sum()

def masked_var(values, mask):
    mean = masked_mean(values, mask)
    centred_values = values - mean
    return masked_mean(centred_values ** 2, mask)

def masked_whiten(values, mask):
    mean, var = masked_mean(values, mask), masked_var(values, mask)
    whitened = (values - mean) * torch.rsqrt(var + 1e-8)
    whitened += mean
    return whitened

def compute_advantage(rewards, values, masks):
    # gae , walk backwards from the last token
    lastgae = 0.0
    advantage_reversed = []
    seq_length = rewards.shape[-1]
    gamma, lam = 1.0, 0.95
    for t in reversed(range(seq_length)):
        nextvalues = values[:, t + 1] if t < seq_length - 1 else 0.0
        delta = rewards[:, t] + gamma * nextvalues - values[:, t]
        lastgae = delta + gamma * lam * lastgae
        advantage_reversed.append(lastgae)
    advantages = torch.stack(advantage_reversed[::-1], dim=1)
    advantages = masked_whiten(advantages, masks)
    returns = advantages + values
    return advantages, returns

advantages, returns = compute_advantage(rewards, values, masks)
print(advantages[0])
print(returns[0])

# ---------------- mini-batch ppo training ----------------
learning_rate = 3e-5 # a bit higher than the full one (1e-5) , small model
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
mini_batch_size = 4
ppo_epochs = 4
cliprange_ratio = 0.2
v_loss_coeff = 0.1
ratio_threshold = 10

def compute_loss(old_logprobs, values, logprobs, vpreds, masks, advantages, returns):
    ratio = torch.exp(logprobs - old_logprobs)
    pg_loss1 = - ratio * advantages
    pg_loss2 = - torch.clamp(ratio, 1 - cliprange_ratio, 1 + cliprange_ratio) * advantages
    pg_loss = masked_mean(torch.max(pg_loss1, pg_loss2), masks)

    v_loss = masked_mean((vpreds - returns) ** 2, masks)
    loss = pg_loss + v_loss_coeff * v_loss

    # skip the update if the policy moved way too far
    avg_ratio = masked_mean(ratio, masks)
    if avg_ratio > ratio_threshold:
        pg_loss = pg_loss * 0.0
        v_loss = v_loss * 0.0
        loss = loss * 0.0
    return loss, v_loss

def mini_batch_train(input_ids, logprobs, values, masks, advantages, returns):
    model.train() # dropout is 0 , train mode just lets the moe count experts for the balance loss
    bs = len(input_ids) # last batch can be smaller than 32
    for ep in range(ppo_epochs):
        batch_inds = np.random.permutation(bs)
        for start in range(0, bs, mini_batch_size):
            mb = torch.as_tensor(batch_inds[start:start + mini_batch_size], device=device)
            mb_input_ids = input_ids[mb]
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                mb_logits, mb_vpreds, aux = model(mb_input_ids)
            mb_logprobs = logprobs_from_logits(mb_logits, mb_input_ids[:, 1:])

            loss, loss_v = compute_loss(
                logprobs[mb],
                values[mb],
                mb_logprobs,
                mb_vpreds[:, :-1],
                masks[mb],
                advantages[mb],
                returns[mb]
            )
            loss = loss + aux # keep the moe experts balanced
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.llm.end_global_batch()
    return loss.item(), loss_v.item()

# ---------------- train rlhf ----------------
num_epochs = 1
max_steps = int(os.environ.get("MAX_STEPS", 250)) # a full epoch is ~1500 batches (~8h on a mac) , 250 is plenty to see it work
step = 0
for epoch in range(num_epochs):
    for batch in train_dataloader:
        t0 = time.time()
        # generate responses and score them
        query_tensors, response_tensors, query_response_tensors, score_tensors = generate_batch(batch)
        input_ids = pad(query_response_tensors)

        # rewards and advantages
        logprobs, rewards, values, masks = compute_rewards(input_ids, query_tensors, response_tensors, score_tensors)
        advantages, returns = compute_advantage(rewards, values, masks)

        # mini batch training
        loss, loss_v = mini_batch_train(input_ids, logprobs, values, masks, advantages, returns)
        print(f'step {step:4d} | score: {torch.stack(score_tensors).mean().item():+.4f} | loss: {loss:.4f} | v_loss: {loss_v:.4f} | dt: {time.time()-t0:.1f}s')
        if step % 25 == 0:
            for q, r, s in list(zip(batch['query'], response_tensors, score_tensors))[:2]:
                print(f"    {s.item():+.3f} | {q} || {tok.decode(r.tolist())!r}")
        step += 1
        if max_steps and step >= max_steps:
            break
    print(f'epoch {epoch + 1} finished')

# ---------------- validation ----------------
# same response lengths and same sampling seed for both models so the comparison is fair
val_gen_lengths = [random.choice(list(range(output_min_length, output_max_length))) for _ in range(len(tokenized_val))]
print(val_gen_lengths[:10])
max_val_batches = int(os.environ.get("MAX_VAL_BATCHES", 4)) # 4 batches = 128 queries , the whole val set takes a while on a mac
val_dataloader = DataLoader(tokenized_val, batch_size=batch_size, collate_fn=collator) # no shuffle , same queries for both

def validate(m):
    scores = []
    generator = torch.Generator(device=device).manual_seed(1337)
    for b, batch in enumerate(val_dataloader):
        if max_val_batches and b >= max_val_batches:
            break
        for i, query in enumerate(batch['input_ids']):
            new_tokens = val_gen_lengths[b * batch_size + i]
            query_response = generate(query.to(device), new_tokens, m=m, generator=generator)
            scores.append(score(query_response).item())
    print('avg score:', sum(scores) / len(scores))

print("ppo model:")
validate(model)
print("sft model:")
validate(ref_model)

ppo_path = os.path.join(log_dir, "ppo_model.pt")
torch.save({'model': model.llm.state_dict(), 'v_head': model.v_head.state_dict(), 'config': asdict(model.llm.config)}, ppo_path)
print(f"saved ppo model to {ppo_path}")
