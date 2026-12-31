# pretraining a ~1M param MAI on TinyStories with a byte level vocab
# same skeleton as the main repo's src/train.py (karpathy style) , just smaller and tuned for a mac
# run: python train_1m.py   (LOG_DIR=where to save , MAX_STEPS=override the step count)
import math
import os
import sys
import time
import atexit
from dataclasses import asdict
import torch
import torch.nn.functional as F
from datasets import load_dataset
from model import MAI, MAIConfig
import tokenizer as tok

#auto detect device
device = "cpu"
if torch.cuda.is_available():
    device = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = "mps"
print(f"using device: {device}")
device_type = "cuda" if device.startswith("cuda") else device

torch.manual_seed(1337)
if torch.cuda.is_available():
    torch.cuda.manual_seed(1337)

# ~1M params , same MAI architecture just smaller:
# 6 layers (5 local + 1 global) , width 128 , 4 q / 2 kv heads of 32 , moe on layers 1,3,5 (8 experts top-2)
# dropout 0 , a 1M model on millions of stories underfits , it never sees the same text twice
config = MAIConfig(n_layer=6, n_embd=128, n_head=4, n_kv_head=2, head_dim=32,
                   vocab_size=tok.VOCAB_SIZE, block_size=256, window_size=128, dropout=0.0)
model = MAI(config)
model.to(device)
if device_type == "cuda":
    model = torch.compile(model) # compile is slow / flaky on mps , skip it there
raw_model = getattr(model, "_orig_mod", model)
print(f"params: {sum(p.numel() for p in raw_model.parameters()):,}")

DATASET = "roneneldan/TinyStories"

class DataLoaderLite:
    def __init__(self, B, T, split):
        self.B = B
        self.T = T
        assert split in {'train', 'val'}
        self.split = split
        if split == 'val':
            # first 2000 val stories , encoded once and kept in memory
            ds = load_dataset(DATASET, split="validation", streaming=True)
            tokens = []
            for i, d in enumerate(ds):
                if i >= 2000:
                    break
                tokens.append(tok.EOT)
                tokens.extend(tok.encode(d["text"]))
            self.tokens = torch.tensor(tokens)
            print(f"loaded {len(self.tokens):,} val tokens")
        self.reset()

    def reset(self):
        if self.split == 'val':
            self.current_position = 0
        else:
            # stream train from hf , nothing big saved to disk
            self.close()
            ds = load_dataset(DATASET, split="train", streaming=True)
            self.ds = ds.shuffle(seed=1337, buffer_size=10_000)
            self.docs = iter(self.ds)
            self.buffer = []

    def next_docs(self, n=256):
        texts = []
        for _ in range(n):
            try:
                texts.append(next(self.docs)["text"])
            except StopIteration: # went through every story , start over
                self.docs.close()
                self.ds = load_dataset(DATASET, split="train", streaming=True)
                self.docs = iter(self.ds)
        return texts

    def state_dict(self):
        return {"ds": self.ds.state_dict(), "buffer": self.buffer}

    def load_state_dict(self, state):
        self.close()
        self.ds.load_state_dict(state["ds"])
        self.docs = iter(self.ds)
        self.buffer = state["buffer"]

    def close(self):
        # close the hf stream ourselves , otherwise python hangs on exit
        if getattr(self, "docs", None) is not None:
            self.docs.close()
            self.docs = None

    def next_batch(self):
        B, T = self.B, self.T
        if self.split == 'val':
            buf = self.tokens[self.current_position : self.current_position+B*T+1]
            self.current_position += B * T
            if self.current_position + (B * T + 1) > len(self.tokens):
                self.current_position = 0
        else:
            while len(self.buffer) < B*T+1:
                for text in self.next_docs():
                    self.buffer.append(tok.EOT)
                    self.buffer.extend(tok.encode(text))
            buf = torch.tensor(self.buffer[:B*T+1])
            self.buffer = self.buffer[B*T:]
        x = (buf[:-1]).view(B, T) # inputs
        y = (buf[1:]).view(B, T) # targets
        return x, y

total_batch_size = 32768 # tokens per step (bytes) , small model so a small batch
B = 64 # micro batch size
T = 256 # sequence length
assert total_batch_size % (B * T) == 0, "make sure total_batch_size is divisible by B * T"
grad_accum_steps = total_batch_size // (B * T)
print(f"total desired batch size: {total_batch_size}")
print(f"=> calculated gradient accumulation steps: {grad_accum_steps}")

train_loader = DataLoaderLite(B=B, T=T, split="train")
val_loader = DataLoaderLite(B=B, T=T, split="val")
atexit.register(train_loader.close) # still closes the stream if training crashes or ctrl+c

log_dir = os.environ.get("LOG_DIR", "log")
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "log.txt")
ckpt_path = os.path.join(log_dir, "latest.pt")

torch.set_float32_matmul_precision('highest') # keep the router in real fp32

# small models like a much higher lr than the 55M one
max_lr = 2e-3
min_lr = max_lr * 0.1
warmup_steps = 100
max_steps = int(os.environ.get("MAX_STEPS", 3000)) # 3000 * 32k = ~98M bytes , ~100 bytes per param
def get_lr(it):
    # 1) linear warmup for warmup_iters steps
    if it < warmup_steps:
        return max_lr * (it+1) / warmup_steps
    # 2) if it > lr_decay_iters, return min learning rate
    if it > max_steps:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)

optimizer = raw_model.configure_optimizers(weight_decay=0.1, attn_weight_decay=0.01, embed_weight_decay=0.005, learning_rate=max_lr, device_type=device_type)

# if theres a checkpoint pick up from it , otherwise start fresh
start_step = 0
if os.path.exists(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    train_loader.load_state_dict(ckpt['loader'])
    torch.set_rng_state(ckpt['rng'])
    start_step = ckpt['step'] + 1
    print(f"resumed from {ckpt_path} at step {start_step}")
else:
    with open(log_file, "w") as f: # fresh run , clear the log
        pass

for step in range(start_step, max_steps):
    t0 = time.time()
    last_step = (step == max_steps - 1)

    # once in a while evaluate our validation loss
    if step % 100 == 0 or last_step:
        model.eval()
        val_loader.reset()
        with torch.no_grad():
            val_loss_accum = 0.0
            val_loss_steps = 20
            for _ in range(val_loss_steps):
                x, y = val_loader.next_batch()
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    logits, loss, aux = model(x, y)
                loss = (loss - aux) / val_loss_steps # only the lm loss
                val_loss_accum += loss.detach()
        print(f"validation loss: {val_loss_accum.item():.4f}")
        with open(log_file, "a") as f:
            f.write(f"{step} val {val_loss_accum.item():.4f}\n")

    # once in a while generate a story start (except step 0 , which is noise)
    if (step > 0 and step % 250 == 0) or last_step:
        model.eval()
        num_return_sequences = 2
        max_length = 160
        tokens = torch.tensor([tok.EOT] + tok.encode("Once upon a time"), dtype=torch.long)
        xgen = tokens.unsqueeze(0).repeat(num_return_sequences, 1).to(device)
        sample_rng = torch.Generator(device=device)
        sample_rng.manual_seed(42)
        while xgen.size(1) < max_length:
            with torch.no_grad():
                logits, _, _ = raw_model(xgen[:, -config.block_size:])
                probs = F.softmax(logits[:, -1, :].float(), dim=-1)
                ix = torch.multinomial(probs, 1, generator=sample_rng)
                xgen = torch.cat((xgen, ix), dim=1)
        for i in range(num_return_sequences):
            print(f"sample {i}: {tok.decode(xgen[i].tolist())!r}")

    # training loop
    model.train()
    optimizer.zero_grad()
    loss_accum = 0.0
    aux_accum = 0.0
    for micro_step in range(grad_accum_steps):
        x, y = train_loader.next_batch()
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            logits, loss, aux = model(x, y)
        loss = loss / grad_accum_steps
        loss_accum += loss.detach()
        aux_accum += aux.detach() / grad_accum_steps
        loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    optimizer.step()
    raw_model.end_global_batch()
    if device_type == "cuda":
        torch.cuda.synchronize()
    elif device_type == "mps":
        torch.mps.synchronize() # so the timing is real
    t1 = time.time()
    dt = t1 - t0
    tokens_per_sec = B * T * grad_accum_steps / dt
    aux_v = aux_accum.item()
    print(f"step {step:5d} | loss: {loss_accum.item() - aux_v:.6f} | aux: {aux_v:.6f} | lr {lr:.4e} | norm: {norm:.4f} | dt: {dt*1000:.2f}ms | tok/sec: {tokens_per_sec:.2f}")
    with open(log_file, "a") as f:
        f.write(f"{step} train {loss_accum.item() - aux_v:.6f}\n")

    # checkpoint (~12MB with the adam state) , tmp file first so a crash cant break the last good one
    if (step > 0 and step % 250 == 0) or last_step:
        checkpoint = {
            'model': raw_model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'loader': train_loader.state_dict(),
            'config': asdict(raw_model.config),
            'step': step,
            'rng': torch.get_rng_state(),
        }
        torch.save(checkpoint, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)
        print(f"saved checkpoint at step {step}")

train_loader.close()
sys.stdout.flush()
os._exit(0)
