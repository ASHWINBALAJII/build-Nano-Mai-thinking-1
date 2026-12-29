import math
from dataclasses import asdict
import torch
import torch.nn.functional as F
from model import MAI, MAIConfig # model lives in model.py so sft / rlhf scripts can import it

#auto detect device
device = "cpu"
if torch.cuda.is_available():
    device = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = "mps"
print(f"using device: {device}")
# pytorch is strict about device vs device_type , mps gets its own autocast (mapping it to cpu turned bf16 off)
device_type = "cuda" if device.startswith("cuda") else device

torch.manual_seed(1337)
if torch.cuda.is_available():
    torch.cuda.manual_seed(1337)


import tiktoken
import time
import os
import sys
import atexit
from datasets import load_dataset

model = MAI(MAIConfig())
model.to(device)
model = torch.compile(model)
raw_model = model._orig_mod # same weights , not compiled , used for sampling
enc = tiktoken.get_encoding("gpt2")


class DataLoaderLite:
    def __init__(self, B, T, split):
        self.B = B
        self.T = T
        assert split in {'train', 'val'}
        self.split = split
        self.enc = tiktoken.get_encoding('gpt2')
        self.eot = self.enc._special_tokens['<|endoftext|>'] # marks where each doc starts
        if split == 'val':
            # val split is small (~9k docs) so tokenize it once and keep it
            # streaming=True so it only pulls the val file and not all 24GB of train
            docs = [d["text"] for d in load_dataset("DKYoon/SlimPajama-6B", split="validation", streaming=True)]
            tokens = []
            for toks in self.enc.encode_ordinary_batch(docs):
                tokens.append(self.eot)
                tokens.extend(toks)
            self.tokens = torch.tensor(tokens)
            print(f"loaded {len(self.tokens)} val tokens")
        self.reset()

    def reset(self):
        if self.split == 'val':
            self.current_position = 0
        else:
            # stream train from hf , nothing saved to disk
            self.close()
            ds = load_dataset("DKYoon/SlimPajama-6B", split="train", streaming=True)
            self.ds = ds.shuffle(seed=1337, buffer_size=10_000)
            self.docs = iter(self.ds)
            self.buffer = []

    def next_docs(self, n=256):
        texts = []
        for _ in range(n):
            try:
                texts.append(next(self.docs)["text"])
            except StopIteration: # went through all 6B tokens , start over
                self.docs.close()
                self.ds = load_dataset("DKYoon/SlimPajama-6B", split="train", streaming=True)
                self.docs = iter(self.ds)
        return texts

    # where we are in the stream , so a resumed run doesnt see the same docs again
    # (the 10k docs sitting in the shuffle buffer get skipped on resume , hf doesnt save them)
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
                for toks in self.enc.encode_ordinary_batch(self.next_docs()):
                    self.buffer.append(self.eot)
                    self.buffer.extend(toks)
            buf = torch.tensor(self.buffer[:B*T+1])
            self.buffer = self.buffer[B*T:]
        x = (buf[:-1]).view(B, T) # inputs
        y = (buf[1:]).view(B, T) # targets
        return x, y
total_batch_size = 524288 # 2**19, ~0.5M, in number of tokens
B = 16 # micro batch size
T = 1024 # sequence length
assert total_batch_size % (B * T) == 0, "make sure total_batch_size is divisible by B * T"
grad_accum_steps = total_batch_size // (B * T)
print(f"total desired batch size: {total_batch_size}")
print(f"=> calculated gradient accumulation steps: {grad_accum_steps}")

train_loader = DataLoaderLite(B=B, T=T, split="train")
val_loader = DataLoaderLite(B=B, T=T, split="val")
atexit.register(train_loader.close) # still closes the stream if training crashes or ctrl+c

# checkpoints and logs go here , on the cloud box point LOG_DIR at the persistent disk
log_dir = os.environ.get("LOG_DIR", "log")
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "log.txt")
ckpt_path = os.path.join(log_dir, "latest.pt")

torch.set_float32_matmul_precision('highest')   # keep the router in real fp32 (lm_head runs in bf16 now)


max_lr = 2e-4
min_lr = max_lr * 0.1    # paper decays only to 0.1x
warmup_steps = 72        # same ~3.7% warmup as karpathy
max_steps = 1907         # 1907 * 0.5M = ~1B tokens , about 20 tokens per param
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
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff starts at 1 and goes to 0
    return min_lr + coeff * (max_lr - min_lr)

#optimize
optimizer = model.configure_optimizers(weight_decay=0.1, attn_weight_decay=0.01, embed_weight_decay=0.005, learning_rate=max_lr, device_type=device_type)

# if theres a checkpoint pick up from it , otherwise start fresh
start_step = 0
if os.path.exists(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    train_loader.load_state_dict(ckpt['loader'])
    torch.set_rng_state(ckpt['rng'])
    if device_type == "cuda" and ckpt['cuda_rng'] is not None:
        torch.cuda.set_rng_state(ckpt['cuda_rng'])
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

    # once in a while generate from the model (except step 0, which is noise)
    # uses raw_model since the compiled one recompiles for every new length
    if (step > 0 and step % 100 == 0) or last_step:
        model.eval()
        num_return_sequences = 4
        max_length = 32
        tokens = enc.encode("Hello, I'm a language model,")
        tokens = torch.tensor(tokens, dtype=torch.long)
        tokens = tokens.unsqueeze(0).repeat(num_return_sequences, 1)
        xgen = tokens.to(device)
        sample_rng = torch.Generator(device=device)
        sample_rng.manual_seed(42)
        while xgen.size(1) < max_length:
            # forward the model to get the logits
            with torch.no_grad():
                logits, _, _ = raw_model(xgen) # (B, T, vocab_size)
                # take the logits at the last position
                logits = logits[:, -1, :] # (B, vocab_size)
                # get the probabilities
                probs = F.softmax(logits, dim=-1)
                # do top-k sampling of 50 (huggingface pipeline default)
                topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)
                # select a token from the top-k probabilities
                ix = torch.multinomial(topk_probs, 1, generator=sample_rng) # (B, 1)
                # gather the corresponding indices
                xcol = torch.gather(topk_indices, -1, ix) # (B, 1)
                # append to the sequence
                xgen = torch.cat((xgen, xcol), dim=1)
        # print the generated text
        for i in range(num_return_sequences):
            tokens = xgen[i, :max_length].tolist()
            decoded = enc.decode(tokens)
            print(f"sample {i}: {decoded}")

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
        # grads add up on each backward , so scale to get the mean instead of the sum
        loss = loss / grad_accum_steps
        loss_accum += loss.detach()
        aux_accum += aux.detach() / grad_accum_steps
        loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    # determine and set the learning rate for this iteration
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    optimizer.step()
    model.end_global_batch()
    if device_type == "cuda":
        torch.cuda.synchronize() # wait for the GPU to finish work
    t1 = time.time()
    dt = t1 - t0 # time difference in seconds
    tokens_processed = train_loader.B * train_loader.T * grad_accum_steps
    tokens_per_sec = tokens_processed / dt
    aux_v = aux_accum.item()
    print(f"step {step:5d} | loss: {loss_accum.item() - aux_v:.6f} | aux: {aux_v:.6f} | lr {lr:.4e} | norm: {norm:.4f} | dt: {dt*1000:.2f}ms | tok/sec: {tokens_per_sec:.2f}")
    with open(log_file, "a") as f:
        f.write(f"{step} train {loss_accum.item() - aux_v:.6f}\n")

    # save everything needed to resume , ~0.7GB with the adam state
    # write to a tmp file first so dying mid save cant break the last good checkpoint
    if (step > 0 and step % 250 == 0) or last_step:
        checkpoint = {
            'model': raw_model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'loader': train_loader.state_dict(),
            'config': asdict(raw_model.config), # plain dict so other scripts can rebuild MAIConfig
            'step': step,
            'rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state() if device_type == "cuda" else None,
        }
        torch.save(checkpoint, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)
        print(f"saved checkpoint at step {step}")

train_loader.close() # done with the data

# force exit so a leftover thread cant keep the cloud box running (and billing)
sys.stdout.flush()
os._exit(0)
