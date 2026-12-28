from torch import topk
import math
import inspect
import torch
from torch import device
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RoPE(nn.Module):

    def __init__(self, head_dim, base, block_size):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(block_size).float()
        freqs = torch.outer(t, inv_freq)                 # (block_size, head_dim/2)
        emb = torch.cat((freqs, freqs), dim=-1)          # (block_size, head_dim)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(self, x):                                # x: (B, nh, T, hs)
        T = x.size(2)
        cos = self.cos[:T][None, None]                   # (1, 1, T, hs)
        sin = self.sin[:T][None, None]
        return x * cos + rotate_half(x) * sin


class GQA(nn.Module):
  def __init__(self, config, is_local):
    super().__init__()
    assert config.n_head % config.n_kv_head == 0
    self.query = nn.Linear(config.n_embd, config.n_head    * config.head_dim, bias=False)
    self.key   = nn.Linear(config.n_embd, config.n_kv_head * config.head_dim, bias=False)
    self.value = nn.Linear(config.n_embd, config.n_kv_head * config.head_dim, bias=False)
    self.c_proj = nn.Linear(config.n_head * config.head_dim, config.n_embd, bias=False)
    self.c_proj.MAI_SCALE_INIT = 1

    self.n_head    = config.n_head
    self.n_kv_head = config.n_kv_head
    self.head_dim  = config.head_dim
    self.n_embd    = config.n_embd
    self.is_local  = is_local

    self.q_norm = nn.RMSNorm(config.head_dim)
    self.k_norm = nn.RMSNorm(config.head_dim)

    # RoPE only on local layers , global layers dont have any
    self.rope = RoPE(config.head_dim, config.rope_base, config.block_size) if is_local else None

    # sliding-window mask (local) or full-causal mask (global)
 
    # only local layers need a mask , global ones just use is_causal
    if is_local:
      causal = torch.tril(torch.ones(config.block_size, config.block_size))
      mask = causal - torch.tril(torch.ones(config.block_size, config.block_size), -config.window_size)
      self.register_buffer("bias", mask.bool().view(1, 1, config.block_size, config.block_size), persistent=False)
    else:
      self.bias = None

  def forward(self, x):
    B, T, C = x.size()
    q = self.query(x)
    k = self.key(x)
    v = self.value(x)

    q = q.view(B, T, self.n_head,    self.head_dim).transpose(1, 2)   # (B, nh,  T, hs)
    k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)   # (B, nkv, T, hs)
    v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)   # (B, nkv, T, hs)

    q = self.q_norm(q)                               # QK-norm before RoPE
    k = self.k_norm(k)

    if self.rope is not None:                        # NoPE on global layers
      q = self.rope(q)
      k = self.rope(k)                               

    if self.is_local:                                # sliding window
      y = F.scaled_dot_product_attention(q, k, v, attn_mask=self.bias[:, :, :T, :T], enable_gqa=True)
    else:                                            # full causal , flash attention
      y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)

    y = y.transpose(1, 2).contiguous().view(B, T, self.n_head * self.head_dim)
    y = self.c_proj(y)
    return y

class MLP(nn.Module):                         # dense FFN 
    def __init__(self, config):
        super().__init__()
        hidden = config.dense_ffn // 2        # FFN = 2*hidden
        self.c_fc   = nn.Linear(config.n_embd, hidden, bias=False)   # up
        self.c_gate = nn.Linear(config.n_embd, hidden, bias=False)   # gate
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=False)   # down
        self.c_proj.MAI_SCALE_INIT = 1
    def forward(self, x):
        return self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x))

class Expert(nn.Module):                       
    def __init__(self, config):
        super().__init__()
        hidden = config.expert_ffn //2     #Expert FFN = 2*hidden
        self.c_fc   = nn.Linear(config.d_latent, hidden, bias=False)
        self.c_gate = nn.Linear(config.d_latent, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, config.d_latent, bias=False)
    def forward(self, x):
        return self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x))


class Router(nn.Module):                      # softmax gating on the ORIGINaL representation
    def __init__(self, config):
        super().__init__()
        self.top_k, self.num_experts = config.top_k, config.num_experts
        self.gate = nn.Linear(config.n_embd, config.num_experts, bias=False)
    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):   # router logits in fp32 like paper
            probs = F.softmax(self.gate(x.float()), dim=-1)
        top_probs, top_idx = torch.topk(probs, self.top_k, dim=-1)
        top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True)   # renormalize chosen gates
        return top_probs, top_idx, probs

class SparseMoE(nn.Module):                   # Latent MoE
    def __init__(self, config):
        super().__init__()
        self.num_experts, self.top_k, self.aux_alpha = config.num_experts, config.top_k, config.aux_alpha
        self.router  = Router(config)
        self.w_down  = nn.Linear(config.n_embd, config.d_latent, bias=False)   # shared squeeze
        self.w_up    = nn.Linear(config.d_latent, config.n_embd, bias=False)   # shared expand
        self.w_up.MAI_SCALE_INIT = 1
        self.experts = nn.ModuleList([Expert(config) for _ in range(config.num_experts)])
        # expert counts summed over the whole global batch (all micro steps)
        self.register_buffer("counts_acc", torch.zeros(config.num_experts), persistent=False)
        self.register_buffer("f_global", torch.zeros(config.num_experts)) # saved in checkpoints
    def end_global_batch(self):                        # call once after each optimizer step
        self.f_global.copy_(self.counts_acc / self.counts_acc.sum().clamp(min=1))
        self.counts_acc.zero_()
    def forward(self, x):
        B, T, C = x.size()
        gates, indices, probs = self.router(x)         # router sees ORIGINAL x ( that is the actual embedding dim)
        latent = self.w_down(x)                        # squeeze becomes (B, T, d_latent)
        fl = latent.view(-1, latent.size(-1))
        fg, fi = gates.view(-1, self.top_k), indices.view(-1, self.top_k)
        N = fi.size(0)
        # every expert runs on every token , unchosen ones get gate 0 so torch.compile doesnt break the graph
        w = torch.zeros(N, self.num_experts, device=x.device, dtype=torch.float32).scatter(1, fi, fg.float())
        out = torch.zeros_like(fl, dtype=torch.float32)  # combine in fp32
        for i, expert in enumerate(self.experts):
            out = out + expert(fl).float() * w[:, i:i+1]
        out = self.w_up(out.view(B, T, -1))            # expand -> (B, T, n_embd)
        # GShard global-batch load-balance loss
        counts = torch.zeros(self.num_experts, device=x.device)
        counts.scatter_add_(0, fi.view(-1), torch.ones(fi.numel(), device=x.device))
        if self.training:
            self.counts_acc += counts
        # f from the last full global batch (current batch isnt done yet) , first step uses this micro batch
        f_i = torch.where(self.f_global.sum() > 0, self.f_global, counts / (N * self.top_k))
        P_i = probs.view(-1, self.num_experts).mean(0)
        aux = self.num_experts * (f_i * P_i).sum()
        return out, self.aux_alpha * aux

class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.ln_1 = nn.RMSNorm(config.n_embd)
        is_local = (layer_idx + 1) % config.global_every != 0
        self.attn = GQA(config, is_local)
        self.ln_1_post = nn.RMSNorm(config.n_embd)
        self.ln_1_post.MAI_ZERO_INIT = 1              
        self.ln_2 = nn.RMSNorm(config.n_embd)
        self.use_moe = (layer_idx != 0) and (layer_idx % 2 == 1)
        self.ffn = SparseMoE(config) if self.use_moe else MLP(config)
        self.ln_2_post = nn.RMSNorm(config.n_embd)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x):
        x = x + self.drop(self.ln_1_post(self.attn(self.ln_1(x))))
        if self.use_moe:
            f, aux = self.ffn(self.ln_2(x))
        else:
            f, aux = self.ffn(self.ln_2(x)), torch.zeros((), device=x.device)
        x = x + self.drop(self.ln_2_post(f))
        return x, aux








@dataclass
class MAIConfig:
    
    n_layer:     int = 12          # L — must be a multiple of 6

    block_size:  int = 1024
    vocab_size:  int = 50304       # gpt2 tiktoken padded to a nice number (paper 200019)


    head_dim:    int = 128
    n_kv_head:   int = 2           # paper: 8
    num_experts: int = 8           # paper: 512
    top_k:       int = 2           # paper: 8
    window_size: int = 512
    rope_base:   int = 10000
    global_every: int = 6          # every 6th layer is global
    aux_alpha: float = 0.01
    dropout: float = 0.15

    # width not tied to L anymore , set 0 to get the paper formula back
    n_embd:      int = 512
    n_head:      int = 4
    #derived from n_embd (filled automatically) 
    dense_ffn:   int = 0
    d_latent:    int = 0
    expert_ffn:  int = 0

    def __post_init__(self):
        assert self.n_layer % 6 == 0, "L must be a multiple of 6 (last layer must be global)"
        if self.n_embd == 0:
            self.n_embd = self.n_layer * 256 // 3     # D = L * 256/3
        if self.n_head == 0:
            self.n_head = 8 * round(self.n_layer/8)   # round L up to nearest 8
        D = self.n_embd
        self.dense_ffn  = 2 * D                  # dense FFN expands 2x  (module does //2)
        self.d_latent   = D // 2                 # Latent MoE: 2x compression
        self.expert_ffn = (3 * self.d_latent)  # experts expand 3x

class MAI(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte  = nn.Embedding(config.vocab_size, config.n_embd)
        self.h    = nn.ModuleList([Block(config, i) for i in range(config.n_layer)])
        self.ln_f = nn.RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.wte.weight = self.lm_head.weight          # weight tying 
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, 'MAI_SCALE_INIT'):
                std *= (2 * self.config.n_layer) ** -0.5    # 2 residual writes per layer
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.RMSNorm):
            if hasattr(module, 'MAI_ZERO_INIT'):
                torch.nn.init.zeros_(module.weight)          # attention output → 0 at init
            else:
                torch.nn.init.ones_(module.weight)    
    def forward(self,idx,targets=None):
        B,T=idx.size()
        tok_emb=self.wte(idx)
        total_aux=torch.zeros((),device=idx.device)
        x=tok_emb
        for block in self.h:
            x,aux=block(x)
            total_aux=total_aux+aux
        x=self.ln_f(x)
        with torch.autocast(device_type=x.device.type, enabled=False):   # final logits in fp32
            logits=self.lm_head(x.float())
        total_loss=None
        if targets is not None:
            lm_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            total_loss=lm_loss+total_aux  # add aux loss
        return logits,total_loss,total_aux   # returning aux to print it separately

    def end_global_batch(self):
        for block in self.h:
            if block.use_moe:
                block.ffn.end_global_batch()

    def configure_optimizers(self, weight_decay, attn_weight_decay, embed_weight_decay, learning_rate, device_type):
        # start with all of the candidate parameters (that require grad)
        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # wd 0.1 for weights , 0.01 for attention , 0.005 for embedding , norms dont decay
        embed_params   = [p for n, p in param_dict.items() if n == 'wte.weight']
        attn_params    = [p for n, p in param_dict.items() if p.dim() >= 2 and '.attn.' in n]
        decay_params   = [p for n, p in param_dict.items() if p.dim() >= 2 and '.attn.' not in n and n != 'wte.weight']
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params,   'weight_decay': weight_decay},
            {'params': attn_params,    'weight_decay': attn_weight_decay},
            {'params': embed_params,   'weight_decay': embed_weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        for name, g in zip(["decayed", "attention", "embedding", "non-decayed"], optim_groups):
            print(f"num {name} parameter tensors: {len(g['params'])}, with {sum(p.numel() for p in g['params']):,} parameters (wd {g['weight_decay']})")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        print(f"using fused AdamW: {use_fused}")
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=(0.95, 0.925), eps=1e-8, fused=use_fused)
        return optimizer

    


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

torch.set_float32_matmul_precision('highest')   # keep router and lm_head in real fp32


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
            'config': raw_model.config,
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
