"""
tinyserve for MAI , a small vllm style inference engine in one file
same layout as priyam mazumdar's tinyserve 1.0 , rewritten for our model:
paged kv cache with prefix caching , continuous batching with chunked prefill ,
flash attention (or a plain torch reference) , cuda graphs for decode and an
openai style http server

what changes for MAI vs his qwen/llama:
  - local layers only look back 512 tokens (sliding window) , global layers see everything
  - rope only on local layers , global layers are NoPE
  - qk-norm , post norms after attention and ffn , tied embeddings
  - odd layers are latent moe (top-2 of 8 experts)
  - gpt2 tiktoken tokenizer , weights come from our own .pt checkpoints
  - runs on mac (mps / cpu) too with the torch attention , cuda gets flash attn + graphs

nano_rl version (1M param MAI): byte level tokenizer , 256 context , and the bits rl needs:
  - per token logprobs + prompt / completion token ids in the response
  - a policy version , bumped every time new weights are loaded
  - pause / resume / update_weights so the trainer can swap weights between rollout phases
"""
import argparse
import asyncio
import gc
import json
import os
import queue
import random
import threading
import time
import traceback
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import MAIConfig
import tokenizer as tok


class ByteEnc:
    # same interface as the tiktoken encoder so the rest of tinyserve doesnt change
    eot_token = tok.EOT
    n_vocab = tok.VOCAB_SIZE
    def encode_ordinary(self, text):
        return tok.encode(text)
    def decode(self, ids):
        return tok.decode(ids)

try:
    from flash_attn import flash_attn_varlen_func
    FLASH_ATTN_AVAILABLE = True
except ImportError:
    FLASH_ATTN_AVAILABLE = False


@dataclass
class Config:
    model: str                          # our checkpoint , log/latest.pt or sft_model.pt or ppo_model.pt
    dtype: torch.dtype = torch.bfloat16 # bf16 inference
    max_model_len: int = 256            # prompt + output , the 1M model was trained on 256
    attention_backend: str = "flash_attn" # "flash_attn" (fast , cuda only) | "torch" (reference)

    # tokens per kv page , 0 = pick for the backend. flash attn needs multiples of 256 ,
    # the torch reference can use anything
    block_size: int = 0
    max_num_seqs: int = 128             # max requests in one batch
    max_num_batched_tokens: int = 2048  # token budget per step (prefill chunks + decodes)
    gpu_memory_utilization: float = 0.85
    num_kv_blocks: int = 0              # 0 = size it from free gpu memory , on mac/cpu we just pick a number
    enable_prefix_caching: bool = True
    use_cuda_graphs: bool = True
    device: str = ""                    # "" = cuda if there is one , else mps , else cpu
    seed: int = 0

    def __post_init__(self):
        if not self.device:
            self.device = "cuda" if torch.cuda.is_available() else \
                          "mps" if torch.backends.mps.is_available() else "cpu"
        if self.device != "cuda":
            # flash attn and cuda graphs are cuda only
            self.attention_backend = "torch"
            self.use_cuda_graphs = False
            self.num_kv_blocks = self.num_kv_blocks or 512
        if self.attention_backend == "flash_attn" and not FLASH_ATTN_AVAILABLE:
            print("[tinyserve] flash_attn not installed , using the torch attention")
            self.attention_backend = "torch"
        if self.block_size == 0:
            self.block_size = 256 if self.attention_backend == "flash_attn" else 16
        # the torch reference loops in python per request , cant be captured in a graph
        if self.attention_backend == "torch":
            self.use_cuda_graphs = False

@dataclass
class SamplingParams:
    temperature: float = 1.0 # 0 = greedy
    top_p: float = 1.0
    top_k: int = -1          # -1 = off
    max_tokens: int = 64
    ignore_eos: bool = False # normally we stop at eot

    # for testing , force these tokens and keep the logprobs so we can compare against MAI.forward
    forced_token_ids: list[int] | None = None
    return_logprobs: bool = False

class Request:
    """
    what the scheduler knows about one request
    num_computed_tokens = how many of token_ids already have k/v in the cache
    eg a 1000 token prompt with a 512 budget runs 512 then 488 (chunked prefill) ,
    then one token per step while generating
    """
    def __init__(self, request_id: str, prompt_ids: list[int], params: SamplingParams):
        self.request_id = request_id
        self.prompt_len = len(prompt_ids)
        self.token_ids = list(prompt_ids) # prompt + generated so far
        self.params = params
        self.num_computed_tokens = 0
        self.block_ids: list[int] = []    # this request's page table
        self.block_hashes: list[int] = [] # one hash per full block , for prefix reuse
        self.num_cached_tokens = 0        # prefix cache hits when it was admitted
        self.logprobs: list[torch.Tensor] = []
        self.token_logprobs: list[float] = [] # logprob of each sampled token , what rl calls old logprobs
        self.policy_version_start = 0
        self.finished = False
        self.finish_reason: str | None = None

    @property
    def num_tokens(self):
        return len(self.token_ids)

    @property
    def output_ids(self):
        return self.token_ids[self.prompt_len:]

class KVCacheManager:
    """
    decides which physical kv pages each request owns , only ids , never touches gpu memory

    a request sees its cache as logical blocks , the pages can be anywhere. with block_size 4:
        tokens [A B C D E F G H I] -> logical blocks [A B C D] [E F G H] [I]
        req.block_ids = [17, 42, 81]
    token i lives at slot = block_ids[i // bs] * bs + i % bs   (eg F: 42*4 + 1 = 169)

    prefix caching: a full block is named by hash(parent_hash, its tokens) , the parent
    matters because the same tokens after a different prefix have different k/v.
    two requests with the same system prompt share those pages. when a request ends its
    hashed pages go on an lru free list but stay findable , so a later request can take
    them back for free , until the page is needed for something new and gets evicted
    """
    def __init__(self, num_blocks: int, block_size: int, enable_caching: bool):
        self.block_size = block_size
        self.enable_caching = enable_caching
        self.ref_cnt = [0] * num_blocks                          # how many requests use each page
        self.block_hash: list[int | None] = [None] * num_blocks  # which prefix a page holds
        # lru free list (ordered dict = O(1) pop front and remove from the middle)
        # page 0 is the null page for padding , never handed out
        self.free: OrderedDict[int, None] = OrderedDict((i, None) for i in range(1, num_blocks))
        self.hash_to_block: dict[int, int] = {}

    @property
    def num_free(self):
        return len(self.free)

    def _update_hashes(self, req: Request):
        # one hash per full block: hash_i = hash(hash_{i-1}, tokens of block i)
        bs = self.block_size
        while len(req.block_hashes) < req.num_tokens // bs:
            i = len(req.block_hashes)
            parent = req.block_hashes[-1] if req.block_hashes else None
            req.block_hashes.append(hash((parent, tuple(req.token_ids[i * bs:(i + 1) * bs]))))

    def find_cached_prefix(self, req: Request):
        # longest run of cached blocks from the start , stop at the first miss
        if not self.enable_caching:
            return []
        self._update_hashes(req)
        # leave at least one token to run , the cache has k/v but not the logits we need to sample
        max_blocks = (req.num_tokens - 1) // self.block_size
        hits = []
        for h in req.block_hashes[:max_blocks]:
            b = self.hash_to_block.get(h)
            if b is None:
                break
            hits.append(b)
        return hits

    def allocate(self, req: Request, num_new_tokens: int, cached: list[int] = ()):
        # grow the page table so it covers every token after this step , False if no room
        total = req.num_computed_tokens + len(cached) * self.block_size + num_new_tokens
        need = -(-total // self.block_size) - len(req.block_ids) - len(cached)
        # cached pages nobody is using are still on the free list , taking them uses up free slots too
        reclaim = sum(1 for b in cached if self.ref_cnt[b] == 0)
        if need + reclaim > self.num_free:
            return False

        for b in cached:
            if self.ref_cnt[b] == 0:
                del self.free[b]
            self.ref_cnt[b] += 1
            req.block_ids.append(b)

        for _ in range(max(need, 0)):
            b, _ = self.free.popitem(last=False) # least recently used page
            # evicting it , so forget whatever prefix it used to hold
            if self.block_hash[b] is not None:
                self.hash_to_block.pop(self.block_hash[b], None)
                self.block_hash[b] = None
            self.ref_cnt[b] = 1
            req.block_ids.append(b)

        self._register_full_blocks(req, total)
        return True

    def _register_full_blocks(self, req: Request, num_tokens: int):
        # any block that is now full of known tokens goes into the prefix cache
        if not self.enable_caching:
            return
        self._update_hashes(req)
        for i in range(min(num_tokens, req.num_tokens) // self.block_size):
            b, h = req.block_ids[i], req.block_hashes[i]
            if self.block_hash[b] is None:
                self.block_hash[b] = h
                self.hash_to_block.setdefault(h, b)

    def reset_prefix_cache(self):
        # new weights = every cached page is stale , forget them all (only call with nothing running)
        assert all(c == 0 for c in self.ref_cnt[1:]), "pages still in use"
        self.block_hash = [None] * len(self.block_hash)
        self.hash_to_block.clear()

    def free_request(self, req: Request):
        # give the pages back , tail first so the shared prefix pages stay around longest
        for b in reversed(req.block_ids):
            self.ref_cnt[b] -= 1
            if self.ref_cnt[b] == 0:
                self.free[b] = None
        req.block_ids = []

@dataclass
class ScheduledRequest:
    req: Request
    num_computed: int # k/v already there before this forward
    num_new: int      # tokens this forward runs

    @property
    def completes_prompt(self):
        # True = this step reaches the end of the sequence so the sampled token is real
        # False = chunked prefill stopped mid prompt , the sample is junk and gets thrown away
        return self.num_computed + self.num_new >= self.req.num_tokens

class Scheduler:
    """
    called once per step , picks who runs and how many tokens each
    1. running requests first so decodes never starve. if the kv cache is full we
       preempt the newest one (free its pages , back to waiting , recomputed later ,
       prefix caching usually makes that cheap)
    2. then admit waiting requests while there is budget , a free seq slot and kv room.
       long prompts get chunked to fit the budget
    """
    def __init__(self, cfg: Config, kv: KVCacheManager):
        self.cfg = cfg
        self.kv = kv
        self.waiting: deque[Request] = deque() # not admitted yet (or preempted)
        self.running: list[Request] = []       # holding kv pages , oldest first

    def add(self, req: Request):
        self.waiting.append(req)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> list[ScheduledRequest]:
        # one budget shared by prefill chunks and decodes , a long prompt can only stall decodes for one step
        budget = self.cfg.max_num_batched_tokens
        plan: dict[str, int] = {}
        preempted = False

        # 1. running requests
        i = 0
        while i < len(self.running) and budget > 0:
            req = self.running[i]
            n = min(req.num_tokens - req.num_computed_tokens, budget) # 1 when decoding , else the rest of the prompt
            # no room , evict the newest request and try again (never evict an older one for a younger one)
            while not self.kv.allocate(req, n):
                victim = self.running.pop()
                self.kv.free_request(victim)
                victim.num_computed_tokens = 0       # its k/v is gone , recompute prompt + output later
                self.waiting.appendleft(victim)      # retries before brand new requests
                budget += plan.pop(victim.request_id, 0)
                preempted = True
                if victim is req:                    # nobody younger left , it evicted itself
                    break
            if req not in self.running:
                break
            plan[req.request_id] = n
            budget -= n
            i += 1

        # 2. waiting requests , skipped if we just had to preempt (cache is tight)
        while (not preempted and self.waiting and budget > 0
               and len(self.running) < self.cfg.max_num_seqs):
            req = self.waiting[0]
            cached = self.kv.find_cached_prefix(req)
            n = min(req.num_tokens - len(cached) * self.cfg.block_size, budget)
            if not self.kv.allocate(req, n, cached):
                break # fifo , the head of the queue blocks the rest
            self.waiting.popleft()
            req.num_computed_tokens = len(cached) * self.cfg.block_size
            req.num_cached_tokens = max(req.num_cached_tokens, req.num_computed_tokens)
            self.running.append(req)
            plan[req.request_id] = n
            budget -= n

        # 3. the batch , in running order
        batch = []
        for req in self.running:
            if req.request_id in plan:
                batch.append(ScheduledRequest(req, req.num_computed_tokens, plan[req.request_id]))
                req.num_computed_tokens += plan[req.request_id] # moved forward before the model runs
        return batch

    def finish(self, req: Request, reason: str) -> None:
        req.finished, req.finish_reason = True, reason
        if req in self.running:
            self.running.remove(req)
        elif req in self.waiting:
            self.waiting.remove(req)
        self.kv.free_request(req)

@dataclass
class AttnMetadata:
    """
    one step's batch description , shared by every attention layer
    q is packed [T, H, D] with no batch dim , these say how it splits into requests ,
    where each new token's k/v gets written and how to read each request's pages

    per request: q_len = tokens run this step , kv_len = keys after the write (computed + q_len)
    eg 4 cached + 2 new at positions 4,5 -> q_len 2 , kv_len 6
    """
    slot_mapping: torch.Tensor     # [T] flat cache slot for each new token (page * bs + offset)
    query_start_loc: torch.Tensor  # [B+1] request i owns q[qsl[i]:qsl[i+1]] , eg 3 + 1 + 4 -> [0, 3, 4, 8]
    cu_seqlens_k: torch.Tensor     # [B+1] prefix sums of kv_len (k stays paged , this is just lengths)
    block_table: torch.Tensor      # [B, max_blocks] page table rows , padded with the null page 0
    num_seqs: int
    max_query_len: int
    max_seq_len: int
    query_start_loc_cpu: list[int] # host copies so the torch path doesnt sync the gpu per request
    seq_lens_cpu: list[int]        # kv_len per request

def torch_ref_attention(q, k_cache, v_cache, meta, scale, window=0):
    """
    paged attention , slow but easy to read
    q: [T, H, D] , k/v_cache: [n_pages, bs, Hkv, D] , window: 0 = global (full causal) ,
    else local layers only see the last `window` keys (sliding window , 512 for MAI)
    per request: gather its pages into a dense prefix , build the mask , call sdpa
    """
    out = torch.empty_like(q)
    H, Hkv, bs = q.shape[1], k_cache.shape[2], k_cache.shape[1]
    qsl, seq_lens = meta.query_start_loc_cpu, meta.seq_lens_cpu
    for i in range(meta.num_seqs):
        s, e, kv_len = qsl[i], qsl[i + 1], seq_lens[i]
        q_len = e - s
        blocks = meta.block_table[i, : -(-kv_len // bs)].long() # live pages only
        k = k_cache[blocks].flatten(0, 1)[:kv_len]              # [kv_len, Hkv, D]
        v = v_cache[blocks].flatten(0, 1)[:kv_len]
        # gqa , each kv head is shared by H/Hkv query heads
        k = k.transpose(0, 1).repeat_interleave(H // Hkv, 0)
        v = v.transpose(0, 1).repeat_interleave(H // Hkv, 0)
        # this step's queries are the last q_len positions , not 0..q_len-1
        #   full prefill: square causal , chunked prefill: bottom strip , decode: one row
        # keys    0  1  2  3  4  5
        # q@4     T  T  T  T  T  x
        # q@5     T  T  T  T  T  T
        q_pos = torch.arange(kv_len - q_len, kv_len, device=q.device)
        k_pos = torch.arange(kv_len, device=q.device)
        mask = k_pos[None, :] <= q_pos[:, None]
        if window:
            mask &= (q_pos[:, None] - k_pos[None, :]) < window # sliding window , same as the training mask
        o = F.scaled_dot_product_attention(q[s:e].transpose(0, 1), k, v, attn_mask=mask, scale=scale)
        out[s:e] = o.transpose(0, 1)
    return out

def flash_attention(q, k_cache, v_cache, meta, scale, window=0):
    # same thing with flash attn reading the page table in the kernel
    # window_size=(left, right) , key j is seen by query i if i - left <= j <= i , so left = window - 1
    return flash_attn_varlen_func(
        q, k_cache, v_cache,
        cu_seqlens_q=meta.query_start_loc, cu_seqlens_k=meta.cu_seqlens_k,
        max_seqlen_q=meta.max_query_len, max_seqlen_k=meta.max_seq_len,
        softmax_scale=scale, causal=True, block_table=meta.block_table,
        window_size=(window - 1, 0) if window else (-1, -1),
    )

# globals so every attention layer reads the same step's metadata
ATTENTION_BACKENDS = {"flash_attn": flash_attention, "torch": torch_ref_attention}
ATTN_META: AttnMetadata | None = None
ATTN_FN = torch_ref_attention
MOE_DENSE = False # True while capturing cuda graphs , every expert runs (fixed shapes)

### MAI REWRITTEN FOR PACKED + PAGED INPUTS ###
# same parameter names as model.py so checkpoints load straight in
# x is [T, C] , all requests of the step packed together , no batch dim , no padding

def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)

class GQA(nn.Module):
    def __init__(self, config, is_local):
        super().__init__()
        self.query = nn.Linear(config.n_embd, config.n_head * config.head_dim, bias=False)
        self.key = nn.Linear(config.n_embd, config.n_kv_head * config.head_dim, bias=False)
        self.value = nn.Linear(config.n_embd, config.n_kv_head * config.head_dim, bias=False)
        self.c_proj = nn.Linear(config.n_head * config.head_dim, config.n_embd, bias=False)
        self.q_norm = nn.RMSNorm(config.head_dim)
        self.k_norm = nn.RMSNorm(config.head_dim)
        self.H, self.Hkv, self.D = config.n_head, config.n_kv_head, config.head_dim
        self.is_local = is_local
        self.window = config.window_size if is_local else 0 # global layers see everything
        self.kv_cache: torch.Tensor | None = None # [2, num_blocks, block_size, Hkv, D]

    def forward(self, x, cos, sin):
        T = x.shape[0]
        q = self.q_norm(self.query(x).view(T, self.H, self.D))  # qk-norm before rope
        k = self.k_norm(self.key(x).view(T, self.Hkv, self.D))
        v = self.value(x).view(T, self.Hkv, self.D)
        if self.is_local:                                        # rope on local layers , NoPE on global
            q = (q * cos + rotate_half(q) * sin).to(x.dtype)
            k = (k * cos + rotate_half(k) * sin).to(x.dtype)

        meta = ATTN_META
        if meta is None: # memory profiling run , shapes only
            return self.c_proj(q.reshape(T, -1) * 0)

        # write this step's k/v into the pages first , then attend over the whole context
        # cache.view(-1, Hkv, D)[slot] == cache[page, offset]
        k_cache, v_cache = self.kv_cache[0], self.kv_cache[1]
        n = meta.slot_mapping.shape[0]
        k_cache.view(-1, self.Hkv, self.D).index_copy_(0, meta.slot_mapping, k[:n])
        v_cache.view(-1, self.Hkv, self.D).index_copy_(0, meta.slot_mapping, v[:n])
        out = ATTN_FN(q[:n], k_cache, v_cache, meta, self.D ** -0.5, self.window)
        return self.c_proj(out.reshape(n, -1))

class MLP(nn.Module): # dense swiglu , layer 0
    def __init__(self, config):
        super().__init__()
        hidden = config.dense_ffn // 2
        self.c_fc = nn.Linear(config.n_embd, hidden, bias=False)
        self.c_gate = nn.Linear(config.n_embd, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x))

class Expert(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.expert_ffn // 2
        self.c_fc = nn.Linear(config.d_latent, hidden, bias=False)
        self.c_gate = nn.Linear(config.d_latent, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, config.d_latent, bias=False)

    def forward(self, x):
        return self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x))

class Router(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = nn.Linear(config.n_embd, config.num_experts, bias=False)

class SparseMoE(nn.Module):
    """
    latent moe , same math as training but no aux loss
    training ran every expert on every token (gate 0 for unchosen) so torch.compile had fixed shapes ,
    here each expert only runs on the tokens that picked it , except during cuda graph capture
    where shapes have to be fixed so we fall back to running them all
    """
    def __init__(self, config):
        super().__init__()
        self.top_k = config.top_k
        self.router = Router(config)
        self.w_down = nn.Linear(config.n_embd, config.d_latent, bias=False) # shared squeeze
        self.w_up = nn.Linear(config.d_latent, config.n_embd, bias=False)   # shared expand
        self.experts = nn.ModuleList([Expert(config) for _ in range(config.num_experts)])

    def forward(self, x):
        probs = F.softmax(self.router.gate(x.float()), dim=-1)       # router in fp32 , on the full size x
        gates, idx = torch.topk(probs, self.top_k, dim=-1)
        gates = gates / gates.sum(dim=-1, keepdim=True)
        latent = self.w_down(x)
        out = torch.zeros(latent.shape, device=x.device, dtype=torch.float32) # combine in fp32
        if MOE_DENSE:
            w = torch.zeros_like(probs).scatter(1, idx, gates)
            for e, expert in enumerate(self.experts):
                out = out + expert(latent).float() * w[:, e:e+1]
        else:
            for e, expert in enumerate(self.experts):
                tok, slot = (idx == e).nonzero(as_tuple=True)   # which tokens picked expert e
                if tok.numel():
                    out.index_add_(0, tok, expert(latent[tok]).float() * gates[tok, slot, None])
        return self.w_up(out.to(x.dtype))

class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.ln_1 = nn.RMSNorm(config.n_embd)
        self.attn = GQA(config, is_local=(layer_idx + 1) % config.global_every != 0)
        self.ln_1_post = nn.RMSNorm(config.n_embd)
        self.ln_2 = nn.RMSNorm(config.n_embd)
        self.use_moe = (layer_idx != 0) and (layer_idx % 2 == 1)
        self.ffn = SparseMoE(config) if self.use_moe else MLP(config)
        self.ln_2_post = nn.RMSNorm(config.n_embd)

    def forward(self, x, cos, sin):
        x = x + self.ln_1_post(self.attn(self.ln_1(x), cos, sin)) # post norms , no dropout at inference
        return x + self.ln_2_post(self.ffn(self.ln_2(x)))

class Model(nn.Module):
    def __init__(self, config: MAIConfig, max_position: int):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.h = nn.ModuleList([Block(config, i) for i in range(config.n_layer)])
        self.ln_f = nn.RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.wte.weight = self.lm_head.weight # tied
        # rope table by absolute position , same as training (cat(freqs, freqs) + rotate_half)
        # built on cpu in float64 (mps has no float64) then moved over
        D, dev = config.head_dim, self.wte.weight.device
        inv_freq = 1.0 / (config.rope_base ** (torch.arange(0, D, 2, dtype=torch.float64, device="cpu") / D))
        freqs = torch.outer(torch.arange(max_position, dtype=torch.float64, device="cpu"), inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos().float().to(dev), persistent=False)
        self.register_buffer("sin", emb.sin().float().to(dev), persistent=False)
        self.lm_head_fp32 = None # filled after loading , fp32 logits for sampling (only the last row per request , cheap)

    def forward(self, input_ids, positions):
        cos, sin = self.cos[positions][:, None, :], self.sin[positions][:, None, :] # [T, 1, D]
        x = self.wte(input_ids)
        for block in self.h:
            x = block(x, cos, sin)
        return self.ln_f(x)

    def logits(self, hidden):
        return F.linear(hidden.float(), self.lm_head_fp32)

def load_model(path: str, dtype, max_position: int, device: str):
    # our checkpoints are {'model': state_dict, 'config': dict} (latest.pt , sft_model.pt , ppo_model.pt)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    config = MAIConfig(**ckpt['config'])
    assert max_position <= config.block_size, f"max_model_len {max_position} > trained block_size {config.block_size}"
    sd = ckpt['model']
    if any(k.startswith('llm.') for k in sd): # rlhf wrappers , keep just the language model
        sd = {k[4:]: v for k, v in sd.items() if k.startswith('llm.')}
    sd = {k: v for k, v in sd.items() if not k.endswith('f_global')} # moe balance stats , training only
    torch.set_default_dtype(dtype)
    with torch.device(device):
        model = Model(config, max_position)
    torch.set_default_dtype(torch.float32)
    model.load_state_dict(sd, strict=True)
    model.lm_head_fp32 = model.lm_head.weight.detach().float()
    return model.eval()

### SAMPLER ###
def sample(logits, params: list[SamplingParams]):
    """
    one batched call for mixed settings
    logits: [B, V] , one row per request that gets a real sample this step
    """
    greedy = logits.argmax(-1)
    if all(p.temperature == 0 for p in params):
        return greedy.tolist()
    dev = logits.device
    # temp 0 rows use 1.0 here and get swapped for greedy at the end
    temp = torch.tensor([p.temperature or 1.0 for p in params], device=dev)
    logits = logits / temp[:, None]
    V = logits.shape[-1]
    top_k = torch.tensor([p.top_k if p.top_k > 0 else V for p in params], device=dev)
    top_p = torch.tensor([p.top_p for p in params], device=dev)
    # sort high to low , drop anything past top_k or once the cumulative prob passed top_p
    sorted_logits, sorted_idx = logits.sort(-1, descending=True)
    ranks = torch.arange(V, device=dev)[None, :]
    probs = sorted_logits.softmax(-1)
    drop = (ranks >= top_k[:, None]) | (probs.cumsum(-1) - probs > top_p[:, None])
    sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
    probs = torch.empty_like(logits).scatter_(-1, sorted_idx, sorted_logits).softmax(-1)
    # gumbel max: argmax(log p + gumbel) is a sample from p , no multinomial needed
    gumbel = -torch.empty_like(probs).exponential_().log()
    sampled = (probs.log() + gumbel).argmax(-1)
    is_greedy = torch.tensor([p.temperature == 0 for p in params], device=dev)
    return torch.where(is_greedy, greedy, sampled).tolist()

### MAIN RUNNER ###
class ModelRunner:
    """
    turns the scheduler's plan into tensors and runs the model
    eg block_size 16 , A decoding at position 37 with pages [7, 3, 12] , B a new 5 token prompt on page [5]:
        input_ids       [a37, b0, b1, b2, b3, b4]   one flat batch , no padding
        positions       [37, 0, 1, 2, 3, 4]
        query_start_loc [0, 1, 6]
        seq_lens        [38, 5]
        block_table     [[7, 3, 12], [5, 0, 0]]
        slot_mapping    [197, 80, 81, 82, 83, 84]   12*16 + 37%16 = 197
        logit rows      [0, 5]                      last token of each request

    cuda graphs: a decode step of a small model is hundreds of tiny kernels and launching them
    from python costs more than running them. we record the decode forward once per batch size
    and replay it with one call. graphs bake in memory addresses so every input lives in a
    persistent buffer we overwrite each step , batches get padded up to the captured size
    (padding rows point at the null page 0). only decode is captured , prefill runs eager
    """
    def __init__(self, cfg: Config):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.device = cfg.device
        self.model = load_model(cfg.model, cfg.dtype, cfg.max_model_len, cfg.device)
        mc = self.model.config
        self.Hkv, self.D, self.num_layers = mc.n_kv_head, mc.head_dim, mc.n_layer

        global ATTN_FN
        ATTN_FN = ATTENTION_BACKENDS[cfg.attention_backend]

        self.max_blocks_per_seq = -(-cfg.max_model_len // cfg.block_size)
        # persistent buffers , fixed addresses for the cuda graphs
        N, S = cfg.max_num_batched_tokens, cfg.max_num_seqs
        z = lambda *shape, dt=torch.int32: torch.zeros(*shape, dtype=dt, device=self.device)
        self.input_ids, self.positions = z(N, dt=torch.int64), z(N, dt=torch.int64)
        self.slot_mapping = z(N, dt=torch.int64)
        self.query_start_loc, self.cu_seqlens_k = z(S + 1), z(S + 1)
        self.block_table = z(S, self.max_blocks_per_seq)
        self.graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}

    @torch.inference_mode()
    def allocate_kv_cache(self):
        """
        on cuda: run the biggest batch with no cache , measure peak memory and give whatever
        is left (up to gpu_memory_utilization) to the kv cache. on mac/cpu: num_kv_blocks
        """
        global ATTN_META
        ATTN_META = None
        # bytes for one page across every layer: k and v * layers * tokens/page * kv heads * head dim * bytes
        bytes_per_block = 2 * self.num_layers * self.cfg.block_size * self.Hkv * self.D * self.cfg.dtype.itemsize
        if self.cfg.num_kv_blocks:
            num_blocks = self.cfg.num_kv_blocks
        else:
            torch.cuda.reset_peak_memory_stats()
            n = self.cfg.max_num_batched_tokens
            h = self.model(self.input_ids[:n], self.positions[:n])
            self.model.logits(h[: self.cfg.max_num_seqs]).softmax(-1)
            del h
            peak = torch.cuda.max_memory_allocated()
            free, total = torch.cuda.mem_get_info()
            other = total - free - torch.cuda.memory_reserved() # memory other processes hold
            budget = total * self.cfg.gpu_memory_utilization - other - peak
            # never more than every seq slot filled to max_model_len , plus the null page
            num_blocks = min(int(budget // bytes_per_block),
                             self.cfg.max_num_seqs * self.max_blocks_per_seq + 1)
        assert (num_blocks - 1) * self.cfg.block_size >= self.cfg.max_model_len, \
            "not enough kv cache for even one max_model_len sequence"
        # one tensor per layer [k|v, page, offset, kv head, dim] , same page ids in every layer
        for block in self.model.h:
            block.attn.kv_cache = torch.zeros(2, num_blocks, self.cfg.block_size, self.Hkv, self.D,
                                              dtype=self.cfg.dtype, device=self.device)
        print(f"[tinyserve] KV cache: {num_blocks} blocks x {self.cfg.block_size} tokens = "
              f"{num_blocks * self.cfg.block_size:,} tokens ({num_blocks * bytes_per_block / 2**30:.2f} GB)")
        return num_blocks

    def _prepare(self, batch: list[ScheduledRequest], pad_to: int = 0, for_graph: bool = False):
        """
        packs this step into the persistent buffers , addresses never change so graphs can replay
        pad_to > len(batch): decode graphs are captured at fixed sizes , so a smaller live batch
        gets dummy 1 token rows (token 0 , position 0 , slot 0 = null page) that are never sampled
        prefill / mixed batches go eager with pad_to=0
        """
        bs = self.cfg.block_size
        ids, pos, slots, logit_rows = [], [], [], []
        qsl, seq_lens = [0], []
        bt = np.zeros((max(len(batch), pad_to), self.max_blocks_per_seq), dtype=np.int32)
        for i, s in enumerate(batch):
            start, n = s.num_computed, s.num_new
            p = np.arange(start, start + n)              # absolute positions
            blocks = np.asarray(s.req.block_ids)
            ids.extend(s.req.token_ids[start:start + n])
            pos.extend(p.tolist())
            slots.extend((blocks[p // bs] * bs + p % bs).tolist()) # where each new token's k/v goes
            qsl.append(qsl[-1] + n)
            seq_lens.append(start + n)
            bt[i, : len(blocks)] = blocks
            logit_rows.append(qsl[-1] - 1)               # sample from the last token of each request
        for _ in range(len(batch), pad_to):
            ids.append(0), pos.append(0), slots.append(0)
            qsl.append(qsl[-1] + 1), seq_lens.append(1)

        T, B = len(ids), len(seq_lens)
        self.input_ids[:T].copy_(torch.tensor(ids))
        self.positions[:T].copy_(torch.tensor(pos))
        self.slot_mapping[:T].copy_(torch.tensor(slots))
        self.query_start_loc[: B + 1].copy_(torch.tensor(qsl))
        self.cu_seqlens_k[: B + 1].copy_(torch.tensor([0] + np.cumsum(seq_lens).tolist()))
        self.block_table[:B].copy_(torch.from_numpy(bt))
        meta = AttnMetadata(
            self.slot_mapping[:T], self.query_start_loc[: B + 1], self.cu_seqlens_k[: B + 1],
            self.block_table[:B], B,
            max(s.num_new for s in batch) if batch else 1,
            self.cfg.max_model_len if for_graph else max(seq_lens),
            qsl, seq_lens,
        )
        return T, meta, logit_rows

    def graph_sizes(self):
        # decode buckets , fine at the bottom where small batches are common , then every 8
        sizes = [1, 2, 4] + list(range(8, self.cfg.max_num_seqs + 1, 8))
        return [s for s in sizes if s <= self.cfg.max_num_seqs]

    @torch.inference_mode()
    def capture_cuda_graphs(self):
        """
        a graph records kernel launches and the buffer addresses they use. the first call of
        an op pays for workspaces so we run once to warm up , then capture the second call.
        moe runs every expert while capturing since a graph needs fixed shapes
        """
        global ATTN_META, MOE_DENSE
        t = time.time()
        pool = torch.cuda.graph_pool_handle() # one shared pool , pay ~max of the peaks not the sum
        MOE_DENSE = True
        for bsz in reversed(self.graph_sizes()): # biggest first so the rest fit in its pool
            T, meta, _ = self._prepare([], pad_to=bsz, for_graph=True)
            ATTN_META = meta
            self.model(self.input_ids[:T], self.positions[:T]) # warm up
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                out = self.model(self.input_ids[:T], self.positions[:T])
            self.graphs[bsz] = (g, out)
        MOE_DENSE = False
        print(f"[tinyserve] captured {len(self.graphs)} decode CUDA graphs in {time.time() - t:.1f}s")

    @torch.inference_mode()
    def run(self, batch: list[ScheduledRequest]) -> tuple[list[int], torch.Tensor]:
        global ATTN_META
        is_decode = all(s.num_new == 1 for s in batch)
        size = next((s for s in self.graph_sizes() if s >= len(batch)), None)
        if self.graphs and is_decode and size is not None:
            T, ATTN_META, rows = self._prepare(batch, pad_to=size, for_graph=True)
            graph, out = self.graphs[size]
            graph.replay()  # one launch , same buffers
            hidden = out
        else:
            T, ATTN_META, rows = self._prepare(batch)
            hidden = self.model(self.input_ids[:T], self.positions[:T])
        logits = self.model.logits(hidden[rows])
        return sample(logits, [s.req.params for s in batch]), logits

### ENGINE ###
@dataclass
class Output:
    request_id: str
    text: str            # full text so far
    delta: str           # new text since the last output
    token_ids: list[int]
    finished: bool
    finish_reason: str | None
    num_prompt_tokens: int
    num_cached_tokens: int
    logprobs: list[torch.Tensor] | None = None # [vocab] per generated token , on cpu
    prompt_token_ids: list[int] | None = None
    token_logprobs: list[float] | None = None  # one per generated token
    policy_version_start: int = 0
    policy_version_end: int = 0

class Detokenizer:
    """
    turns generated ids into text a bit at a time instead of decoding everything every step
    holds back a trailing "\ufffd" since that means a multi byte character isnt finished yet
    """
    def __init__(self, enc):
        self.enc = enc
        self.text = ""
        self.prefix = 0 # start of the window we decode
        self.read = 0   # ids already turned into text

    def decode(self, ids):
        return self.enc.decode([t for t in ids if t != self.enc.eot_token]) # skip the eot

    def update(self, ids, final) -> str:
        old = self.decode(ids[self.prefix:self.read])
        new = self.decode(ids[self.prefix:])
        if len(new) <= len(old) or (new.endswith("\ufffd") and not final):
            return ""
        delta = new[len(old):]
        self.text += delta
        self.prefix, self.read = self.read, len(ids)
        return delta

class Engine:
    # put it all together
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.enc = ByteEnc()
        self.stop_ids = {self.enc.eot_token}
        self.policy_version = 0 # bumped by update_weights
        self.paused = False     # sync rl: no new requests while the trainer runs
        self.runner = ModelRunner(cfg)
        num_blocks = self.runner.allocate_kv_cache()
        if cfg.use_cuda_graphs:
            self.runner.capture_cuda_graphs()
        self.kv = KVCacheManager(num_blocks, cfg.block_size, cfg.enable_prefix_caching)
        self.scheduler = Scheduler(cfg, self.kv)
        self.detok: dict[str, Detokenizer] = {}
        self.requests: dict[str, Request] = {}

    def encode(self, prompt: str) -> list[int]:
        # every pretraining doc started with eot , so prompts do too
        return [self.enc.eot_token] + self.enc.encode_ordinary(prompt)

    def add_request(self, prompt: str | list[int], params: SamplingParams, request_id: str | None = None):
        ids = self.encode(prompt) if isinstance(prompt, str) else list(prompt)
        assert 0 < len(ids) < self.cfg.max_model_len, "prompt too long"
        rid = request_id or uuid.uuid4().hex
        self.requests[rid] = req = Request(rid, ids, params)
        req.policy_version_start = self.policy_version
        self.scheduler.add(req)
        self.detok[rid] = Detokenizer(self.enc)
        return rid

    def abort(self, request_id: str) -> None:
        # client went away , stop it and give its pages back
        req = self.requests.pop(request_id, None)
        if req is not None and not req.finished:
            self.scheduler.finish(req, "abort")
            self.detok.pop(request_id, None)

    def has_work(self):
        return self.scheduler.has_work()

    def step(self):
        batch = self.scheduler.schedule()
        if not batch:
            return []
        tokens, logits = self.runner.run(batch)
        outputs = []
        for i, (s, tok) in enumerate(zip(batch, tokens)):
            req = s.req
            if not s.completes_prompt: # chunked prefill mid prompt , the sample is junk
                continue
            forced = req.params.forced_token_ids # teacher forcing for tests
            if forced is not None:
                tok = forced[len(req.output_ids)]
            if req.params.return_logprobs:
                req.logprobs.append(logits[i].log_softmax(-1).cpu())
            # logprob of the token we picked , from the raw (temperature 1) distribution like the trainer sees it
            req.token_logprobs.append(logits[i].float().log_softmax(-1)[tok].item())
            req.token_ids.append(tok)
            n_out = len(req.output_ids)
            if tok in self.stop_ids and not req.params.ignore_eos:
                self.scheduler.finish(req, "stop")
            elif n_out >= req.params.max_tokens or req.num_tokens >= self.cfg.max_model_len:
                self.scheduler.finish(req, "length")
            d = self.detok[req.request_id]
            delta = d.update(req.output_ids, req.finished)
            outputs.append(Output(
                req.request_id, d.text, delta, req.output_ids, req.finished,
                req.finish_reason, req.prompt_len, req.num_cached_tokens,
                req.logprobs if req.params.return_logprobs else None,
                req.token_ids[:req.prompt_len], list(req.token_logprobs),
                req.policy_version_start, self.policy_version,
            ))
            if req.finished:
                del self.detok[req.request_id]
                del self.requests[req.request_id]
        return outputs

    def update_weights(self, path: str, version: int | None = None):
        # load a new checkpoint into the running model , only between rollout phases (nothing running)
        assert not self.has_work(), "update_weights while requests are running"
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = ckpt['model']
        if any(k.startswith('llm.') for k in sd):
            sd = {k[4:]: v for k, v in sd.items() if k.startswith('llm.')}
        sd = {k: v for k, v in sd.items() if not k.endswith('f_global')}
        model = self.runner.model
        model.load_state_dict(sd, strict=True) # copies into the existing tensors , keeps their dtype / device
        model.lm_head_fp32 = model.lm_head.weight.detach().float()
        self.kv.reset_prefix_cache() # cached kv came from the old weights
        self.policy_version = self.policy_version + 1 if version is None else version
        return self.policy_version

    def generate(self, prompts: list, params: SamplingParams | list[SamplingParams]):
        # offline batch api , add everything and step until done
        params = params if isinstance(params, list) else [params] * len(prompts)
        rids = [self.add_request(p, sp) for p, sp in zip(prompts, params)]
        done: dict[str, Output] = {}
        while self.has_work():
            for o in self.step():
                if o.finished:
                    done[o.request_id] = o
        return [done[r] for r in rids]

### OPENAI STYLE SERVER ###
class AsyncEngine:
    """
    bridges the async web server and the blocking engine. the engine runs in its own
    thread so web requests never wait on the gpu
    """
    def __init__(self, engine: Engine):
        self.engine = engine
        # web server drops ("add", rid, (prompt, params)) or ("abort", rid, None) in here
        self.inbox = queue.Queue()
        # request id -> (its event loop , its queue) so tokens go back to the right client
        self.streams: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            # nothing running = sleep until a message comes , else just drain whatever is there
            block = not self.engine.has_work()
            while True:
                try:
                    kind, rid, payload = self.inbox.get(block=block)
                except queue.Empty:
                    break
                block = False
                if kind == "add":
                    self.engine.add_request(*payload, request_id=rid)
                elif kind == "admin":
                    fn, args, fut_loop, fut = payload
                    try:
                        res = fn(*args)
                        fut_loop.call_soon_threadsafe(fut.set_result, res)
                    except Exception as e:
                        fut_loop.call_soon_threadsafe(fut.set_exception, e)
                else:
                    self.engine.abort(rid)
            try:
                outputs = self.engine.step() # one forward for every running request (continuous batching)
            except Exception:
                traceback.print_exc()
                continue
            for o in outputs:
                stream = self.streams.get(o.request_id)
                if stream is not None:
                    loop, q = stream
                    loop.call_soon_threadsafe(q.put_nowait, o) # asyncio isnt thread safe
    async def admin(self, fn, *args):
        # run fn on the engine thread between steps and wait for the result
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self.inbox.put(("admin", None, (fn, args, loop, fut)))
        return await fut

    async def generate(self, prompt, params: SamplingParams):
        # async generator per request , yields outputs as the engine thread makes them
        rid = uuid.uuid4().hex
        q: asyncio.Queue = asyncio.Queue()
        self.streams[rid] = (asyncio.get_running_loop(), q)
        self.inbox.put(("add", rid, (prompt, params)))
        finished = False
        try:
            while not finished:
                o = await q.get()
                finished = o.finished
                yield o
        finally:
            self.streams.pop(rid, None)
            if not finished: # client left mid generation
                self.inbox.put(("abort", rid, None))

def chat_prompt(messages):
    # our model never saw a chat template (pretrained on slimpajama , sft on sst2) ,
    # so this is just a plain "role: text" transcript that ends where the assistant should talk
    lines = [f"{m['role']}: {m['content']}" for m in messages]
    return "\n".join(lines) + "\nassistant:"

def build_app(engine: AsyncEngine, model_name: str):
    from fastapi import FastAPI
    from fastapi import Request as HTTPRequest
    from fastapi.responses import JSONResponse, StreamingResponse

    app = FastAPI()
    eng = engine.engine
    defaults = {"temperature": 1.0, "top_p": 1.0, "top_k": -1}

    def get(body, key, default):
        v = body.get(key)
        return default if v is None else v

    def params_from(body, prompt_len):
        room = eng.cfg.max_model_len - prompt_len # no max_tokens = use the rest of the context
        max_tokens = get(body, "max_completion_tokens", get(body, "max_tokens", room))
        return SamplingParams(
            temperature=get(body, "temperature", defaults["temperature"]),
            top_p=get(body, "top_p", defaults["top_p"]),
            top_k=get(body, "top_k", defaults["top_k"]),
            max_tokens=min(max_tokens, room),
            ignore_eos=get(body, "ignore_eos", False),
        )

    def error(message: str, status: int = 400):
        return JSONResponse({"error": {"message": message, "type": "invalid_request_error"}},
                            status_code=status)

    async def respond(prompt, body, chat):
        # tokenize here so a prompt that doesnt fit gets an error instead of killing the engine thread
        ids = list(prompt) if isinstance(prompt, list) else eng.encode(prompt)
        if not 0 < len(ids) < eng.cfg.max_model_len:
            return error(f"prompt is {len(ids)} tokens, it must be between 1 and "
                         f"{eng.cfg.max_model_len - 1} (--max-model-len)")
        params, created = params_from(body, len(ids)), int(time.time())
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex

        def choice(o: Output, text: str) -> dict:
            if chat:
                key = "delta" if body.get("stream") else "message"
                return {"index": 0, key: {"role": "assistant", "content": text},
                        "finish_reason": o.finish_reason}
            return {"index": 0, "text": text, "finish_reason": o.finish_reason}

        def rl_fields(o: Output) -> dict:
            # what the orchestrator needs to build a trajectory
            if not (body.get("return_logprobs") or body.get("logprobs")):
                return {}
            return {
                "prompt_token_ids": o.prompt_token_ids,
                "completion_token_ids": o.token_ids,
                "logprobs": o.token_logprobs,
                "policy_version": o.policy_version_start,
                "policy_version_end": o.policy_version_end,
            }

        def usage(o: Output) -> dict:
            return {
                "prompt_tokens": o.num_prompt_tokens,
                "completion_tokens": len(o.token_ids),
                "total_tokens": o.num_prompt_tokens + len(o.token_ids),
                "prompt_tokens_details": {"cached_tokens": o.num_cached_tokens},
            }

        obj = "chat.completion" if chat else "text_completion"
        if eng.paused:
            return error("tinyserve is paused (trainer is updating weights)", 503)
        if body.get("stream"):
            async def events():
                async for o in engine.generate(ids, params):
                    chunk = {"id": rid, "object": obj + (".chunk" if chat else ""), "created": created,
                             "model": model_name, "choices": [choice(o, o.delta)]}
                    if o.finished:
                        chunk["usage"] = usage(o)
                    yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(events(), media_type="text/event-stream")

        final = None
        async for o in engine.generate(ids, params):
            final = o
        return JSONResponse({
            "id": rid, "object": obj, "created": created, "model": model_name,
            "choices": [{**choice(final, final.text), **rl_fields(final)}], "usage": usage(final),
            "policy_version": final.policy_version_start,
        })

    @app.get("/health")
    async def health():
        s = eng.scheduler
        return {"status": "paused" if eng.paused else "ok", "model": model_name,
                "policy_version": eng.policy_version, "paused": eng.paused,
                "running": len(s.running), "waiting": len(s.waiting)}

    @app.get("/v1/policy")
    async def policy():
        return {"policy_version": eng.policy_version, "paused": eng.paused}

    # sync rl hooks: pause -> trainer trains -> update_weights -> resume
    @app.post("/admin/pause")
    async def pause():
        eng.paused = True
        return {"paused": True, "policy_version": eng.policy_version}

    @app.post("/admin/resume")
    async def resume():
        eng.paused = False
        return {"paused": False, "policy_version": eng.policy_version}

    @app.post("/admin/update_weights")
    async def update_weights(req: HTTPRequest):
        body = await req.json()
        if not eng.paused:
            return error("pause tinyserve before updating weights", 409)
        try:
            v = await engine.admin(eng.update_weights, body["path"], body.get("policy_version"))
        except Exception as e:
            return error(f"update_weights failed: {e}", 500)
        return {"policy_version": v}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "created": 0,
                                            "owned_by": "tinyserve", "max_model_len": eng.cfg.max_model_len,
                                            "vocab_size": eng.runner.model.config.vocab_size}]}

    @app.get("/metrics")
    async def metrics():
        s = eng.scheduler
        return {"running": len(s.running), "waiting": len(s.waiting), "free_kv_blocks": eng.kv.num_free}

    @app.post("/v1/completions")
    async def completions(req: HTTPRequest):
        body = await req.json()
        return await respond(body["prompt"], body, chat=False)

    @app.post("/v1/chat/completions")
    async def chat(req: HTTPRequest):
        body = await req.json()
        # content can come as a list of parts , keep the text ones
        messages = [
            {**m, "content": "".join(p.get("text", "") for p in m["content"] if p.get("type") == "text")}
            if isinstance(m.get("content"), list) else m
            for m in body["messages"]
        ]
        return await respond(chat_prompt(messages), body, chat=True)

    return app

### DEMOS ###
def kv_cache_demo():
    # walks the page manager through chunked prefill , decode , prefix sharing , eviction and running out
    B = 4
    mgr = KVCacheManager(num_blocks=8, block_size=B, enable_caching=True)

    def cached_pages():
        return [b for b, h in enumerate(mgr.block_hash) if h is not None]

    def dump(label, *reqs):
        print(f"\n=== {label} ===")
        print(f"  free (LRU front): {list(mgr.free)}")
        print(f"  ref_cnt:          {mgr.ref_cnt}")
        print(f"  hashed pages:     {cached_pages()}")
        for r in reqs:
            print(f"  {r.request_id}: {r.num_tokens} tok, computed={r.num_computed_tokens}, "
                  f"pages={r.block_ids}, hashes={len(r.block_hashes)}")

    dump("fresh (page 0 reserved)")

    # 1. chunked prefill
    a = Request("A", [10, 11, 12, 13, 14, 15], SamplingParams(max_tokens=4))
    print("\nA: 6-token prompt, budget 4")
    print("  hits", mgr.find_cached_prefix(a), mgr.allocate(a, 4))
    a.num_computed_tokens = 4
    dump("A chunk 1, page 1 full, hashed", a)
    print("\nA: rest of the prompt")
    print("  allocate +2", mgr.allocate(a, 2))
    a.num_computed_tokens = 6
    dump("A prompt done, page 2 half full, not hashed", a)

    # 2. decode
    print("\nA decodes two tokens into page 2")
    for t in (16, 17):
        a.token_ids.append(t)
        mgr.allocate(a, 1)
        a.num_computed_tokens += 1
    dump("A = 8 tokens, page 2 now hashed", a)

    # 3. B shares the first block
    b = Request("B", [10, 11, 12, 13, 77, 88], SamplingParams(max_tokens=4))
    hits = mgr.find_cached_prefix(b)
    print("\nB admit: same first 4 tokens")
    print("  hits", hits, mgr.allocate(b, 2, cached=hits))
    b.num_computed_tokens = len(hits) * B + 2
    dump("B attached page 1, new page for 77,88", a, b)
    print(f"  page {hits[0]} ref_cnt={mgr.ref_cnt[hits[0]]} (A and B)")

    # 4. why num_tokens-1
    c = Request("C", a.token_ids[:8], SamplingParams(max_tokens=4))
    print("\nC admit: exactly A's 8 tokens (2 full hashed blocks)")
    print("  hits", mgr.find_cached_prefix(c), ", one block not two , the last token has to run for its logits")

    # 5. free A
    print("\nA finishes , tail page freed first")
    mgr.free_request(a)
    dump("A gone, page 2 free but still hashed, page 1 held by B", b)

    # 6. eviction
    d = Request("D", list(range(200, 220)), SamplingParams(max_tokens=4))
    h2 = a.block_hashes[1]
    print("\nD needs 5 pages, free =", list(mgr.free))
    print("  A's 2nd block lives on page", mgr.hash_to_block.get(h2), "(front of free)")
    print("  allocate D +20", mgr.allocate(d, 20))
    d.num_computed_tokens = 20
    dump("D took every free page", b, d)
    print("  A's 2nd block now at", mgr.hash_to_block.get(h2), "(evicted with page 2)")

    # 7. out of pages
    e = Request("E", [1, 2, 3, 4], SamplingParams(max_tokens=4))
    print("\nE: no free pages")
    print("  allocate E +4", mgr.allocate(e, 4), ", nothing changed")

def attention_demo(device):
    # three requests in one packed step , pages scattered randomly , checked against plain
    # dense sdpa on each full sequence , for both a global layer and a local (window) layer
    torch.manual_seed(0)
    dt = torch.float32 if device == "cpu" else torch.bfloat16
    H, Hkv, D = 4, 2, 128 # our MAI heads
    PAGE = 256 if FLASH_ATTN_AVAILABLE and device == "cuda" else 16
    scale = D ** -0.5
    spec = [("A  decode", 1, 600), ("B  fresh prompt", 5, 0), ("C  prefill chunk", 40, 700)] # (label, q_len, already cached)

    seq_lens = [q + c for _, q, c in spec]
    n_pages = [-(-s // PAGE) for s in seq_lens]
    num_blocks = 1 + sum(n_pages) # page 0 is the null page
    perm = (torch.randperm(num_blocks - 1) + 1).tolist()
    kv = torch.zeros(2, num_blocks, PAGE, Hkv, D, device=device, dtype=dt)
    k_cache, v_cache = kv[0], kv[1]

    block_table = torch.zeros(len(spec), max(n_pages), dtype=torch.int32)
    q_rows, k_full, v_full, slots, new_k, new_v, taken = [], [], [], [], [], [], 0
    for i, ((_, q_len, ctx), np_) in enumerate(zip(spec, n_pages)):
        pages = perm[taken:taken + np_]
        taken += np_
        block_table[i, :np_] = torch.tensor(pages, dtype=torch.int32)
        slot = lambda t: pages[t // PAGE] * PAGE + t % PAGE
        k_all = torch.randn(ctx + q_len, Hkv, D, device=device, dtype=dt)
        v_all = torch.randn(ctx + q_len, Hkv, D, device=device, dtype=dt)
        # the context is already in the cache from earlier steps
        for t in range(ctx):
            k_cache.view(-1, Hkv, D)[slot(t)] = k_all[t]
            v_cache.view(-1, Hkv, D)[slot(t)] = v_all[t]
        q_rows.append(torch.randn(q_len, H, D, device=device, dtype=dt))
        new_k.append(k_all[ctx:]); new_v.append(v_all[ctx:])
        k_full.append(k_all); v_full.append(v_all)
        slots += [slot(t) for t in range(ctx, ctx + q_len)]

    q = torch.cat(q_rows)
    slot_mapping = torch.tensor(slots, device=device)
    qsl, cu_k = [0], [0]
    for (_, q_len, _), s_ in zip(spec, seq_lens):
        qsl.append(qsl[-1] + q_len)
        cu_k.append(cu_k[-1] + s_)
    meta = AttnMetadata(
        slot_mapping=slot_mapping,
        query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=device),
        cu_seqlens_k=torch.tensor(cu_k, dtype=torch.int32, device=device),
        block_table=block_table.to(device),
        num_seqs=len(spec), max_query_len=max(q for _, q, _ in spec),
        max_seq_len=max(seq_lens), query_start_loc_cpu=qsl, seq_lens_cpu=seq_lens)

    print("one step , three requests , one flat batch of", q.shape[0], "tokens\n")
    print(f"  {'request':18} {'q_len':>6} {'ctx':>5} {'seq_len':>8}  pages (scattered)")
    for i, (label, q_len, ctx) in enumerate(spec):
        print(f"  {label:18} {q_len:>6} {ctx:>5} {seq_lens[i]:>8}  {block_table[i, :n_pages[i]].tolist()}")
    print(f"\n  query_start_loc {qsl}")
    print(f"  cu_seqlens_k    {cu_k}")
    print(f"  slot_mapping    {slots[:6]} ...")

    # the layer writes this step's k/v into the pages , then attends
    k_cache.view(-1, Hkv, D).index_copy_(0, slot_mapping, torch.cat(new_k))
    v_cache.view(-1, Hkv, D).index_copy_(0, slot_mapping, torch.cat(new_v))

    for window in (0, 512):
        out = torch_ref_attention(q, k_cache, v_cache, meta, scale, window)
        # ground truth: dense sdpa over each request's whole sequence , like training does
        err = 0.0
        for i, (_, q_len, ctx) in enumerate(spec):
            L = ctx + q_len
            mask = torch.tril(torch.ones(L, L, dtype=torch.bool, device=device))
            if window:
                mask &= ~torch.tril(torch.ones(L, L, dtype=torch.bool, device=device), -window)
            qq = torch.zeros(L, H, D, device=device, dtype=dt)
            qq[ctx:] = q[qsl[i]:qsl[i + 1]]
            ref = F.scaled_dot_product_attention(qq.transpose(0, 1), k_full[i].transpose(0, 1), v_full[i].transpose(0, 1),
                                                 attn_mask=mask, scale=scale, enable_gqa=True).transpose(0, 1)[ctx:]
            err = max(err, (out[qsl[i]:qsl[i + 1]].float() - ref.float()).abs().max().item())
        line = f"\n  {'global' if not window else 'local (window 512)':18} paged vs dense max diff: {err:.2e}"
        if FLASH_ATTN_AVAILABLE and device == "cuda":
            fa = flash_attention(q, k_cache, v_cache, meta, scale, window)
            line += f" | flash vs torch max diff: {(fa.float() - out.float()).abs().max().item():.2e}"
        print(line)

### BENCHMARK ###
def build_shared_prefix(enc, alpaca, num_tokens: int, seed: int) -> str:
    # a long system prompt every request starts with , made of alpaca examples until its long enough
    # answers dont matter here , its just an easy way to exercise the prefix cache
    rng = random.Random(seed + 1)
    text = ("You are a helpful assistant. Answer the user's request directly and "
            "concisely. Here are some examples of good answers:\n")
    while len(enc.encode_ordinary(text)) < num_tokens:
        x = alpaca[rng.randrange(len(alpaca))]
        text += f"\n### Request\n{x['instruction']} {x['input'] or ''}".rstrip() + f"\n### Answer\n{x['output']}\n"
    return text

def load_benchmark_prompts(enc, num_prompts: int, edges: list[int], seed: int, prefix_tokens: int = 0):
    # real instructions from alpaca + dolly , picked equally from each length bin
    from datasets import load_dataset
    alpaca = load_dataset("tatsu-lab/alpaca", split="train")
    dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    texts = ([x["instruction"] + (x["input"] or "") for x in alpaca]
             + [x["instruction"] + " " + (x["context"] or "") for x in dolly])
    # our model is a base model , no chat template , just eot + text like pretraining
    encode = lambda ts, system="": [[enc.eot_token] + enc.encode_ordinary(system + "\n\n" + t if system else t) for t in ts]
    lens = [len(p) for p in encode(texts)]
    names = ["short", "medium", "long", "xlong"][:len(edges) - 1]
    by_bin = {name: [i for i, n in enumerate(lens) if lo <= n < hi] for name, lo, hi in zip(names, edges, edges[1:])}
    rng = random.Random(seed)
    per_bin = [num_prompts // len(names) + (i < num_prompts % len(names)) for i in range(len(names))]
    picked = []
    for name, k in zip(names, per_bin):
        assert len(by_bin[name]) >= k, f"bin {name} only has {len(by_bin[name])} prompts"
        picked += [(name, i) for i in rng.sample(by_bin[name], k)]
    rng.shuffle(picked)
    system = build_shared_prefix(enc, alpaca, prefix_tokens, seed) if prefix_tokens else ""
    return [b for b, _ in picked], encode([texts[i] for _, i in picked], system), names

@torch.inference_mode()
def static_generate(model, prompts: list[list[int]], max_tokens: int, batch_size: int,
                    stop_id: int, ignore_eos: bool, device: str):
    """
    the plain way , what our ppo / sampling does today: fixed batches in arrival order ,
    every step reruns the whole sequence (no kv cache) and a batch only finishes when its
    slowest row does , so a short request next to a long one waits for it
    right padding works since attention is causal , each row reads its logits at its own last token
    """
    n_out, done_at = [0] * len(prompts), [0.0] * len(prompts)
    t0 = time.perf_counter()
    for i in range(0, len(prompts), batch_size):
        rows = [list(p) for p in prompts[i:i + batch_size]]
        L0 = [len(r) for r in rows]
        alive = [True] * len(rows)
        for _ in range(max_tokens):
            L = max(len(r) for r in rows)
            x = torch.full((len(rows), L), stop_id, dtype=torch.long)
            for j, r in enumerate(rows):
                x[j, :len(r)] = torch.tensor(r)
            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                logits, _, _ = model(x.to(device))
            nxt = logits[torch.arange(len(rows)), torch.tensor([len(r) - 1 for r in rows])].argmax(-1).tolist()
            for j, tok in enumerate(nxt):
                if alive[j]:
                    rows[j].append(tok)
                    if tok == stop_id and not ignore_eos:
                        alive[j] = False
            if not any(alive):
                break
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter() - t0
        for j, r in enumerate(rows):
            n_out[i + j], done_at[i + j] = len(r) - L0[j], t
    return n_out, done_at

def tinyserve_generate(engine: Engine, prompts: list[list[int]], max_tokens: int, ignore_eos: bool):
    # same prompts all handed over at once , continuous batching lets each request leave as soon as its done
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=ignore_eos)
    rids = [engine.add_request(p, params) for p in prompts]
    done: dict[str, tuple[int, float, int]] = {}
    t0 = time.perf_counter()
    while engine.has_work():
        for o in engine.step():
            if o.finished:
                done[o.request_id] = (len(o.token_ids), time.perf_counter() - t0, o.num_cached_tokens)
    return [done[r][0] for r in rids], [done[r][1] for r in rids], [done[r][2] for r in rids]

def benchmark(a, cfg_kwargs):
    """
    real prompts (equal per length bin) , all starting with the same system prompt , all there at t=0 ,
    greedy , stop at eot or max_tokens. three runs on the same weights and prompts:
        static (no kv cache):        fixed padded batches , full recompute every step
        tinyserve (no prefix cache): continuous batching over a paged kv cache , chunked prefill , cuda graphs
        tinyserve (prefix cache):    same , but the shared system prompt is computed once and reused
    """
    import pandas as pd
    from model import MAI
    enc = ByteEnc()
    edges = [int(x) for x in a.bench_bins.split(",")]
    bins, prompts, names = load_benchmark_prompts(enc, a.bench_num_prompts, edges, a.seed, a.bench_prefix_tokens)
    n, total_in = len(prompts), sum(map(len, prompts))
    print(f"[bench] {n} prompts, {total_in:,} prompt tokens, max_tokens={a.bench_max_tokens}, "
          f"{'ignore_eos' if a.ignore_eos else 'stop at eot'}, shared system prompt of ~{a.bench_prefix_tokens} tokens")
    for name, lo, hi in zip(names, edges, edges[1:]):
        lens = [len(p) for b, p in zip(bins, prompts) if b == name]
        print(f"  {name:6} [{lo:>4}, {hi:>4}) tokens: {len(lens):3d} prompts, mean {sum(lens) / len(lens):6.1f} tokens (with system prompt)")
    assert max(map(len, prompts)) + a.bench_max_tokens <= a.max_model_len, "prompts + max tokens dont fit max_model_len"

    results = {}
    cfg = Config(**cfg_kwargs)
    # 1. the plain way , our MAI from model.py in fp32 weights + bf16 autocast like training
    print(f"\n[bench] static batches of {a.bench_static_batch_size}, no kv cache ...", flush=True)
    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    sd = ck['model']
    if any(k.startswith('llm.') for k in sd):
        sd = {k[4:]: v for k, v in sd.items() if k.startswith('llm.')}
    model = MAI(MAIConfig(**ck['config']))
    model.load_state_dict(sd)
    model.to(cfg.device).eval()
    static_generate(model, prompts[:2], 2, 2, enc.eot_token, a.ignore_eos, cfg.device) # warm up
    t = time.perf_counter()
    n_out, done_at = static_generate(model, prompts, a.bench_max_tokens, a.bench_static_batch_size,
                                     enc.eot_token, a.ignore_eos, cfg.device)
    results["static, no kv cache"] = (time.perf_counter() - t, n_out, done_at, [0] * n)
    del model, ck, sd
    gc.collect()
    if cfg.device == "cuda":
        torch.cuda.empty_cache()

    # 2. ours , without and then with prefix caching
    for caching in (False, True):
        name = f"tinyserve ({'prefix cache' if caching else 'no prefix cache'})"
        print(f"[bench] {name} ...", flush=True)
        engine = Engine(Config(**{**cfg_kwargs, "enable_prefix_caching": caching}))
        # warm up on something unrelated so the system prompt isnt already cached when the clock starts
        engine.generate([engine.encode("Warm up.")] * 2, SamplingParams(temperature=0.0, max_tokens=4))
        t = time.perf_counter()
        n_out, done_at, cached = tinyserve_generate(engine, prompts, a.bench_max_tokens, a.ignore_eos)
        results[name] = (time.perf_counter() - t, n_out, done_at, cached)
        del engine
        gc.collect()
        if cfg.device == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame({
        name: {
            "wall s": wall,
            "req/s": n / wall,
            "out tok/s": sum(n_out) / wall,
            "all tok/s": (total_in + sum(n_out)) / wall,
            "p50 done s": np.percentile(done_at, 50),
            "p90 done s": np.percentile(done_at, 90),
            "cached %": 100 * sum(cached) / total_in,
        }
        for name, (wall, n_out, done_at, cached) in results.items()
    }).T
    print()
    print(df.round(2).to_string())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["serve", "generate", "kv-demo", "attn-demo", "bench"])
    ap.add_argument("--model", default="log/latest.pt", help="our checkpoint (latest.pt , sft_model.pt , ppo_model.pt)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = only this machine can reach it")
    ap.add_argument("--prompt", default="this movie was")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--attention-backend", default="flash_attn", choices=["flash_attn", "torch"])
    ap.add_argument("--max-model-len", type=int, default=256)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--num-kv-blocks", type=int, default=0, help="0 = size from gpu memory")
    ap.add_argument("--no-cuda-graphs", action="store_true")
    ap.add_argument("--no-prefix-caching", action="store_true")
    ap.add_argument("--device", default="")
    ap.add_argument("--policy-version", type=int, default=0, help="which rl policy version these weights are")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"],
                    help="fp32 keeps tinyserve logprobs equal to the trainer's (rl needs that) , the 1M model is cheap either way")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bench-num-prompts", type=int, default=100)
    ap.add_argument("--bench-bins", default="1,64,256,512",
                    help="prompt length bin edges in tokens , prompts are split equally across bins")
    ap.add_argument("--bench-max-tokens", type=int, default=256)
    ap.add_argument("--bench-static-batch-size", type=int, default=16)
    ap.add_argument("--ignore-eos", action="store_true", help="bench: every request makes exactly --bench-max-tokens")
    ap.add_argument("--bench-prefix-tokens", type=int, default=128,
                    help="bench: length of the system prompt every request shares (0 = none)")
    a = ap.parse_args()
    if a.command == "kv-demo":   # pure bookkeeping , no model , no gpu
        kv_cache_demo()
        return
    if a.command == "attn-demo": # paged attention vs dense , no model weights
        attention_demo(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        return

    cfg_kwargs = dict(model=a.model, dtype=getattr(torch, a.dtype), attention_backend=a.attention_backend,
                      max_model_len=a.max_model_len, max_num_seqs=a.max_num_seqs,
                      max_num_batched_tokens=a.max_num_batched_tokens,
                      gpu_memory_utilization=a.gpu_memory_utilization, num_kv_blocks=a.num_kv_blocks,
                      use_cuda_graphs=not a.no_cuda_graphs,
                      enable_prefix_caching=not a.no_prefix_caching, device=a.device, seed=a.seed)
    if a.command == "bench": # tinyserve vs static batching , offline
        benchmark(a, cfg_kwargs)
        return
    engine = Engine(Config(**cfg_kwargs))
    engine.policy_version = a.policy_version
    if a.command == "generate":
        out = engine.generate([a.prompt], SamplingParams(temperature=a.temperature, max_tokens=a.max_tokens))[0]
        print(a.prompt + out.text)
        return

    import uvicorn
    name = os.path.basename(a.model)
    print(f"[tinyserve] serving {name} on http://{a.host}:{a.port}", flush=True)
    uvicorn.run(build_app(AsyncEngine(engine), name), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
