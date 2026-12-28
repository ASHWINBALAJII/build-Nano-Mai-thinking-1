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
"""
import argparse
from collections import OrderedDict, deque
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import MAIConfig

try:
    from flash_attn import flash_attn_varlen_func
    FLASH_ATTN_AVAILABLE = True
except ImportError:
    FLASH_ATTN_AVAILABLE = False


@dataclass
class Config:
    model: str                          # our checkpoint , log/latest.pt or sft_model.pt or ppo_model.pt
    dtype: torch.dtype = torch.bfloat16 # bf16 inference
    max_model_len: int = 1024           # prompt + output , we trained on 1024 so rope only goes that far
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
        D = config.head_dim
        inv_freq = 1.0 / (config.rope_base ** (torch.arange(0, D, 2, dtype=torch.float64) / D))
        freqs = torch.outer(torch.arange(max_position, dtype=torch.float64), inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos().float(), persistent=False)
        self.register_buffer("sin", emb.sin().float(), persistent=False)
        self.lm_head_fp32 = None # filled after loading , final logits in fp32 like training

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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["kv-demo", "attn-demo"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.command == "kv-demo":   # pure bookkeeping , no model , no gpu
        kv_cache_demo()
        return
    if a.command == "attn-demo": # paged attention vs dense , no model weights
        attention_demo(a.device)
        return


if __name__ == "__main__":
    main()
