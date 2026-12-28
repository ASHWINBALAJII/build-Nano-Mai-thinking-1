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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["kv-demo"])
    a = ap.parse_args()
    if a.command == "kv-demo": # pure bookkeeping , no model , no gpu
        kv_cache_demo()


if __name__ == "__main__":
    main()
