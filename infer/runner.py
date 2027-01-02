"""
runs our MAI weights over one packed step

we keep model.py's modules and weights as they are and only change how the forward walks them:
no (batch , time) grid , just a flat list of tokens from many sequences , with k/v read from and
written to the page cache instead of recomputed.

MAI bits that matter here:
  - local layers: rope + 512 token window , global layers: no rope , full context
  - qk-norm before rope , norms after attention and ffn too (ln_1_post , ln_2_post)
  - odd layers are latent moe , router in fp32 , only the 2 picked experts run per token
  - tied embeddings , logits always come out in fp32 (logprobs must match the trainer)

on cuda with flash attn , decode steps (one token per sequence) replay captured cuda graphs ,
which skips the python and kernel launch overhead that dominates at small batch sizes.
"""
import time
from itertools import accumulate

import torch
import torch.nn.functional as F

from .attention import Layout, attend_flash, attend_reference, store


def rot(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class Runner:
    def __init__(self, model, n_pages: int, page_size: int, use_flash: bool):
        self.model = model
        c = model.config
        p = next(model.parameters())
        self.device, self.dtype = p.device, p.dtype
        self.page_size = page_size
        self.window = c.window_size
        self.scale = c.head_dim ** -0.5
        self.attend = attend_flash if use_flash else attend_reference
        # layer , k or v , page , row , kv head , dim
        self.cache = torch.zeros(c.n_layer, 2, n_pages, page_size, c.n_kv_head, c.head_dim,
                                 device=self.device, dtype=self.dtype)
        # fp32 copy of the tied head for the logits when the model itself is bf16
        self.head = model.lm_head.weight if self.dtype == torch.float32 else model.lm_head.weight.float()
        self.graphs: dict[int, tuple] = {}

    def refresh_head(self):
        # after new weights , copy in place so captured graphs still point at the right memory
        if self.head is not self.model.lm_head.weight:
            self.head.copy_(self.model.lm_head.weight)

    # ---------- the layers ----------
    def moe(self, m, h, dense: bool):
        probs = torch.softmax(F.linear(h.float(), m.router.gate.weight.float()), dim=-1)
        g, e = probs.topk(m.top_k, dim=-1)
        g = g / g.sum(-1, keepdim=True)
        z = m.w_down(h)
        acc = torch.zeros(z.shape, device=z.device, dtype=torch.float32)
        if dense:
            # every expert on every token , zero weight for the unpicked ones. fixed shapes ,
            # so it can live inside a cuda graph
            w = torch.zeros_like(probs).scatter(1, e, g)
            for j, ex in enumerate(m.experts):
                acc += ex(z).float() * w[:, j:j + 1]
        else:
            for j, ex in enumerate(m.experts):
                rows, which = (e == j).nonzero(as_tuple=True)
                if rows.numel():
                    acc.index_add_(0, rows, ex(z[rows]).float() * g[rows, which].unsqueeze(1))
        return m.w_up(acc.to(h.dtype))

    def block(self, i, blk, x, pos, lay: Layout, dense: bool):
        a = blk.attn
        n = x.shape[0]
        h = blk.ln_1(x)
        q = a.q_norm(a.query(h).view(n, a.n_head, a.head_dim))
        k = a.k_norm(a.key(h).view(n, a.n_kv_head, a.head_dim))
        v = a.value(h).view(n, a.n_kv_head, a.head_dim)
        if a.is_local:
            cos, sin = a.rope.cos[pos].unsqueeze(1), a.rope.sin[pos].unsqueeze(1)
            q = q * cos + rot(q) * sin
            k = k * cos + rot(k) * sin
        kc, vc = self.cache[i, 0], self.cache[i, 1]
        store(kc, vc, k, v, lay.slots)
        y = self.attend(q, kc, vc, lay, self.scale, self.window if a.is_local else 0)
        x = x + blk.ln_1_post(a.c_proj(y.reshape(n, -1)))
        h = blk.ln_2(x)
        f = self.moe(blk.ffn, h, dense) if blk.use_moe else blk.ffn(h)
        return x + blk.ln_2_post(f)

    def trunk(self, ids, pos, lay: Layout, dense: bool):
        x = self.model.wte(ids)
        for i, blk in enumerate(self.model.h):
            x = self.block(i, blk, x, pos, lay, dense)
        return self.model.ln_f(x)

    # ---------- one step ----------
    def pack(self, work):
        ps, dev = self.page_size, self.device
        ids, pos, slots = [], [], []
        tables = [w.seq.pages for w in work]
        q_lens = [w.count for w in work]
        ctx_lens = [w.start + w.count for w in work]
        for w in work:
            s, end = w.seq, w.start + w.count
            ids += s.ids[w.start:end]
            pos += range(w.start, end)
            slots += [s.pages[t // ps] * ps + t % ps for t in range(w.start, end)]
        width = max(len(t) for t in tables)
        table = torch.tensor([t + [0] * (width - len(t)) for t in tables], dtype=torch.int32)
        cum = lambda xs: torch.tensor(list(accumulate(xs, initial=0)), dtype=torch.int32)
        lay = Layout(slots=torch.tensor(slots, device=dev), pages=table.to(dev),
                     ctx=torch.tensor(ctx_lens, device=dev).int(),
                     q_off=cum(q_lens).to(dev), k_off=cum(ctx_lens).to(dev),
                     q_lens=q_lens, ctx_lens=ctx_lens, decode=all(n == 1 for n in q_lens))
        return torch.tensor(ids, device=dev), torch.tensor(pos, device=dev), lay

    @torch.inference_mode()
    def run(self, work) -> torch.Tensor:
        """fp32 logits (one row per work item that samples this step)"""
        if self.graphs and all(w.count == 1 and w.samples for w in work) and len(work) <= max(self.graphs):
            return self.replay(work)
        ids, pos, lay = self.pack(work)
        h = self.trunk(ids, pos, lay, dense=False)
        ends = torch.tensor([e - 1 for e, w in zip(lay.q_off[1:].tolist(), work) if w.samples],
                            dtype=torch.long, device=self.device)
        return F.linear(h[ends].float(), self.head)

    # ---------- cuda graphs for decode ----------
    def sizes(self, max_seqs):
        return sorted({s for s in (1, 2, 4, 8, *range(16, max_seqs + 1, 16), max_seqs) if s <= max_seqs})

    @torch.inference_mode()
    def capture(self, max_seqs: int, max_len: int):
        t0 = time.time()
        top, dev = max(self.sizes(max_seqs)), self.device
        width = -(-max_len // self.page_size)
        self.g_ids = torch.zeros(top, dtype=torch.long, device=dev)
        self.g_pos = torch.zeros(top, dtype=torch.long, device=dev)
        self.g_slots = torch.zeros(top, dtype=torch.long, device=dev)
        self.g_pages = torch.zeros(top, width, dtype=torch.int32, device=dev)
        self.g_ctx = torch.ones(top, dtype=torch.int32, device=dev)
        shared = None
        for bs in reversed(self.sizes(max_seqs)):   # biggest first , the rest reuse its memory
            lay = Layout(slots=self.g_slots[:bs], pages=self.g_pages[:bs], ctx=self.g_ctx[:bs],
                         q_off=None, k_off=None, q_lens=[1] * bs, ctx_lens=[1] * bs, decode=True)
            body = lambda: F.linear(self.trunk(self.g_ids[:bs], self.g_pos[:bs], lay, dense=True).float(), self.head)
            recording, warm = torch.cuda.CUDAGraph(), torch.cuda.Stream()
            warm.wait_stream(torch.cuda.current_stream())   # one eager run first , off the main stream
            with torch.cuda.stream(warm):
                body()
            torch.cuda.current_stream().wait_stream(warm)
            with torch.cuda.graph(recording, pool=shared):
                logits = body()
            shared = recording.pool()
            self.graphs[bs] = (recording, logits)
        torch.cuda.synchronize()
        print(f"[infer] {len(self.graphs)} decode graphs captured in {time.time() - t0:.1f}s", flush=True)

    def replay(self, work):
        n = len(work)
        bs = min(s for s in self.graphs if s >= n)
        ps = self.page_size
        ids = [w.seq.ids[w.start] for w in work]
        pos = [w.start for w in work]
        slots = [w.seq.pages[t // ps] * ps + t % ps for w, t in zip(work, pos)]
        table = torch.zeros(bs, self.g_pages.shape[1], dtype=torch.int32)
        for r, w in enumerate(work):
            table[r, :len(w.seq.pages)] = torch.tensor(w.seq.pages, dtype=torch.int32)
        self.g_pages[:bs].copy_(table)
        pad = bs - n
        self.g_ids[:bs] = torch.tensor(ids + [0] * pad)
        self.g_pos[:bs] = torch.tensor(pos + [0] * pad)
        self.g_slots[:bs] = torch.tensor(slots + [0] * pad)    # padding writes into page 0
        self.g_ctx[:bs] = torch.tensor([p + 1 for p in pos] + [1] * pad, dtype=torch.int32)
        recording, logits = self.graphs[bs]
        recording.replay()
        return logits[:n].clone()
