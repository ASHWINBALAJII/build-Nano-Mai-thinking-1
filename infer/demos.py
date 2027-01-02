"""
two small walkthroughs that need no checkpoint

    pages_demo()      the page pool through a few requests: chunked prompt , decode ,
                      a shared prefix , recycling , and running out of pages
    attention_check() one packed step with scattered pages against plain dense attention
"""
import torch
import torch.nn.functional as F

from .attention import HAVE_FLASH, Layout, attend_flash, attend_reference, store
from .pages import PagePool
from .records import Sampling, Seq


def pages_demo():
    pool = PagePool(n_pages=8, size=4)

    def show(title, *seqs):
        print(f"\n-- {title}")
        print(f"   idle (recycled first -> last): {list(pool.idle)}")
        print(f"   holders per page:              {pool.refs}")
        print(f"   pages with a prefix key:       {[p for p, k in enumerate(pool.key_of) if k is not None]}")
        for s in seqs:
            print(f"   {s.sid}: {len(s.ids)} tokens , {s.done_kv} in cache , pages {s.pages}")

    def feed(s, n):   # pretend the model ran n more tokens of s
        assert pool.grow(s, s.done_kv + n)
        s.done_kv += n
        pool.publish(s)

    show("empty pool , page 0 is kept back for padding")

    a = Seq("a", [5, 6, 7, 8, 9, 10], Sampling(), 0)
    feed(a, 4)
    show("a: first 4 prompt tokens (budget was 4) , page fills and gets a key", a)
    feed(a, 2)
    show("a: rest of the prompt , second page half full so no key yet", a)
    for t in (11, 12):
        a.ids.append(t)
        feed(a, 1)
    show("a: two decoded tokens fill page 2 , it gets a key too", a)

    b = Seq("b", [5, 6, 7, 8, 40, 41], Sampling(), 0)
    hits = pool.lookup(b)
    assert pool.grow(b, len(hits) * pool.size + 2, hits)
    b.done_kv = len(b.ids)
    pool.publish(b)
    show(f"b: starts like a , borrows page {hits} and only computes 2 tokens", a, b)

    c = Seq("c", list(a.ids), Sampling(), 0)
    print(f"\n   c = exactly a's 8 tokens -> borrows {pool.lookup(c)} , not both pages: "
          f"the last token still has to run so we get its logits")

    pool.release(a)
    show("a done: page 2 goes idle but keeps its key , page 1 still held by b", b)

    d = Seq("d", list(range(100, 120)), Sampling(), 0)
    feed(d, 20)
    show("d needs 5 pages , takes every idle one , a's old page 2 is recycled", b, d)

    e = Seq("e", [1, 2, 3], Sampling(), 0)
    print(f"\n   e: grow with no idle pages -> {pool.grow(e, 3)} , nothing changed: pages {e.pages}")


def attention_check(device):
    torch.manual_seed(0)
    dt = torch.float32 if device == "cpu" else torch.bfloat16
    heads, kv_heads, d = 4, 2, 128
    size = 256 if HAVE_FLASH and device == "cuda" else 16
    scale = d ** -0.5
    cases = [("decode", 1, 600), ("new prompt", 5, 0), ("prompt chunk", 40, 700)]   # name , new tokens , already cached

    lens = [n + c for _, n, c in cases]
    need = [-(-n // size) for n in lens]
    total = 1 + sum(need)
    shuffled = (torch.randperm(total - 1) + 1).tolist()
    k_cache = torch.zeros(total, size, kv_heads, d, device=device, dtype=dt)
    v_cache = torch.zeros_like(k_cache)
    tables, slots, used = [], [], 0
    qs, ks, vs = ([] for _ in range(3))
    for (_, n, c), m in zip(cases, need):
        pg = shuffled[used:used + m]
        used += m
        tables.append(pg)
        where = [pg[t // size] * size + t % size for t in range(n + c)]
        k = torch.randn(n + c, kv_heads, d, device=device, dtype=dt)
        v = torch.randn(n + c, kv_heads, d, device=device, dtype=dt)
        old = torch.tensor(where[:c], device=device, dtype=torch.long)
        store(k_cache, v_cache, k[:c], v[:c], old)   # context written by earlier steps
        qs.append(torch.randn(n, heads, d, device=device, dtype=dt))
        ks.append(k)
        vs.append(v)
        slots += where[c:]
    width = max(need)
    q_lens = [n for _, n, _ in cases]
    offs = lambda xs: torch.tensor([0] + torch.tensor(xs).cumsum(0).tolist(), dtype=torch.int32, device=device)
    lay = Layout(slots=torch.tensor(slots, device=device),
                 pages=torch.tensor([t + [0] * (width - len(t)) for t in tables], dtype=torch.int32, device=device),
                 ctx=torch.tensor(lens, dtype=torch.int32, device=device), q_off=offs(q_lens), k_off=offs(lens),
                 q_lens=q_lens, ctx_lens=lens, decode=False)
    q = torch.cat(qs)
    store(k_cache, v_cache, torch.cat([k[c:] for k, (_, _, c) in zip(ks, cases)]),
          torch.cat([v[c:] for v, (_, _, c) in zip(vs, cases)]), lay.slots)

    print(f"one step , {len(cases)} sequences , {q.shape[0]} query tokens , pages of {size}")
    for (name, n, c), t in zip(cases, tables):
        print(f"   {name:13} new {n:3}  cached {c:4}  pages {t}")
    for window in (0, 512):
        got = attend_reference(q, k_cache, v_cache, lay, scale, window)
        worst, at = 0.0, 0
        for (_, n, c), k, v in zip(cases, ks, vs):
            L = n + c
            ok = torch.ones(L, L, dtype=torch.bool, device=device).tril()
            if window:
                ok &= ~torch.ones(L, L, dtype=torch.bool, device=device).tril(-window)
            full_q = torch.zeros(L, heads, d, device=device, dtype=dt)
            full_q[c:] = q[at:at + n]
            want = F.scaled_dot_product_attention(full_q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1),
                                                  attn_mask=ok, scale=scale, enable_gqa=True).transpose(0, 1)[c:]
            worst = max(worst, (got[at:at + n].float() - want.float()).abs().max().item())
            at += n
        line = f"   {'global' if not window else 'local , window 512':18} paged vs dense max diff {worst:.2e}"
        if HAVE_FLASH and device == "cuda":
            fl = attend_flash(q, k_cache, v_cache, lay, scale, window)
            line += f" , flash vs torch {(fl.float() - got.float()).abs().max().item():.2e}"
        print(line)
