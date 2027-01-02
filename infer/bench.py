"""
offline benchmark , same weights and prompts three ways:

    naive          fixed batches in arrival order , no kv cache (the whole sequence is rerun for
                   every new token) , a batch is done only when its longest row is
    engine         continuous batching over the paged cache , chunked prefill , cuda graphs
    engine+prefix  same , and the system prompt every request shares is computed once

prompts are real instructions (alpaca + dolly) , the same number from each length bin ,
all behind one shared system prompt , all there at t = 0 , greedy.
"""
import gc
import random
import time
from itertools import pairwise

import numpy as np
import torch

from .engine import InferenceEngine, Settings, read_checkpoint
from .records import Sampling


def system_prompt(tok, rows, n_tokens, seed):
    # worked examples stacked until the prompt is long enough , content doesnt matter
    rng = random.Random(seed * 7 + 3)
    text = "Reply to each request briefly and accurately. Some earlier replies:\n"
    while len(tok.encode(text)) < n_tokens:
        r = rows[rng.randrange(len(rows))]
        text += f"\nQ: {(r['instruction'] + ' ' + (r['input'] or '')).strip()}\nA: {r['output']}\n"
    return text


def prompt_set(tok, n, edges, seed, prefix_tokens):
    from datasets import load_dataset
    # hub dataset , the column that holds extra context , glue between instruction and context
    sources = [("tatsu-lab/alpaca", "input", ""), ("databricks/databricks-dolly-15k", "context", " ")]
    pool, alpaca = [], None
    for hub, extra, glue in sources:
        rows = load_dataset(hub, split="train")
        alpaca = alpaca or rows            # the system prompt is built from the first one
        pool += [r["instruction"] + glue + (r[extra] or "") for r in rows]
    sys_text = system_prompt(tok, alpaca, prefix_tokens, seed) if prefix_tokens else ""
    with_sys = lambda t: [tok.eot] + tok.encode(sys_text + "\n\n" + t if sys_text else t)
    bare = [1 + len(tok.encode(t)) for t in pool]   # bins go by the request itself , not the system prompt
    names = ["short", "medium", "long", "xlong"][:len(edges) - 1]
    pick_rng = random.Random(seed)
    chosen = []
    for b, ((lo, hi), name) in enumerate(zip(pairwise(edges), names)):
        want = n // len(names) + (b < n % len(names))
        fits = [i for i, m in enumerate(bare) if lo <= m < hi]
        if len(fits) < want:
            raise ValueError(f"bin {name} [{lo} , {hi}) has only {len(fits)} prompts")
        chosen += [(name, i) for i in pick_rng.sample(fits, want)]
    pick_rng.shuffle(chosen)
    return [name for name, _ in chosen], [with_sys(pool[i]) for _, i in chosen], names


@torch.inference_mode()
def naive_run(model, prompts, max_tokens, batch, eot, ignore_eos, device):
    made, finished_at = [0] * len(prompts), [0.0] * len(prompts)
    began = time.perf_counter()
    for lo in range(0, len(prompts), batch):
        rows = [list(p) for p in prompts[lo:lo + batch]]
        start = [len(r) for r in rows]
        alive = [True] * len(rows)
        for _ in range(max_tokens):
            width = max(map(len, rows))
            x = torch.tensor([r + [eot] * (width - len(r)) for r in rows], device=device)   # right pad , causal so harmless
            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                logits, _, _ = model(x)
            nxt = logits[torch.arange(len(rows)), torch.tensor([len(r) - 1 for r in rows])].argmax(-1).tolist()
            for j, t in enumerate(nxt):
                if alive[j]:
                    rows[j].append(t)
                    alive[j] = ignore_eos or t != eot
            if not any(alive):
                break
        if device == "cuda":
            torch.cuda.synchronize()
        now = time.perf_counter() - began
        for j, r in enumerate(rows):
            made[lo + j], finished_at[lo + j] = len(r) - start[j], now
    return made, finished_at


def engine_run(engine, prompts, max_tokens, ignore_eos):
    sp = Sampling(temperature=0.0, max_tokens=max_tokens, ignore_eos=ignore_eos)
    sids = [engine.submit(p, sp) for p in prompts]
    got = {}
    began = time.perf_counter()
    while engine.busy():
        for u in engine.advance():
            if u.finished:
                got[u.sid] = (len(u.out_ids), time.perf_counter() - began, u.n_cached)
    return [got[s][0] for s in sids], [got[s][1] for s in sids], [got[s][2] for s in sids]


def tidy(device):
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def run_bench(a, base: dict, tok):
    import pandas as pd
    from model import MAI
    edges = [int(e) for e in a.bench_bins.split(",")]
    bins, prompts, names = prompt_set(tok, a.bench_num_prompts, edges, a.seed, a.bench_prefix_tokens)
    n, n_in = len(prompts), sum(map(len, prompts))
    print(f"[bench] {n} prompts , {n_in:,} prompt tokens , up to {a.bench_max_tokens} new each , "
          f"{'fixed length' if a.ignore_eos else 'stop at eot'} , shared system prompt of about {a.bench_prefix_tokens} tokens")
    for name in names:
        ls = [len(p) for b, p in zip(bins, prompts) if b == name]
        print(f"   {name:6} {len(ls):4} prompts , mean {sum(ls) / len(ls):7.1f} tokens with the system prompt")
    if max(map(len, prompts)) + a.bench_max_tokens > base["max_len"]:
        raise ValueError("longest prompt + bench max tokens is past --max-model-len")

    st = Settings(**base).settle()
    rows = {}
    print(f"\n[bench] naive , batches of {a.bench_static_batch_size} ...", flush=True)
    conf, sd = read_checkpoint(st.ckpt)
    model = MAI(conf)
    model.load_state_dict(sd, strict=False)
    model.to(st.device).eval()
    naive_run(model, prompts[:2], 2, 2, tok.eot, a.ignore_eos, st.device)   # warm up
    t = time.perf_counter()
    made, fin = naive_run(model, prompts, a.bench_max_tokens, a.bench_static_batch_size, tok.eot, a.ignore_eos, st.device)
    rows["naive , no kv cache"] = (time.perf_counter() - t, made, fin, [0] * n)
    del model, sd
    tidy(st.device)

    for share in (False, True):
        label = "engine + prefix cache" if share else "engine"
        print(f"[bench] {label} ...", flush=True)
        eng = InferenceEngine(Settings(**{**base, "prefix_cache": share}), tok)
        eng.generate([eng.encode("Warm up run.")] * 2, Sampling(temperature=0.0, max_tokens=4))   # not the system prompt
        t = time.perf_counter()
        made, fin, cached = engine_run(eng, prompts, a.bench_max_tokens, a.ignore_eos)
        rows[label] = (time.perf_counter() - t, made, fin, cached)
        del eng
        tidy(st.device)

    summary = pd.DataFrame({
        label: {"wall s": w, "req/s": n / w, "out tok/s": sum(m) / w, "all tok/s": (n_in + sum(m)) / w,
                "p50 done s": np.percentile(f, 50), "p90 done s": np.percentile(f, 90),
                "cached %": 100 * sum(c) / n_in}
        for label, (w, m, f, c) in rows.items()}).T
    print("\n" + summary.round(2).to_string())
