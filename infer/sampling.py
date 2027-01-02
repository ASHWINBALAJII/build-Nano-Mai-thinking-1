"""
turning a row of logits into the next token

per row: temperature 0 = argmax , otherwise scale by temperature , keep the top_k best ,
keep the smallest set whose probability reaches top_p , then draw one.
the logprob we hand back is always from the raw (temperature 1 , unfiltered) distribution ,
that is what the rl trainer recomputes on its side.
"""
import torch


def draw(logits: torch.Tensor, settings: list, gen: torch.Generator, forced: list):
    """logits (B , V) fp32 -> picked ids , their logprobs , full log distributions"""
    B, V = logits.shape
    logp = logits.log_softmax(-1)
    picked = logits.argmax(-1)
    hot = [r for r, s in enumerate(settings) if s.temperature > 0]
    if hot:
        sub = [settings[r] for r in hot]
        on = logits.device
        rows = torch.tensor(hot, device=on)
        temp = torch.tensor([s.temperature for s in sub], device=on).unsqueeze(1)
        kth = torch.tensor([s.top_k if 0 < s.top_k < V else V for s in sub], device=on).unsqueeze(1)
        mass = torch.tensor([s.top_p for s in sub], device=on).unsqueeze(1)
        z, order = (logits[rows] / temp).sort(-1, descending=True)
        rank = torch.arange(V, device=on).unsqueeze(0)
        z = z.masked_fill(rank >= kth, float("-inf"))
        p = z.softmax(-1)
        p = p.masked_fill(p.cumsum(-1) - p >= mass, 0.0)   # mass already covered before this token
        j = torch.multinomial(p, 1, generator=gen)
        picked[rows] = order.gather(1, j).squeeze(1)
    ids = picked.tolist()
    for r, f in enumerate(forced):
        if f is not None:
            ids[r] = f
    chosen = logp.gather(1, torch.tensor(ids, device=logits.device).unsqueeze(1)).squeeze(1)
    return ids, chosen.tolist(), logp
