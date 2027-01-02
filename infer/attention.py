"""
attention over the paged cache

all sequences of a step are packed into one flat row of tokens. the layout says where each
sequence's queries start , how much context it has and which pages hold that context.

two ways to run it:
  reference  plain torch , gathers each sequence's pages back into one tensor and calls sdpa.
             slow (python loop per sequence) but runs anywhere and is easy to check
  flash      flash-attn kernels that read the pages directly (cuda only , page size multiple of 256)

local layers only look at the last `window` tokens (the token itself included) , global ones see all.
"""
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

try:
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
    HAVE_FLASH = True
except ImportError:
    HAVE_FLASH = False


@dataclass
class Layout:
    slots: torch.Tensor      # (N,) where each new token's k/v goes in the flattened cache
    pages: torch.Tensor      # (B, P) int32 page table per sequence , padded with page 0
    ctx: torch.Tensor        # (B,) int32 context length per sequence after this step
    q_off: torch.Tensor      # (B+1,) int32 where each sequence's queries start
    k_off: torch.Tensor      # (B+1,) int32 same for the context
    q_lens: list[int]        # cpu copies for the reference path
    ctx_lens: list[int]
    decode: bool             # every sequence brings exactly one token
    memo: dict = field(default_factory=dict)   # masks / page lists , built once per step , reused by every layer


def store(k_cache, v_cache, k, v, slots):
    # k_cache: (pages, page_size, kv_heads, head_dim) , k: (N, kv_heads, head_dim)
    k_cache.view(-1, *k_cache.shape[2:]).index_copy_(0, slots, k)
    v_cache.view(-1, *v_cache.shape[2:]).index_copy_(0, slots, v)


def visible(n_q: int, n_ctx: int, window: int, device) -> torch.Tensor:
    # (n_q, n_ctx) bool , query i sits at position n_ctx - n_q + i
    qp = torch.arange(n_ctx - n_q, n_ctx, device=device)[:, None]
    kp = torch.arange(n_ctx, device=device)[None, :]
    ok = kp <= qp
    if window:
        ok &= kp > qp - window
    return ok


def attend_reference(q, k_cache, v_cache, lay: Layout, scale: float, window: int):
    size = k_cache.shape[1]
    parts, at = [], 0
    for b, (n_q, n_ctx) in enumerate(zip(lay.q_lens, lay.ctx_lens)):
        if (b, window) not in lay.memo:
            lay.memo[b, window] = (lay.pages[b, :-(-n_ctx // size)].long(), visible(n_q, n_ctx, window, q.device))
        used, mask = lay.memo[b, window]
        keys = k_cache[used].flatten(0, 1)[:n_ctx].transpose(0, 1)    # (kv_heads, n_ctx, d)
        vals = v_cache[used].flatten(0, 1)[:n_ctx].transpose(0, 1)
        qb = q[at:at + n_q].transpose(0, 1)                            # (heads, n_q, d)
        o = F.scaled_dot_product_attention(qb, keys, vals, attn_mask=mask, enable_gqa=True, scale=scale)
        parts.append(o.transpose(0, 1))
        at += n_q
    return torch.cat(parts)


def attend_flash(q, k_cache, v_cache, lay: Layout, scale: float, window: int):
    # flash counts the window as (left , right) around the query , left = window - 1 keeps the
    # same tokens as the training mask
    win = (window - 1, 0) if window else (-1, -1)
    if lay.decode:   # also the path the cuda graphs capture , no python ints that change per step
        o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache, cache_seqlens=lay.ctx,
                                    block_table=lay.pages, softmax_scale=scale, causal=True, window_size=win)
        return o.squeeze(1)
    return flash_attn_varlen_func(q, k_cache, v_cache, cu_seqlens_q=lay.q_off, cu_seqlens_k=lay.k_off,
                                  max_seqlen_q=max(lay.q_lens), max_seqlen_k=max(lay.ctx_lens),
                                  softmax_scale=scale, causal=True, window_size=win, block_table=lay.pages)
