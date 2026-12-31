# build-Nano-Mai-thinking-1

A from-scratch, nano-scale reimplementation of Microsoft AI's **MAI-Thinking-1** training stack, covering:
- pretraining
- RLHF (SFT → reward model → PPO)
- a vLLM-style inference engine
- a synchronous RL system in the style of Baseten's RL infrastructure

Everything is written in plain PyTorch and is small enough for one rented GPU, or a laptop for the 1M-parameter version.

## Contents

| Part | Where | What |
|---|---|---|
| **Model** | `src/model.py` | MAI architecture at ~55.7M params (45.1M active per token) |
| **Pretraining** | `src/train.py` | SlimPajama-6B, ~1B tokens, following Karpathy's build-nanogpt recipe |
| **RLHF** | `src/sft.py`, `src/reward_model.py`, `src/ppo.py`, `src/rlhf_heads.py` | SFT → reward model → PPO on SST-2, adapted from Ashwani Kumar's RLHF notebooks |
| **Inference** | `src/serve.py` | tinyserve: paged KV cache with prefix caching, continuous batching, chunked prefill, FlashAttention with sliding windows, CUDA graphs, OpenAI-style API. Adapted from Priyam Mazumdar's tinyserve |
| **RL system** | `nano_rl/` | the whole pipeline at 1M params plus a Baseten-style RL loop: orchestrator, tinyserve, Docker sandbox, reward-model judge, PPO / GRPO trainer. See [`nano_rl/README.md`](nano_rl/README.md) |

## Model architecture (`src/model.py`)

The paper's structure, with the counts scaled down:

| | MAI-Thinking-1 (paper) | this repo |
|---|---|---|
| attention | GQA, 5 local (sliding window) : 1 global | same; window 512, 4 query / 2 KV heads, head_dim 128 |
| positions | RoPE on local layers, NoPE on global | same (RoPE θ = 10k) |
| norms | RMSNorm before and after every sublayer, QK-norm | same; the attention post-norm gain starts at zero |
| FFN | SwiGLU; layer 0 dense, then LatentMoE | same; 8 experts, top-2, router in fp32, GShard load-balancing loss |
| vocab | 200k | GPT-2 tiktoken, padded to 50,304 |
| size | — | 12 layers, width 512, ~55.7M total / 45.1M active params |

**Training** (`src/train.py`):
- bf16 autocast; the MoE router stays in true fp32
- `torch.compile`
- AdamW β = (0.95, 0.925) with separate weight-decay groups
- learning rate: warmup, then cosine decay from 2e-4 to 2e-5
- 524,288-token batches with gradient accumulation, 1,907 steps (~1B tokens, ~20 tokens per parameter)
- streamed data, with full resume from checkpoints

## nano_rl: the RL system at 1M parameters

The same MAI architecture at **974k parameters** with a byte-level tokenizer runs the whole pipeline on a MacBook:

| Stage | Result |
|---|---|
| pretraining (TinyStories, ~2.5 h) | val loss 5.61 → 0.662 nats/byte |
| SFT / reward model | SST-2 loss 2.49 → 1.32; reward model 77.8% accurate |
| PPO (RLHF) | reward-model score +0.04 → +0.45 |

On top of that sits a **synchronous RL loop**. Each cycle:
1. starts tinyserve with policy v_k
2. verifies it is really serving v_k
3. the orchestrator collects rollouts (rollout state machine, validation of every inference result, bounded concurrency)
4. a locked-down Docker sandbox and a reward-model judge score them, after a pre-run reward audit
5. publishes the batch with a hash, then stops tinyserve
6. PPO or GRPO trains on the batch
7. saves v_{k+1} and repeats

Held-out evaluation and reward-hacking alarms run every cycle. The run stops automatically on repeated alarms or too much drift, and keeps the best clean checkpoint.

**What the experiments showed** (details in [`nano_rl/README.md`](nano_rl/README.md)):
- A word-count reward was **hacked**: by the end of a 60-cycle run, "the best" appeared in 62% of replies.
- A self-adjusting KL penalty caused a **value-loss blow-up** (1.3 → 68,000) that turned the policy into gibberish. Fixed by detaching the value head and clipping its loss.
- With a harder reward plus a second judge, a longer run first improved, then **hacked the judge itself** ("film" in ~70% of replies). The alarms caught it; with the new stop rule, the best clean policy is kept.
- **GRPO** (group-relative advantages, no value head) learned ~3-7x more than PPO under the same judges, without hacking. With fixed prompts it slowly overfit them. Drawing **fresh prompts every cycle from a 1,000-prompt pool**, as Baseten does with its task pool, fixed that: the run **converged** to a flat held-out reward (~+0.70 for 250 cycles) with no train vs held-out gap and 0 alarms.
- Every run now starts with a **reward audit** adapted from Baseten's GLM 5.3 verifier checks: a good answer must earn reward, and empty, unfinished and repeated-word answers must not.
- Logprobs from the inference server match the trainer to ~1e-5 on CPU. On Apple's MPS GPU they differ by up to ~1.9, because small rounding differences flip the MoE router's expert choice.

## Layout

```
src/            55.7M MAI: model, pretraining, RLHF, tinyserve
nano_rl/        1M MAI and the RL system (orchestrator, sandbox, grader, trainer, cycle runner)
scripts/        plot_loss.py
configs/        early planning config (the live config is MAIConfig in src/model.py)
```

## Quick start

```bash
pip install -r requirements.txt

# 55.7M model (GPU)
python src/train.py                                   # pretraining , checkpoints to log/latest.pt
python src/sft.py && python src/reward_model.py && python src/ppo.py
python src/serve.py serve --model log/sft_model.pt    # OpenAI-style server on :8000

# 1M model + RL system (laptop)
cd nano_rl && cat README.md
```

## Credits

- Architecture: the MAI-Thinking-1 technical report (Microsoft AI).
- Training recipe: Andrej Karpathy's build-nanogpt.
- RLHF: Ashwani Kumar's notebooks.
- Inference engine design: Priyam Mazumdar's tinyserve.
- RL system design: Baseten's write-up and talk on sizing RL runs.

This is an independent learning project, not affiliated with any of them.
