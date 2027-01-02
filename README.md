# build-Nano-Mai-thinking-1

A small, from-scratch rebuild of Microsoft AI's **MAI-Thinking-1** training stack in plain PyTorch: pretraining, RLHF (SFT → reward model → PPO), an inference engine, and an RL system in the style of Baseten's.

I trained the full model on an A100 GPU, both pretraining and RLHF (PPO and GRPO). The [`nano_rl/`](nano_rl/) folder is a tiny version of the whole thing that runs on a laptop, so you can see how all the pieces fit together.

**Read it commit by commit.** I wrote the pretraining and RLHF code one piece at a time, one commit per idea (attention, MoE, bf16, the optimizer, SFT, reward model, PPO ...), so it's easier for you to follow along. Start from the [first commit](https://github.com/ASHWINBALAJII/build-Nano-Mai-thinking-1/commits/main) and move forward.

## What's inside

| Part | Where | In short |
|---|---|---|
| **Model** | `src/model.py` | the MAI architecture: GQA attention, MoE, RoPE / NoPE |
| **Pretraining** | `src/train.py` | SlimPajama, about 1B tokens, following Karpathy's build-nanogpt |
| **RLHF** | `src/sft.py`, `src/reward_model.py`, `src/ppo.py` | SFT → reward model → PPO on SST-2 movie reviews |
| **Inference** | `infer/`, `src/serve.py` | my own engine: paged KV cache with prefix caching, continuous batching, chunked prefill, CUDA graphs, OpenAI-style API |
| **RL system** | `nano_rl/` | orchestrator, inference server, Docker sandbox, reward-model judge, PPO / GRPO trainer |

## The model

Same structure as the paper, scaled down:
- **Attention:** GQA, with 5 sliding-window (local) layers for every 1 global layer
- **Positions:** RoPE on local layers, NoPE on global layers
- **Norms:** RMSNorm before and after every sublayer, plus QK-norm
- **FFN:** SwiGLU; the first layer is dense, the rest are Mixture of Experts (8 experts, top-2)
- **Training:** bf16, `torch.compile`, AdamW, warmup + cosine learning rate, gradient accumulation, full resume from checkpoints

## The RL system

The idea in one line: the model answers prompts, a sandbox scores the answers, the trainer updates the model on those scores, and it repeats. Each cycle:

1. the **inference server** loads the newest model
2. the **orchestrator** sends prompts (8 attempts each) and checks every reply: valid tokens, logprobs, model version
3. a locked-down **Docker sandbox** and a **reward model** score the replies
4. inference stops, and the **trainer** runs PPO or GRPO on the batch
5. the new model is saved and the next cycle starts

Safety nets run alongside: a reward check before each run, held-out prompts, reward-hacking alarms, an automatic stop, and the best clean checkpoint is always kept.

## What I learned

- **Reward hacking is real.** With a simple word-count reward, the model learned to write "the best" in 62% of its replies.
- **The judge can be hacked too.** The reward model liked the word "film", so PPO started putting it in about 70% of replies. The alarms caught it.
- **One bug can wreck training.** A runaway value loss (1.3 → 68,000) turned the model into gibberish, until I detached the value head and clipped its loss.
- **GRPO beat PPO**, without hacking. With fresh prompts every cycle from a pool of 1,000, it converged: the held-out reward stayed flat around +0.70 for 250 cycles.
- **Inference and training must agree.** On CPU, the inference server's logprobs match the trainer's to within 1e-5. On Apple's GPU, tiny rounding differences flip the MoE router's choice of expert and break that match.

Full details and numbers are in [`nano_rl/README.md`](nano_rl/README.md).

## Quick start

```bash
pip install -r requirements.txt

# full model (GPU)
python src/train.py                                   # pretraining , checkpoints to log/latest.pt
python src/sft.py && python src/reward_model.py && python src/ppo.py
python src/serve.py serve --model log/sft_model.pt    # OpenAI-style server on :8000
python tests/test_infer.py                            # engine checks , no checkpoint needed

# tiny version + RL system (laptop)
cd nano_rl && cat README.md
```

## Credits

- Architecture: the MAI-Thinking-1 technical report (Microsoft AI)
- Training recipe: Andrej Karpathy's [build-nanogpt](https://github.com/karpathy/build-nanogpt) (MIT), plus my own code written from the MAI-Thinking-1 technical report
- RLHF: Ashwani Kumar's [RLHF_in_notebooks](https://github.com/ash80/RLHF_in_notebooks) (MIT)
- Inference engine: my own code, the feature set is modelled on Priyam Mazumdar's [tinyserve](https://github.com/priyammaz/tinyserve)
- RL system design: Baseten's write-up and talk on sizing RL runs

License notices and the files each project covers are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

This is an independent learning project, not affiliated with any of them.
