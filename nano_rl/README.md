# nano_rl

A 1M-parameter MAI model plus a small RL system around it: rollout orchestration, inference, sandboxed rewards and trajectory storage. The system design follows Baseten's talk on sizing RL runs. Everything runs on a laptop (Apple Silicon or CPU).

The model is the same MAI architecture as `../src/model.py`, scaled down:

| | |
|---|---|
| params | 974,336 |
| layers | 6 (5 local sliding-window + 1 global, NoPE on global) |
| width / heads | 128, 4 query heads / 2 KV heads, head_dim 32 |
| MoE | layers 1, 3, 5: 8 experts, top-2, latent experts |
| tokenizer | byte-level (256 bytes + EOT, vocab 264) |
| context | 256 bytes, local window 128 |

## Pipeline

```
pretrain (TinyStories) -> SFT (SST-2) -> reward model (SST-2) -> PPO
                                     \-> RL system: orchestrator + tinyserve + sandbox
```

| File | What it does |
|---|---|
| `tokenizer.py` | byte-level tokenizer |
| `model.py` | MAI model (copy of `../src/model.py`, so this folder runs on its own) |
| `train_1m.py` | pretraining on TinyStories |
| `sft.py`, `reward_model.py`, `ppo.py`, `rlhf_heads.py` | SFT -> reward model -> PPO on SST-2 |
| `run_rlhf.sh` | runs the three RLHF steps in order |
| `serve.py` | tinyserve: paged KV cache, continuous batching, OpenAI-style API, plus RL fields (token ids, per-token logprobs, policy version) and pause / resume / update_weights |
| `sandbox/` | reward sandbox: stdlib HTTP server with an action allowlist, run in a locked-down Docker container |
| `orchestrator.py` | rollout controller: FSM per rollout, health checks, inference validation, sandbox calls, bounded concurrency, JSONL trajectories |
| `ppo_trainer.py` | PPO on a published trajectory batch: KL penalty against the frozen SFT model, GAE, clipped ratio, value head, optimizer state kept across cycles |
| `rl_cycle.py` | synchronous RL runner: start tinyserve -> rollouts -> publish batch -> stop tinyserve -> PPO -> save v_k+1 -> restart and verify |

## Results (MacBook Air, Apple Silicon)

| Stage | Time | Result |
|---|---|---|
| Pretraining, 3,000 steps x 32k bytes | ~2.5 h | val loss 5.61 -> 0.662 (nats/byte) |
| SFT | 8 min | SST-2 val loss 2.49 -> 1.32 |
| Reward model | 9 min | 77.8% val accuracy |
| PPO, 250 steps | 2 h | reward model score +0.04 (SFT) -> +0.45 (PPO) |

## RL system

```
            tasks
              |
      +---------------+   /v1/completions (logprobs, token ids, policy version)   +-----------+
      | orchestrator  | --------------------------------------------------------> | tinyserve |
      |  (FSM +       | <-------------------------------------------------------- |           |
      |   semaphore)  |                                                           +-----------+
      |               |   POST /run {"action": "score_sentiment", "text": ...}   +-----------+
      |               | --------------------------------------------------------> |  sandbox  |
      |               | <------------- {"success", "reward", "details"} -------- |  (docker) |
      +---------------+                                                           +-----------+
              |
     trajectories/step_XXXX.jsonl
```

**Rollout FSM:** `PENDING -> GENERATING -> VALIDATING -> SANDBOX -> COMPLETED`. Any state can go to `FAILED`, and the error is kept. Illegal transitions raise an error.

**Inference validation:** before a rollout counts, the orchestrator checks that:
- token ids are valid for the vocab, and the prompt ids match the prompt
- there is exactly one finite logprob (≤ 0) per completion token
- token counts match the API `usage` block
- the text decodes from the ids
- the policy version did not change during the rollout or the phase

**Sandbox:** the harness stays in the orchestrator, so the sandbox only sees `{"action", "text"}`. Actions are allowlisted on both sides. The container runs as a non-root user with a read-only filesystem, all capabilities dropped, 128 MB of memory, a 64-process limit, and its port bound to 127.0.0.1.

**Trajectory** (one JSON line per rollout): `prompt`, `completion`, `prompt_ids`, `completion_ids`, `response_mask`, `old_logprobs`, `reward`, `sandbox_details`, `policy_version`, `state`, `error`, `history` (state timestamps).

**Synchronous RL hooks:** the cycle is generate rollouts -> `POST /admin/pause` -> train -> `POST /admin/update_weights` (bumps the policy version) -> `POST /admin/resume`.

## Synchronous RL cycle (`rl_cycle.py`)

```
start tinyserve (v_k) -> verify v_k -> rollouts + sandbox rewards -> publish batch (manifest + sha256)
      ^                                                                        |
      |                                                                 stop tinyserve
      |                                                                        v
restart with v_k+1 <------ save policy_v{k+1}.pt + trainer_state.pt <------ PPO on the batch
```

Inference and training never overlap, so every batch is exactly on-policy. Each cycle checks that:
- tinyserve reports version k and has loaded `policy_v{k}.pt`
- its logprobs match the trainer's v_k weights (max diff < 1e-3, ~1e-5 in practice)
- after an update, it is no longer serving the previous weights
- every trajectory in the batch is from v_k
- the batch file's sha256 matches the published manifest

Each run writes `runs/<name>/checkpoints/`, `trajectories/`, `batches/` and `metrics.jsonl`. It resumes from the newest version.

**Result** (60 cycles, 8 tasks x 8 rollouts, CPU, ~3.5 s per cycle, ~3.5 min total): the mean sandbox reward went from **+0.05 to ~+0.88**, with tinyserve vs trainer logprob mismatch ~2e-5 every cycle.

**Two findings:**
- **Every weight changes every step** (100%, with Adam). Delta weight sync pays off at large scale (Baseten quotes ~2%), but not for a tiny model trained with Adam.
- **Reward hacking:** the policy learned that "the best" scores well with a word-list reward. For example, "i thought the story was because of the best of the best great s...". The sandbox reward is what the model optimizes, so it has to be robust.

## Run

```bash
cd nano_rl
python train_1m.py                     # pretraining -> log/latest.pt
./run_rlhf.sh                          # sft -> reward model -> ppo

# RL system
python serve.py serve --model log/sft_model.pt --device cpu &   # tinyserve on :8000
./sandbox/run_sandbox.sh &                                      # sandbox on :8100 (docker, falls back to a local process)
python orchestrator.py --attempts 4 --concurrency 8 --max-completion-tokens 40

# full synchronous RL loop (manages tinyserve itself , sandbox must be up)
python rl_cycle.py --cycles 60
```

Docker on macOS without Docker Desktop: `brew install colima docker && colima start`.

## Notes

- **Inference / training logprob mismatch.** On CPU, tinyserve's logprobs match the training model to ~1e-5. On the Apple GPU (MPS), even the plain fp32 model differs from CPU by up to ~1.9 nats on some tokens. Small numerical differences flip the MoE router's top-2 choice, and a different expert gives a very different output. For RL, run inference and training on the same device, or have the trainer recompute old logprobs.
- The sentiment sandbox is a word-list scorer: +1 if more positive than negative words, -1 if more negative, 0 otherwise. It doesn't handle negation ("not happy" scores +1).
