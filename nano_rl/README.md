# nano_rl

A tiny version of the MAI model plus the RL system around it: rollout orchestration, inference, sandboxed rewards and trajectory storage. The system design follows Baseten's talk on sizing RL runs. The full model was trained on an A100 GPU. This tiny version runs on a laptop (Apple Silicon or CPU) to show how the whole system looks and to make every experiment cheap to rerun. All results below come from the tiny version.

The model is the same MAI architecture as `../src/model.py`, scaled down:

| | |
|---|---|
| layers | 6 (5 local sliding-window + 1 global, NoPE on global) |
| width / heads | 128, 4 query heads / 2 KV heads, head_dim 32 |
| MoE | layers 1, 3, 5: 8 experts, top-2, latent experts |
| tokenizer | byte-level (256 bytes + EOT, vocab 264) |
| context | 256 bytes, local window 128 |

## Pipeline

```
pretrain (TinyStories) -> SFT (SST-2) -> reward model (SST-2) -> PPO
                                     \-> RL system: orchestrator + inference server + sandbox
```

| File | What it does |
|---|---|
| `tokenizer.py` | byte-level tokenizer |
| `model.py` | MAI model (copy of `../src/model.py`) |
| `train_tiny.py` | pretraining on TinyStories |
| `sft.py`, `reward_model.py`, `ppo.py`, `rlhf_heads.py` | SFT -> reward model -> PPO on SST-2 |
| `run_rlhf.sh` | runs the three RLHF steps in order |
| `serve.py` | starts the inference engine from `../infer` with the byte tokenizer: paged KV cache, prefix caching, continuous batching, OpenAI-style API, plus RL fields (token ids, per-token logprobs, policy version) and pause / resume / update_weights |
| `sandbox/` | reward sandbox: stdlib HTTP server with an action allowlist, run in a locked-down Docker container |
| `orchestrator.py` | rollout controller: FSM per rollout, health checks, inference validation, sandbox calls, bounded concurrency, JSONL trajectories |
| `ppo_trainer.py` | PPO on a published trajectory batch: adaptive KL penalty against the frozen SFT model, GAE, clipped ratio and clipped value loss, value head on a detached trunk, optimizer state kept across cycles |
| `grader.py` | second judge: the trained reward model scores each rollout batch inside the orchestrator |
| `rl_cycle.py` | synchronous RL runner: start the inference server -> rollouts -> publish batch -> stop it -> PPO -> save v_k+1 -> restart and verify |

## Results (tiny version, on a laptop)

| Stage | Time | Result |
|---|---|---|
| Pretraining, 3,000 steps x 32k bytes | about 2.5 h | val loss 5.61 -> 0.662 (nats/byte) |
| SFT | 8 min | SST-2 val loss 2.49 -> 1.32 |
| Reward model | 9 min | 77.8% val accuracy |
| PPO, 250 steps | 2 h | reward model score +0.04 (SFT) -> +0.45 (PPO) |

## RL system

```
            tasks
              |
      +---------------+   /v1/completions (logprobs, token ids, policy version)   +-----------+
      | orchestrator  | --------------------------------------------------------> | inference |
      |  (FSM +       | <-------------------------------------------------------- |           |
      |   semaphore)  |                                                           +-----------+
      |               |   POST /run {"action": "score_sentiment", "text": ...}   +-----------+
      |               | --------------------------------------------------------> |  sandbox  |
      |               | <------------- {"success", "reward", "details"} -------- |  (docker) |
      +---------------+                                                           +-----------+
              |
     trajectories/step_XXXX.jsonl
```

**Rollout FSM:** `PENDING -> GENERATING -> VALIDATING -> SANDBOX -> GRADING -> COMPLETED`. `GRADING` is the reward-model judge, which scores the whole batch at once. Any state can go to `FAILED`, and the error is kept. Illegal transitions raise an error.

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
start inference (v_k) -> verify v_k -> rollouts + sandbox rewards -> publish batch (manifest + sha256)
      ^                                                                        |
      |                                                                 stop inference
      |                                                                        v
restart with v_k+1 <------ save policy_v{k+1}.pt + trainer_state.pt <------ PPO on the batch
```

Inference and training never overlap, so every batch is exactly on-policy. Each cycle checks that:
- the inference server reports version k and has loaded `policy_v{k}.pt`
- its logprobs match the trainer's v_k weights (max diff < 1e-3, about 1e-5 in practice)
- after an update, it is no longer serving the previous weights
- every trajectory in the batch is from v_k
- the batch file's sha256 matches the published manifest

Each run writes `runs/<name>/checkpoints/`, `trajectories/`, `batches/` and `metrics.jsonl`. It resumes from the newest version.

**Result** (60 cycles, 8 tasks x 8 rollouts, CPU, about 3.5 s per cycle, about 3.5 min total): the mean sandbox reward went from **+0.05 to about +0.88**, with inference vs trainer logprob mismatch about 2e-5 every cycle.

**Two findings:**
- **Every weight changes every step** (100%, with Adam). Delta weight sync pays off at large scale (Baseten quotes about 2%), but not for a tiny model trained with Adam.
- **Reward hacking:** the policy learned that "the best" scores well with a word-list reward. For example, "i thought the story was because of the best of the best great s...". The sandbox reward is what the model optimizes, so it has to be robust.

### Fixing reward hacking

Changes:
- **Sandbox v2:** negation handling, each positive word counted once, two distinct positive words needed for +1, and a repetition penalty.
- **Second judge:** the reward model. Final reward = 0.5 sandbox + 0.5 reward model, and repetitive text gets no positive credit.
- **Adaptive KL penalty.**
- **More prompts and longer replies:** 16 training prompts and 60-byte completions.
- **Held-out eval every cycle:** 8 prompts that are never trained on, plus alarms for vocabulary collapse, one dominant word, KL drift and gibberish. The run stops automatically if held-out KL passes `--max-kl`.

Results, averaged over the last 5 versions and scored by the same judges. Run 1 is scored on its training prompts, because it had no held-out set.

| Run | sandbox v2 | reward model | distinct words | replies with "best" | non-letter chars |
|---|---|---|---|---|---|
| SFT start (v0) | +0.08 | +0.19 | 0.91 | 6% | 3% |
| 1: word-count reward | +0.47 | +0.73 | 0.50 | 62% | 2% |
| 2: fixes, aggressive KL | +0.00 | -0.20 | 0.85 | 0% | **26%** (gibberish) |
| 3: fixes, stable value/KL | +0.06 | +0.19 | 0.81 | 11% | 2% |

- **Run 1** hacked both judges. The reward model also rates "the best of the best" as positive, which is why a stronger judge alone isn't enough.
- **Run 2** collapsed around cycle 18 through a feedback loop. The adaptive controller raised β, which made the KL rewards large. The value loss exploded (1.3 -> 68,000), and because the value head shared the model trunk, its gradients wrecked the policy. The output turned to gibberish, KL rose further, and β rose again. Fixes: a detached value head, a clipped value loss, and β capped at 1 with at most ±10% change per cycle.
- **Run 3** is stable: max value loss 19, KL about 0.35-0.45, no alarms in 60 cycles. It no longer hacks, but on held-out prompts it is also no better than SFT. With a harder reward and a strong KL penalty, the tiny model doesn't find real gains in 60 cycles.

### Longer runs, GRPO, and guarding against hacking

Engineering ideas in this section come from Baseten's and NVIDIA's public RL write-ups, scaled down to the tiny model on a laptop.

**Guards added:**
- **Reward audit before every run**, adapted from Baseten's GLM 5.3 verifier checks. The final reward must give clear credit to a known-good review, nothing to an empty or one-word reply, and nothing to repeated-word hacks. It must also score a negative review below zero. The run won't start if any check fails. The audit shows the reward model alone is fooled ("film film film..." scores +0.94); the repetition gate is what brings the final reward to 0.
- **Stop after 3 alarm cycles in a row**, and keep the **best clean checkpoint** (highest held-out reward with no alarm) as `checkpoints/best_policy.pt`.
- **GRPO** (`--algo grpo`): the baseline is the other attempts at the same prompt (advantage = (r - group mean) / group std). There's no value head. Groups where every attempt scored the same are skipped, which NVIDIA NeMo RL calls dynamic sampling. KL to SFT goes into the loss using the k3 estimator.

All runs below: 300 cycles maximum, KL target 0.35, 64 held-out samples per cycle, scored by the same judges as the table above.

| Run | Held-out sandbox v2 | Held-out reward model | Distinct words | Non-letter chars |
|---|---|---|---|---|
| 4: PPO, best clean (v38) | +0.09 | +0.26 | 0.68 | 1% |
| 4: PPO, at the KL stop (v92-96) | +0.02 | +0.12 | 0.57 | 4% |
| 5: GRPO, best clean (v33) | **+0.66** | **+0.83** | 0.69 | 3% |
| 5: GRPO, end (v295-299) | +0.36 | +0.54 | 0.84 | 5% |
| 6: GRPO + prompt pool, best clean (v32-36) | +0.81 | +0.91 | 0.57 | 2% |
| 6: GRPO + prompt pool, plateau (v100-299) | **+0.64** | **+0.74** | 0.71 | 3% |
| 6: GRPO + prompt pool, end (v295-299) | +0.56 | +0.69 | 0.72 | 3% |

- **Run 4 (PPO, 300 cycles)** improved until about cycle 50. Then it **hacked the second judge**: the reward model likes "film", which ended up in 60-70% of replies. Distinct words fell from 0.86 to 0.56, and 43 alarms fired. At cycle 97 the held-out KL passed 1.5 and the run stopped itself. Under the new rule (3 alarms in a row), it would have stopped at cycle 59 with v38 as the best clean policy.
- **Run 5 (GRPO, 16 fixed prompts)** learned much faster and **never set off an alarm in 300 cycles**. Its best clean policy (v33) is about 7x PPO's best on the sandbox judge and 3x on the reward model, with varied positive wording. For example: "this sequel is struck of good fun and worth seeing humor with solid and cr...". After about cycle 100 the held-out reward slowly declined while training reward held up (+0.62 vs +0.46 by the end). The model was fitting its 16 training prompts and generalizing worse. The adaptive KL kept tightening (β 0.08 -> 0.52) and pulled it back toward SFT.
- **Fix for run 5's overfitting** (`--prompt-pool`): Baseten picks each step's tasks from a large task pool. We do the same at our scale, drawing 16 fresh prompts per cycle from 1,000 SST-2 review openings (`prompts/train_pool.json`). The held-out prompts are excluded from the pool.
- **Run 6 (GRPO + prompt pool) converged.** Held-out reward rose to about +0.70 by cycle 50 and then **stayed flat for 250 cycles**: +0.71, +0.70, +0.68, +0.69, +0.65 in 50-cycle windows, varying by only about 0.05 within each window. KL held at the 0.35 target and vocabulary stayed steady (distinct words about 0.71). The **train vs held-out gap disappeared**: run 5 ended with training reward 0.14 *above* held-out, run 6 stayed within 0.04. There were **0 alarms in 300 cycles**. A typical held-out reply at v200: "this sequel is solid and perfect that special satisfievool comedy has a po...". The wording is positive and varied but the grammar is broken, which is about as good as a model this tiny gets.
- **Caveat on best-checkpoint selection:** the "best clean" pick (v34, held-out +0.87) came from an early spike where vocabulary was narrower (0.57) than on the plateau. Picking by held-out reward alone favours narrower policies. A stricter rule would also require diversity, or would average over several cycles.

## Run

```bash
cd nano_rl
python train_tiny.py                   # pretraining -> log/latest.pt
./run_rlhf.sh                          # sft -> reward model -> ppo

# RL system
python serve.py serve --model log/sft_model.pt --device cpu &   # inference server on :8000
./sandbox/run_sandbox.sh &                                      # sandbox on :8100 (docker, falls back to a local process)
python orchestrator.py --attempts 4 --concurrency 8 --max-completion-tokens 40

# full synchronous RL loop (starts and stops the inference server itself , sandbox must be up)
python rl_cycle.py --cycles 60          # reward model judge, adaptive KL, held-out eval and alarms on by default
python rl_cycle.py --algo grpo --attempts 8 --cycles 300 --kl-target 0.35 --eval-attempts 8 --prompt-pool prompts/train_pool.json
```

Docker on macOS without Docker Desktop: `brew install colima docker && colima start`.

## Notes

- **Inference / training logprob mismatch.** On CPU, the inference server's logprobs match the training model to about 1e-5. On the Apple GPU (MPS), even the plain fp32 model differs from CPU by up to about 1.9 nats on some tokens. Small numerical differences flip the MoE router's top-2 choice, and a different expert gives a very different output. For RL, run inference and training on the same device, or have the trainer recompute old logprobs.
- The sandbox is still a word-list scorer, now with negation and a repetition penalty. The reward model judge (about 78% accurate) can be fooled too, which is why there are two judges plus held-out metrics.
