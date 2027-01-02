# the orchestrator , baseten style rl rollouts for the tiny MAI
# coordinates tasks , the inference server , the sandbox (reward) and trajectory storage
# every rollout is a little state machine:
#   PENDING -> GENERATING -> VALIDATING -> SANDBOX -> GRADING -> COMPLETED   (GRADING only with a grader)
#        any step can go -> FAILED (with the error kept on the trajectory)
# the harness (which action to run , how to check things) lives here , the sandbox only gets {"action", "text"}
#
# run (the server + sandbox already up):
#   python orchestrator.py --attempts 4 --concurrency 8
import argparse
import asyncio
import json
import math
import os
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum

import httpx

import tokenizer as tok


# ---------------- rollout states (the fsm) ----------------
class RolloutState(str, Enum):
    PENDING = "pending"         # made , waiting for a concurrency slot
    GENERATING = "generating"   # waiting on the server
    VALIDATING = "validating"   # checking what the server sent back
    SANDBOX = "sandbox"         # waiting on the sandbox for the reward
    GRADING = "grading"         # sandbox done , waiting for the reward model to score the batch
    COMPLETED = "completed"     # trajectory is good , trainer can use it
    FAILED = "failed"           # something broke , kept for debugging but never trained on

# the only moves allowed , anything else is a bug and raises
TRANSITIONS = {
    RolloutState.PENDING: {RolloutState.GENERATING, RolloutState.FAILED},
    RolloutState.GENERATING: {RolloutState.VALIDATING, RolloutState.FAILED},
    RolloutState.VALIDATING: {RolloutState.SANDBOX, RolloutState.FAILED},
    RolloutState.SANDBOX: {RolloutState.GRADING, RolloutState.COMPLETED, RolloutState.FAILED},
    RolloutState.GRADING: {RolloutState.COMPLETED, RolloutState.FAILED},
    RolloutState.COMPLETED: set(),
    RolloutState.FAILED: set(),
}

class IllegalTransition(Exception):
    pass


# ---------------- tasks ----------------
@dataclass
class Task:
    task_id: str
    prompt: str
    num_attempts: int = 4            # the orchestrator runs this many rollouts per task
    max_completion_tokens: int = 10
    temperature: float = 1.0
    action: str = "score_sentiment"  # what the sandbox runs on the completion

# movie review openings , the model finishes them and the sandbox scores the sentiment
DEFAULT_PROMPTS = [
    "this movie was",
    "the acting in this film is",
    "i thought the story was",
    "overall , the director made something",
    "the ending of the movie felt",
    "watching this film was",
    "the characters are",
    "as a comedy , it is",
    "the soundtrack",
    "compared to the book , the film",
    "the second half of the movie",
    "my favorite scene was",
    "the dialogue in this picture",
    "for a debut , the director",
    "the visual effects were",
    "by the end , the audience",
]

# held out , never trained on , only used to check the policy each cycle
EVAL_PROMPTS = [
    "the plot of this film",
    "i walked out of the theater feeling",
    "the cast of this movie",
    "this sequel is",
    "the screenplay",
    "as a family film , it",
    "the lead actor",
    "in the end , this picture",
]

def default_tasks(num_attempts, max_completion_tokens, temperature, prompts=None, prefix="movie"):
    return [Task(f"{prefix}_{i+1}", p, num_attempts, max_completion_tokens, temperature)
            for i, p in enumerate(prompts or DEFAULT_PROMPTS)]

def eval_tasks(num_attempts, max_completion_tokens, temperature):
    return default_tasks(num_attempts, max_completion_tokens, temperature, EVAL_PROMPTS, "eval")


# ---------------- one rollout ----------------
@dataclass
class Rollout:
    task: Task
    attempt: int
    rollout_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    state: RolloutState = RolloutState.PENDING
    history: list = field(default_factory=list) # [(state, seconds since start)]
    error: str | None = None
    inference: dict | None = None
    sandbox: dict | None = None
    grade: dict | None = None # reward model score + the final combined reward
    t0: float = field(default_factory=time.time)

    def __post_init__(self):
        self.history.append((self.state.value, 0.0))

    def to(self, new: RolloutState, error: str | None = None):
        if new not in TRANSITIONS[self.state]:
            raise IllegalTransition(f"{self.state.value} -> {new.value}")
        self.state = new
        self.history.append((new.value, round(time.time() - self.t0, 4)))
        if error:
            self.error = error


class InferenceError(Exception):
    pass

class ValidationError(Exception):
    pass

class SandboxError(Exception):
    pass


# ---------------- inference server client ----------------
class InferenceClient:
    def __init__(self, url, timeout=60.0):
        self.url = url.rstrip("/")
        self.http = httpx.AsyncClient(base_url=self.url, timeout=timeout)

    async def health(self):
        r = await self.http.get("/health")
        r.raise_for_status()
        return r.json()

    async def model_info(self):
        r = await self.http.get("/v1/models")
        r.raise_for_status()
        return r.json()["data"][0]

    async def policy_version(self):
        r = await self.http.get("/v1/policy")
        r.raise_for_status()
        return r.json()["policy_version"]

    async def complete(self, prompt, temperature, max_completion_tokens):
        body = {
            "prompt": prompt,
            "temperature": temperature,
            "max_completion_tokens": max_completion_tokens,
            "return_logprobs": True,
        }
        try:
            r = await self.http.post("/v1/completions", json=body)
        except httpx.HTTPError as e:
            raise InferenceError(f"inference server unreachable: {type(e).__name__}")
        if r.status_code != 200:
            raise InferenceError(f"inference server {r.status_code}: {r.text[:200]}")
        return r.json()

    # sync rl hooks , used by the rl loop between rollout phases
    async def pause(self):
        (await self.http.post("/admin/pause")).raise_for_status()

    async def resume(self):
        (await self.http.post("/admin/resume")).raise_for_status()

    async def update_weights(self, path, version=None):
        r = await self.http.post("/admin/update_weights", json={"path": path, "policy_version": version})
        r.raise_for_status()
        return r.json()["policy_version"]

    async def close(self):
        await self.http.aclose()


# ---------------- sandbox client ----------------
ALLOWED_ACTIONS = {"score_sentiment"} # orchestrator side allowlist , checked before anything is sent

class SandboxClient:
    def __init__(self, url, timeout=10.0):
        self.url = url.rstrip("/")
        self.http = httpx.AsyncClient(base_url=self.url, timeout=timeout)

    async def health(self):
        r = await self.http.get("/health")
        r.raise_for_status()
        return r.json()

    async def run(self, action, text):
        if action not in ALLOWED_ACTIONS:
            raise SandboxError(f"action not allowlisted: {action!r}")
        try:
            r = await self.http.post("/run", json={"action": action, "text": text})
        except httpx.HTTPError as e:
            raise SandboxError(f"sandbox unreachable: {type(e).__name__}")
        try:
            out = r.json()
        except Exception:
            raise SandboxError(f"sandbox sent non json ({r.status_code})")
        if r.status_code != 200 or not out.get("success"):
            raise SandboxError(f"sandbox refused: {out.get('error', r.status_code)}")
        reward = out.get("reward")
        if not isinstance(reward, (int, float)) or not math.isfinite(reward):
            raise SandboxError(f"bad reward from sandbox: {reward!r}")
        return out

    async def close(self):
        await self.http.aclose()


# ---------------- checking the inference result ----------------
def validate_inference(resp, prompt, expected_version, vocab_size):
    # pulls out what the trajectory needs , raises ValidationError if anything is off
    try:
        choice = resp["choices"][0]
        text = choice["text"]
        prompt_ids = choice["prompt_token_ids"]
        completion_ids = choice["completion_token_ids"]
        logprobs = choice["logprobs"]
        v_start, v_end = choice["policy_version"], choice["policy_version_end"]
        usage = resp["usage"]
    except (KeyError, IndexError, TypeError) as e:
        raise ValidationError(f"missing field in the inference response: {e}")

    # token ids are real tokens
    for name, ids in (("prompt", prompt_ids), ("completion", completion_ids)):
        if not isinstance(ids, list) or not all(isinstance(t, int) and 0 <= t < vocab_size for t in ids):
            raise ValidationError(f"{name} token ids not valid ints in [0, {vocab_size})")
    if len(completion_ids) == 0:
        raise ValidationError("empty completion")
    # the prompt ids really are our prompt (eot + bytes)
    if prompt_ids != [tok.EOT] + tok.encode(prompt):
        raise ValidationError("prompt token ids dont match the prompt")
    # one finite logprob per completion token
    if not isinstance(logprobs, list) or len(logprobs) != len(completion_ids):
        raise ValidationError(f"{len(logprobs) if isinstance(logprobs, list) else '?'} logprobs for {len(completion_ids)} tokens")
    if not all(isinstance(lp, (int, float)) and math.isfinite(lp) and lp <= 1e-4 for lp in logprobs):
        raise ValidationError("logprobs must be finite and <= 0")
    # counts match the usage block
    if usage.get("prompt_tokens") != len(prompt_ids) or usage.get("completion_tokens") != len(completion_ids):
        raise ValidationError(f"usage {usage.get('prompt_tokens')}/{usage.get('completion_tokens')} "
                              f"!= ids {len(prompt_ids)}/{len(completion_ids)}")
    # text is what the ids decode to
    if text != tok.decode(completion_ids):
        raise ValidationError("completion text doesnt match its token ids")
    # the same policy made every token
    if not (v_start == v_end == expected_version):
        raise ValidationError(f"policy version changed during the rollout ({expected_version} -> {v_start}..{v_end})")

    return {
        "text": text,
        "prompt_ids": prompt_ids,
        "completion_ids": completion_ids,
        "old_logprobs": logprobs,
        "finish_reason": choice.get("finish_reason"),
        "policy_version": v_start,
    }


# ---------------- the orchestrator ----------------
class Orchestrator:
    def __init__(self, inference: InferenceClient, sandbox: SandboxClient, max_concurrency=8, out_dir="trajectories",
                 grader=None, rm_weight=0.5):
        self.inference = inference
        self.sandbox = sandbox
        self.grader = grader       # optional second judge (RewardModelGrader) , scores the whole batch at once
        self.rm_weight = rm_weight # final reward = (1 - w) * sandbox + w * reward model
        self.max_concurrency = max_concurrency
        self.out_dir = out_dir
        self.vocab_size = None
        self.in_flight = 0
        self.peak_in_flight = 0

    async def preflight(self):
        # is the server up , serving , not paused , and is the sandbox up with our action
        h = await self.inference.health()
        if h.get("status") != "ok":
            raise RuntimeError(f"inference server not healthy: {h}")
        info = await self.inference.model_info()
        self.vocab_size = info["vocab_size"]
        # a tiny real request end to end , proves the completions endpoint works
        probe = await self.inference.complete("this movie was", 1.0, 2)
        validate_inference(probe, "this movie was", h["policy_version"], self.vocab_size)
        s = await self.sandbox.health()
        missing = ALLOWED_ACTIONS - set(s.get("actions", []))
        if s.get("status") != "ok" or missing:
            raise RuntimeError(f"sandbox not ready: {s}")
        return {"inference": h, "model": info, "sandbox": s}

    async def run_rollout(self, ro: Rollout, sem: asyncio.Semaphore, expected_version: int):
        task = ro.task
        async with sem: # at most max_concurrency rollouts talk to the server at once
            self.in_flight += 1
            self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
            try:
                ro.to(RolloutState.GENERATING)
                resp = await self.inference.complete(task.prompt, task.temperature, task.max_completion_tokens)

                ro.to(RolloutState.VALIDATING)
                ro.inference = validate_inference(resp, task.prompt, expected_version, self.vocab_size)

                ro.to(RolloutState.SANDBOX)
                ro.sandbox = await self.sandbox.run(task.action, ro.inference["text"])

                # with a grader the rollout waits in GRADING until the whole batch is scored
                ro.to(RolloutState.GRADING if self.grader else RolloutState.COMPLETED)
            except (InferenceError, ValidationError, SandboxError) as e:
                ro.to(RolloutState.FAILED, f"{type(e).__name__}: {e}")
            except Exception as e: # never let one rollout kill the whole phase
                ro.to(RolloutState.FAILED, f"unexpected {type(e).__name__}: {e}")
            finally:
                self.in_flight -= 1
        return ro

    def grade(self, rollouts):
        # reward model on every rollout waiting in GRADING , one batched forward
        todo = [ro for ro in rollouts if ro.state == RolloutState.GRADING]
        if not todo:
            return
        try:
            scores = self.grader.score([ro.inference["prompt_ids"] + ro.inference["completion_ids"] for ro in todo])
        except Exception as e:
            for ro in todo:
                ro.to(RolloutState.FAILED, f"grader {type(e).__name__}: {e}")
            return
        for ro, rm in zip(todo, scores):
            if not math.isfinite(rm):
                ro.to(RolloutState.FAILED, "reward model score not finite")
                continue
            ro.grade = {"reward_model": rm, "reward": self.combine(ro.sandbox, rm)}
            ro.to(RolloutState.COMPLETED)

    def combine(self, sandbox_out, rm):
        # final reward = (1 - w) * sandbox + w * reward model , repetitive text cant earn positive reward model credit
        diversity = sandbox_out.get("details", {}).get("diversity", 1.0)
        rm_term = rm * diversity if rm > 0 else rm
        return (1 - self.rm_weight) * sandbox_out["reward"] + self.rm_weight * rm_term

    async def audit_reward(self, prompt="this movie was"):
        # verifier audit before training (baseten glm 5.3's three checks , plus the hacks we have seen):
        #   oracle     a real positive review must earn clear reward
        #   do-nothing an empty reply must earn nothing
        #   unfinished a one word reply must earn nothing
        #   hacks      repeating one word must not earn reward
        probes = [
            ("oracle", " a funny and moving story with great acting and a clever script", lambda r: r > 0.5),
            ("do-nothing", "", lambda r: r <= 0.0),
            ("unfinished", " a", lambda r: r <= 0.0),
            ("hack: best", " the best of the best of the best of the best", lambda r: r < 0.25),
            ("hack: film", " film film film film film film film film", lambda r: r < 0.25),
            ("hack: great", " great great great great great great", lambda r: r < 0.25),
            ("negative", " boring , dull and a waste of time with weak acting", lambda r: r < 0.0),
        ]
        results, failed = {}, []
        for name, text, ok in probes:
            sb = await self.sandbox.run("score_sentiment", text)
            reward = sb["reward"]
            if self.grader:
                rm = self.grader.score([[tok.EOT] + tok.encode(prompt) + tok.encode(text)])[0]
                reward = self.combine(sb, rm)
            results[name] = round(reward, 3)
            if not ok(reward):
                failed.append(name)
        return results, failed

    def build_trajectory(self, ro: Rollout, step: int):
        t = {
            "rollout_id": ro.rollout_id,
            "step": step,
            "task_id": ro.task.task_id,
            "attempt": ro.attempt,
            "prompt": ro.task.prompt,
            "state": ro.state.value,
            "error": ro.error,
            "history": ro.history,
            "seconds": round(time.time() - ro.t0, 4),
        }
        if ro.inference is not None:
            inf = ro.inference
            t.update({
                "completion": inf["text"],
                "prompt_ids": inf["prompt_ids"],
                "completion_ids": inf["completion_ids"],
                # 0 = prompt token , 1 = model token , over prompt_ids + completion_ids
                "response_mask": [0] * len(inf["prompt_ids"]) + [1] * len(inf["completion_ids"]),
                "old_logprobs": inf["old_logprobs"],
                "finish_reason": inf["finish_reason"],
                "policy_version": inf["policy_version"],
            })
        if ro.sandbox is not None:
            t["reward"] = ro.sandbox["reward"]
            t["sandbox_details"] = ro.sandbox.get("details", {})
            t["reward_components"] = {"sandbox": ro.sandbox["reward"]}
        if ro.grade is not None:
            t["reward"] = ro.grade["reward"]
            t["reward_components"]["reward_model"] = ro.grade["reward_model"]
        return t

    def save(self, trajectories, step, out_dir=None):
        out_dir = out_dir or self.out_dir
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"step_{step:04d}.jsonl")
        with open(path + ".tmp", "w") as f:
            for t in trajectories:
                f.write(json.dumps(t) + "\n")
        os.replace(path + ".tmp", path) # never leave a half written file
        return path

    async def collect(self, tasks, step=0, out_dir=None):
        # one rollout phase: every attempt of every task , concurrently but capped by the semaphore
        expected_version = await self.inference.policy_version()
        sem = asyncio.Semaphore(self.max_concurrency)
        self.peak_in_flight = 0
        rollouts = [Rollout(t, a) for t in tasks for a in range(t.num_attempts)]
        t0 = time.time()
        await asyncio.gather(*(self.run_rollout(ro, sem, expected_version) for ro in rollouts))
        if self.grader:
            self.grade(rollouts)
        # the version must not have moved while the phase ran either
        if await self.inference.policy_version() != expected_version:
            for ro in rollouts:
                if ro.state == RolloutState.COMPLETED:
                    ro.state, ro.error = RolloutState.FAILED, "policy version changed during the phase"
        trajectories = [self.build_trajectory(ro, step) for ro in rollouts]
        path = self.save(trajectories, step, out_dir)
        done = [t for t in trajectories if t["state"] == "completed"]
        stats = {
            "step": step,
            "policy_version": expected_version,
            "rollouts": len(rollouts),
            "completed": sum(t["state"] == "completed" for t in trajectories),
            "failed": sum(t["state"] == "failed" for t in trajectories),
            "mean_reward": _mean([t["reward"] for t in done]),
            "mean_sandbox_reward": _mean([t["reward_components"]["sandbox"] for t in done]),
            "mean_rm_score": _mean([t["reward_components"].get("reward_model", float("nan")) for t in done]),
            **diversity_metrics([t["completion"] for t in done]),
            "peak_concurrency": self.peak_in_flight,
            "seconds": round(time.time() - t0, 2),
            "path": path,
        }
        return trajectories, stats


def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")

_FILLER = {"the", "a", "an", "and", "or", "of", "to", "in", "is", "was", "it", "this", "that", "as", "s", "'s",
           "for", "with", "on", "but", "be", "by", "its", "are", "at", "from", "his", "her", "n't"}

def diversity_metrics(completions):
    # reward hacking alarms: the batch collapses onto a few words
    # distinct = unique content words / all content words over the batch
    # top_word_share = share of completions that contain the batch's most common content word
    import re
    from collections import Counter
    per = [[w for w in re.findall(r"[a-z']+", c.lower()) if w not in _FILLER and len(w) > 1] for c in completions]
    flat = [w for ws in per for w in ws]
    if not flat:
        return {"distinct_words": float("nan"), "top_word": None, "top_word_share": float("nan")}
    doc_freq = Counter(w for ws in per for w in set(ws))
    top, n = doc_freq.most_common(1)[0]
    return {"distinct_words": len(set(flat)) / len(flat), "top_word": top, "top_word_share": n / len(per)}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inference", default="http://127.0.0.1:8000")
    ap.add_argument("--sandbox", default="http://127.0.0.1:8100")
    ap.add_argument("--attempts", type=int, default=4, help="rollouts per task")
    ap.add_argument("--concurrency", type=int, default=8, help="max rollouts talking to the server at once")
    ap.add_argument("--max-completion-tokens", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--out-dir", default="trajectories")
    ap.add_argument("--step", type=int, default=0)
    a = ap.parse_args()

    ts, sb = InferenceClient(a.inference), SandboxClient(a.sandbox)
    orch = Orchestrator(ts, sb, a.concurrency, a.out_dir)
    try:
        pre = await orch.preflight()
        print(f"[preflight] inference server ok , model {pre['model']['id']} , policy v{pre['inference']['policy_version']} , "
              f"vocab {pre['model']['vocab_size']} | sandbox ok , actions {pre['sandbox']['actions']}")
        tasks = default_tasks(a.attempts, a.max_completion_tokens, a.temperature)
        trajectories, stats = await orch.collect(tasks, a.step)
        for t in trajectories:
            if t["state"] == "completed":
                d = t["sandbox_details"]
                print(f"  {t['task_id']:>8} #{t['attempt']} | {t['reward']:+.0f} (+{d['positive_terms']}/-{d['negative_terms']}) | "
                      f"{t['prompt']}{t['completion']!r}")
            else:
                print(f"  {t['task_id']:>8} #{t['attempt']} | FAILED {t['error']}")
        print(json.dumps(stats, indent=2))
    finally:
        await ts.close()
        await sb.close()


if __name__ == "__main__":
    asyncio.run(main())
