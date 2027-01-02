# synchronous rl , one full cycle per policy version:
#
#   1 start the server with policy v_k          5 ppo consumes the batch
#   2 verify it serves v_k                     6 save checkpoint v_k+1
#   3 orchestrator rollouts + sandbox rewards  7 back to 1 with v_k+1
#     + reward model grade , held out eval
#   4 publish the trajectory batch , stop the server
#
# inference and training never run at the same time , so every rollout in a batch is from exactly
# the policy being trained (on policy). the server and the trainer both run on cpu so their logprobs match
#
# run (sandbox already up , see sandbox/run_sandbox.sh):
#   python rl_cycle.py --cycles 20
import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time

import httpx
import torch

from orchestrator import Orchestrator, InferenceClient, SandboxClient, default_tasks, eval_tasks
from grader import RewardModelGrader
from ppo_trainer import PPOTrainer


class InferenceProcess:
    # the server as a child process , started and stopped every cycle
    def __init__(self, port, log_path, device="cpu"):
        self.port, self.log_path, self.device = port, log_path, device
        self.proc = None
        self.url = f"http://127.0.0.1:{port}"

    def start(self, policy_path, version, timeout=120):
        if self._up():
            raise RuntimeError(f"something is already serving on port {self.port} , stop it first")
        log = open(self.log_path, "a")
        log.write(f"\n===== start {os.path.basename(policy_path)} (v{version}) {time.ctime()}\n")
        log.flush()
        self.proc = subprocess.Popen(
            [sys.executable, "-u", "serve.py", "serve", "--model", policy_path, "--policy-version", str(version),
             "--device", self.device, "--port", str(self.port)],
            stdout=log, stderr=subprocess.STDOUT, cwd=os.path.dirname(os.path.abspath(__file__)))
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"the server exited with code {self.proc.returncode} , see {self.log_path}")
            if self._up():
                return time.time() - t0
            time.sleep(0.25)
        self.stop()
        raise RuntimeError("the server did not come up in time")

    def stop(self):
        if self.proc is None:
            return
        self.proc.terminate()
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc = None
        # wait for the port to be free so the next start doesnt hit the old server
        t0 = time.time()
        while self._up() and time.time() - t0 < 10:
            time.sleep(0.2)

    def _up(self):
        try:
            return httpx.get(self.url + "/health", timeout=1.0).status_code == 200
        except httpx.HTTPError:
            return False


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()

def publish(traj_path, stats, batch_dir):
    # the "published" batch: a manifest pointing at the jsonl , with a hash so the trainer knows it got the same bytes
    os.makedirs(batch_dir, exist_ok=True)
    manifest = {**stats, "trajectories": traj_path, "sha256": sha256(traj_path), "published_at": time.time()}
    path = os.path.join(batch_dir, f"batch_v{stats['policy_version']:04d}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(manifest, f, indent=2)
    os.replace(path + ".tmp", path)
    return path

def consume(manifest_path):
    m = json.load(open(manifest_path))
    assert sha256(m["trajectories"]) == m["sha256"], "trajectory batch changed after it was published"
    return m, [json.loads(l) for l in open(m["trajectories"])]

def fraction_changed(old_sd, new_sd):
    # how many weights moved at all between versions (what a delta / xor weight sync would have to send)
    changed = total = 0
    for k, v in new_sd.items():
        changed += (v != old_sd[k]).sum().item()
        total += v.numel()
    return changed / total


async def verify_policy(orch, trainer, expected_version, policy_path, prev_sd=None, tol=1e-3):
    # the server is up , healthy , says it is v_k , and its logprobs match the trainer's v_k weights exactly
    pre = await orch.preflight()
    h = pre["inference"]
    assert h["policy_version"] == expected_version, f"the server says v{h['policy_version']} , expected v{expected_version}"
    assert h["model"] == os.path.basename(policy_path), f"the server loaded {h['model']}"
    probe = await orch.inference.complete("this movie was", 1.0, 32)
    ch = probe["choices"][0]
    served = torch.tensor(ch["logprobs"])
    ours = trainer.logprobs_for(ch["prompt_token_ids"], ch["completion_token_ids"])
    diff_new = (served - ours).abs().max().item()
    assert diff_new < tol, f"the server logprobs differ from the trainer's v{expected_version} by {diff_new:.2e}"
    out = {"serve_vs_trainer_max_diff": diff_new}
    if prev_sd is not None:
        # and they are not the old weights anymore
        cur = {k: v.clone() for k, v in trainer.model.llm.state_dict().items()}
        trainer.model.llm.load_state_dict(prev_sd)
        old = trainer.logprobs_for(ch["prompt_token_ids"], ch["completion_token_ids"])
        trainer.model.llm.load_state_dict(cur)
        out["serve_vs_previous_max_diff"] = (served - old).abs().max().item()
        assert out["serve_vs_previous_max_diff"] > tol, "the server is still serving the previous policy"
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=20)
    ap.add_argument("--init", default="log/sft_model.pt", help="policy v0 (and the frozen kl reference)")
    ap.add_argument("--run-dir", default="runs/sync_rl")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--sandbox", default="http://127.0.0.1:8100")
    ap.add_argument("--attempts", type=int, default=4, help="rollouts per task per cycle (16 tasks)")
    ap.add_argument("--eval-attempts", type=int, default=4, help="rollouts per held out eval prompt (8 prompts) , 0 = no eval")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-completion-tokens", type=int, default=60)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--kl-beta", type=float, default=0.2, help="starting kl penalty")
    ap.add_argument("--kl-target", type=float, default=0.1, help="adaptive kl target (per token) , 0 = fixed beta")
    ap.add_argument("--reward-model", default="log/reward_model.pt", help="second judge , '' = sandbox reward only")
    ap.add_argument("--rm-weight", type=float, default=0.5, help="final reward = (1-w) sandbox + w reward model")
    ap.add_argument("--max-kl", type=float, default=1.5, help="stop the run if the held out kl vs sft goes past this")
    ap.add_argument("--stop-on-alarms", type=int, default=3, help="stop after this many alarm cycles in a row , 0 = never")
    ap.add_argument("--prompt-pool", default="", help="json of training prompts , each cycle samples fresh ones from it "
                    "(baseten picks a subset of a big task pool every step) , '' = the 16 fixed prompts")
    ap.add_argument("--prompts-per-cycle", type=int, default=16)
    ap.add_argument("--algo", default="ppo", choices=["ppo", "grpo"], help="ppo (value head + gae) or grpo (group baseline)")
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--mini-batch-size", type=int, default=8)
    a = ap.parse_args()

    ckpt_dir = os.path.join(a.run_dir, "checkpoints")
    traj_dir = os.path.join(a.run_dir, "trajectories")
    batch_dir = os.path.join(a.run_dir, "batches")
    os.makedirs(ckpt_dir, exist_ok=True)
    policy = lambda k: os.path.join(ckpt_dir, f"policy_v{k:04d}.pt")
    state_path = os.path.join(ckpt_dir, "trainer_state.pt")
    metrics_path = os.path.join(a.run_dir, "metrics.jsonl")

    # policy v0 = the sft model , or resume from the newest saved version
    versions = sorted(int(m.group(1)) for f in os.listdir(ckpt_dir) if (m := re.match(r"policy_v(\d+)\.pt$", f)))
    if not versions:
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        ck = {'model': ck['model'], 'config': ck['config'], 'policy_version': 0}
        torch.save(ck, policy(0))
        versions = [0]
    v = versions[-1]
    trainer = PPOTrainer(a.init, device="cpu", lr=a.lr, kl_beta=a.kl_beta, kl_target=a.kl_target or None,
                         ppo_epochs=a.ppo_epochs, mini_batch_size=a.mini_batch_size)
    trainer.load(policy(v), state_path)
    print(f"[rl] starting at policy v{v} ({'fresh from ' + a.init if v == 0 else 'resumed'}) , {a.cycles} cycles")

    server = InferenceProcess(a.port, os.path.join(a.run_dir, "inference.log"))
    tasks = default_tasks(a.attempts, a.max_completion_tokens, a.temperature)
    pool = json.load(open(a.prompt_pool))["prompts"] if a.prompt_pool else None
    held_out = eval_tasks(a.eval_attempts, a.max_completion_tokens, a.temperature) if a.eval_attempts else []
    grader = RewardModelGrader(a.reward_model) if a.reward_model else None
    eval_dir = os.path.join(a.run_dir, "eval")
    prev_sd = None
    # best policy by held out reward , only counting cycles with no alarm , copied to best_policy.pt
    best_path = os.path.join(ckpt_dir, "best_policy.pt")
    best_meta = os.path.join(ckpt_dir, "best_policy.json")
    best = json.load(open(best_meta)) if os.path.exists(best_meta) else {"eval_reward": -1e9}
    alarm_streak = 0
    train_fn = trainer.train_on_batch_grpo if a.algo == "grpo" else trainer.train_on_batch

    # audit the reward before spending any compute on it (needs only the sandbox + grader , not the server)
    auditor = Orchestrator(None, SandboxClient(a.sandbox), grader=grader, rm_weight=a.rm_weight)
    try:
        audit, failed = await auditor.audit_reward()
    finally:
        await auditor.sandbox.close()
    print(f"[rl] reward audit: {audit}")
    if failed:
        raise SystemExit(f"[rl] reward audit FAILED on {failed} , fix the reward before training")
    print(f"[rl] training prompts: {f'{a.prompts_per_cycle} per cycle from a pool of {len(pool)}' if pool else f'{len(tasks)} fixed'}")
    print(f"[rl] algo {a.algo} , stop after {a.stop_on_alarms or 'no'} alarms in a row , kl limit {a.max_kl}")
    try:
        for cycle in range(a.cycles):
            row = {"cycle": cycle, "policy_version": v}
            t_cycle = time.time()

            # 1-2 start the server on v_k and check it really is v_k
            row["t_start_server"] = round(server.start(policy(v), v), 2)
            orch = Orchestrator(InferenceClient(server.url), SandboxClient(a.sandbox), a.concurrency, traj_dir,
                                grader, a.rm_weight)
            try:
                row.update(await verify_policy(orch, trainer, v, policy(v), prev_sd))

                # 3 rollouts , rewards from the sandbox (+ reward model)
                if pool:
                    # fresh prompts every cycle , seeded by the version so a resumed run picks the same ones
                    picked = random.Random(v).sample(pool, a.prompts_per_cycle)
                    tasks = default_tasks(a.attempts, a.max_completion_tokens, a.temperature, picked, "pool")
                trajectories, st = await orch.collect(tasks, step=v)
                # held out eval of the same policy , saved apart and never published to the trainer
                ev = None
                if held_out:
                    ev_trajs, ev = await orch.collect(held_out, step=v, out_dir=eval_dir)
            finally:
                await orch.inference.close()
                await orch.sandbox.close()
            row.update({"rollouts": st["rollouts"], "completed": st["completed"], "failed": st["failed"],
                        "mean_reward": st["mean_reward"], "sandbox_reward": st["mean_sandbox_reward"],
                        "rm_score": st["mean_rm_score"], "t_rollouts": st["seconds"]})
            if ev:
                row.update({"eval_reward": ev["mean_reward"], "eval_sandbox": ev["mean_sandbox_reward"],
                            "eval_rm": ev["mean_rm_score"], "eval_distinct": ev["distinct_words"],
                            "eval_top_word": ev["top_word"], "eval_top_word_share": ev["top_word_share"],
                            "eval_kl_ref": trainer.kl_to_ref(ev_trajs)})
                # junk = share of characters that arent letters or spaces (gibberish has lots of , . ! etc)
                text = "".join(t["completion"] for t in ev_trajs if t["state"] == "completed")
                row["eval_junk_chars"] = sum(not (c.isalpha() or c == " ") for c in text) / max(1, len(text))
                # hacking alarm: one word in most replies , the vocabulary collapsing , drifting far from sft , or gibberish
                row["hacking_alarm"] = bool(ev["top_word_share"] > 0.5 or ev["distinct_words"] < 0.35
                                            or row["eval_kl_ref"] > 0.5 * a.max_kl or row["eval_junk_chars"] > 0.2)

            # 4 publish the batch , stop inference
            manifest = publish(st["path"], st, batch_dir)
            server.stop()

            # 5 ppo consumes the published batch
            t0 = time.time()
            _, batch = consume(manifest)
            prev_sd = {k: t.clone() for k, t in trainer.model.llm.state_dict().items()}
            train = train_fn(batch)
            row["algo"] = a.algo
            row.update({k: train[k] for k in ("pg_loss", "v_loss", "clipfrac", "approx_kl", "kl_vs_ref", "kl_beta",
                                              "logprob_mismatch_max", "trained_on")})
            row["t_train"] = round(time.time() - t0, 2)

            # 6 save v_k+1
            v = train["new_policy_version"]
            trainer.save(policy(v), state_path)
            row["weights_changed_frac"] = fraction_changed(prev_sd, trainer.model.llm.state_dict())
            row["t_cycle"] = round(time.time() - t_cycle, 2)
            with open(metrics_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            evs = (f" | EVAL reward {row['eval_reward']:+.3f} rm {row['eval_rm']:+.2f} distinct {row['eval_distinct']:.2f} "
                   f"top '{row['eval_top_word']}' {row['eval_top_word_share']*100:.0f}% kl {row['eval_kl_ref']:.2f} junk {row['eval_junk_chars']*100:.0f}%"
                   f"{'  !! HACKING ALARM' if row['hacking_alarm'] else ''}") if ev else ""
            print(f"[cycle {cycle:3d}] v{row['policy_version']}->v{v} | reward {row['mean_reward']:+.3f} "
                  f"(sandbox {row['sandbox_reward']:+.2f} rm {row['rm_score']:+.2f} , {row['completed']}/{row['rollouts']} ok) | "
                  f"kl_ref {row['kl_vs_ref']:.3f} beta {row['kl_beta']:.3f} | mismatch {row['logprob_mismatch_max']:.0e} | "
                  f"{row['t_cycle']}s{evs}", flush=True)
            if ev:
                # keep the best clean policy (the one these eval rollouts came from , before this update)
                if not row["hacking_alarm"] and row["eval_reward"] > best["eval_reward"]:
                    shutil.copyfile(policy(row["policy_version"]), best_path)
                    best = {"policy_version": row["policy_version"], "cycle": cycle, "eval_reward": row["eval_reward"],
                            "eval_rm": row["eval_rm"], "eval_distinct": row["eval_distinct"]}
                    json.dump(best, open(best_meta, "w"), indent=2)
                alarm_streak = alarm_streak + 1 if row["hacking_alarm"] else 0
                if a.stop_on_alarms and alarm_streak >= a.stop_on_alarms:
                    print(f"[rl] STOP: {alarm_streak} alarm cycles in a row (top word '{row['eval_top_word']}' in "
                          f"{row['eval_top_word_share']*100:.0f}% of replies , distinct {row['eval_distinct']:.2f}). "
                          f"best clean policy is v{best.get('policy_version')} (eval {best['eval_reward']:+.3f})", flush=True)
                    break
            if ev and row["eval_kl_ref"] > a.max_kl:
                print(f"[rl] STOP: held out kl vs sft {row['eval_kl_ref']:.2f} > --max-kl {a.max_kl} , "
                      f"policy has drifted too far. last good checkpoint is v{row['policy_version']}", flush=True)
                break

        # 7 final check: bring up the last policy and verify it
        server.start(policy(v), v)
        orch = Orchestrator(InferenceClient(server.url), SandboxClient(a.sandbox), a.concurrency, traj_dir)
        try:
            chk = await verify_policy(orch, trainer, v, policy(v), prev_sd)
        finally:
            await orch.inference.close()
            await orch.sandbox.close()
        print(f"[rl] final policy v{v} verified in the server: serve vs trainer {chk['serve_vs_trainer_max_diff']:.1e} , "
              f"vs previous {chk.get('serve_vs_previous_max_diff', 0):.2f}")
        if "policy_version" in best:
            print(f"[rl] best clean policy: v{best['policy_version']} (cycle {best['cycle']}) , held out reward "
                  f"{best['eval_reward']:+.3f} , saved as {best_path}")
    finally:
        server.stop()


if __name__ == "__main__":
    asyncio.run(main())
