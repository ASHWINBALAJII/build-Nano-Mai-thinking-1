# ppo trainer for the sync rl loop , consumes one published trajectory batch and makes the next policy
# same ppo as ppo.py (kl penalty vs the frozen sft model , gae , whitened advantages , clipped ratio , value head)
# but the rollouts come from the orchestrator (the server + sandbox) instead of being generated in here
#
# checkpoints:
#   policy_v{k}.pt      {'model', 'config', 'policy_version'}  what the server loads
#   trainer_state.pt    {'v_head', 'optimizer', 'kl_beta', 'policy_version'}  carried across cycles
#
# adaptive kl: beta moves up when the policy drifts past kl_target from sft and down when it is under ,
# so the penalty tightens by itself instead of being a fixed number that can be too weak
import math
import os
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from model import MAI, MAIConfig
from rlhf_heads import MAIWithValueHead
import tokenizer as tok


def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum()

def masked_whiten(x, mask):
    mean = masked_mean(x, mask)
    var = masked_mean((x - mean) ** 2, mask)
    return (x - mean) * torch.rsqrt(var + 1e-8) # no mean added back , advantages centred on 0

def logprobs_of(logits, ids):
    # logprob of each next token , [B, T-1]
    return F.log_softmax(logits[:, :-1].float(), -1).gather(2, ids[:, 1:, None]).squeeze(-1)


def policy_and_value(model, ids):
    # like MAIWithValueHead.forward but the value head reads a detached copy of the hidden state ,
    # so value loss trains only the value head and can never push the language model around
    # (without this a value loss blow up wrecked the policy , see README)
    hidden, aux = model.llm.hidden(ids)
    logits = model.llm.lm_head(hidden.float())
    values = model.v_head(hidden.detach().float()).squeeze(-1)
    return logits, values, aux


class PPOTrainer:
    def __init__(self, ref_path, device="cpu", lr=5e-5, kl_beta=0.2, kl_target=0.1, ppo_epochs=4, mini_batch_size=8,
                 cliprange=0.2, v_coef=0.1, gamma=1.0, lam=0.95, seed=1337):
        self.device = device
        self.kl_beta, self.ppo_epochs, self.mb = kl_beta, ppo_epochs, mini_batch_size
        self.kl_target = kl_target # mean per token kl vs sft we aim for , None = fixed beta
        self.cliprange, self.v_coef, self.gamma, self.lam = cliprange, v_coef, gamma, lam
        self.lr = lr
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        # frozen reference (the sft model) , the kl penalty keeps the policy close to it
        ck = torch.load(ref_path, map_location="cpu", weights_only=False)
        self.config = MAIConfig(**{**ck['config'], 'dropout': 0.0}) # dropout off , ratios must be exact
        self.ref = MAI(self.config)
        self.ref.load_state_dict(ck['model'])
        self.ref.to(device).eval()
        for p in self.ref.parameters():
            p.requires_grad = False
        self.model = None
        self.optimizer = None
        self.policy_version = None

    # ---------------- checkpoints ----------------
    def load(self, policy_path, state_path=None):
        ck = torch.load(policy_path, map_location="cpu", weights_only=False)
        self.model = MAIWithValueHead(self.config)
        sd = ck['model']
        if any(k.startswith('llm.') for k in sd):
            sd = {k[4:]: v for k, v in sd.items() if k.startswith('llm.')}
        self.model.llm.load_state_dict(sd)
        self.model.to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        self.policy_version = ck.get('policy_version', 0)
        if state_path and os.path.exists(state_path):
            st = torch.load(state_path, map_location="cpu", weights_only=False)
            assert st['policy_version'] == self.policy_version, \
                f"trainer state is for v{st['policy_version']} , policy is v{self.policy_version}"
            self.model.v_head.load_state_dict(st['v_head'])
            self.optimizer.load_state_dict(st['optimizer'])
            self.kl_beta = st.get('kl_beta', self.kl_beta)

    def save(self, policy_path, state_path):
        # tmp + rename so a crash never leaves a half written checkpoint
        pol = {'model': self.model.llm.state_dict(), 'config': asdict(self.config), 'policy_version': self.policy_version}
        st = {'v_head': self.model.v_head.state_dict(), 'optimizer': self.optimizer.state_dict(),
              'kl_beta': self.kl_beta, 'policy_version': self.policy_version}
        for obj, path in ((pol, policy_path), (st, state_path)):
            torch.save(obj, path + ".tmp")
            os.replace(path + ".tmp", path)

    # ---------------- batch -> tensors ----------------
    def collate(self, trajectories):
        # completed rollouts of the current policy only
        trs = [t for t in trajectories if t['state'] == 'completed']
        bad = [t for t in trs if t['policy_version'] != self.policy_version]
        assert not bad, f"{len(bad)} trajectories from policy v{bad[0]['policy_version']} , trainer is v{self.policy_version}"
        assert trs, "no completed trajectories"
        L = max(len(t['prompt_ids']) + len(t['completion_ids']) for t in trs)
        B = len(trs)
        ids = torch.full((B, L), tok.EOT, dtype=torch.long)  # right pad , causal attention never sees it
        mask = torch.zeros(B, L - 1)                          # over next token positions
        old_lp = torch.zeros(B, L - 1)
        score = torch.zeros(B)
        last = torch.zeros(B, dtype=torch.long)               # where the sandbox reward lands
        for i, t in enumerate(trs):
            seq = t['prompt_ids'] + t['completion_ids']
            ids[i, :len(seq)] = torch.tensor(seq)
            m = torch.tensor(t['response_mask'][1:], dtype=torch.float) # position j predicts token j+1
            mask[i, :len(m)] = m
            start = len(t['prompt_ids']) - 1
            old_lp[i, start:start + len(t['old_logprobs'])] = torch.tensor(t['old_logprobs'])
            score[i] = t['reward']
            last[i] = start + len(t['completion_ids']) - 1
        d = self.device
        return trs, ids.to(d), mask.to(d), old_lp.to(d), score.to(d), last.to(d)

    # ---------------- one ppo update on one batch ----------------
    def train_on_batch(self, trajectories):
        trs, ids, mask, old_lp, score, last = self.collate(trajectories)
        B = ids.shape[0]
        rows = torch.arange(B, device=self.device)

        with torch.no_grad():
            self.model.eval()
            logits, values, _ = policy_and_value(self.model, ids)
            ref_logits, _, _ = self.ref(ids)
            cur_lp = logprobs_of(logits, ids)
            ref_lp = logprobs_of(ref_logits, ids)
            # inference vs training mismatch , the server made old_lp , we recompute with the same weights
            mismatch = ((cur_lp - old_lp).abs() * mask).max().item()

            # reward per token = -beta * kl , plus the sandbox reward on the last response token
            kl = (old_lp - ref_lp) * mask
            rewards = -self.kl_beta * kl
            rewards[rows, last] += score
            values = values[:, :-1] * mask

            # gae backwards over the sequence
            adv_rev, lastgae = [], 0.0
            T = rewards.shape[1]
            for t in reversed(range(T)):
                nextv = values[:, t + 1] if t < T - 1 else 0.0
                delta = rewards[:, t] + self.gamma * nextv - values[:, t]
                lastgae = delta + self.gamma * self.lam * lastgae
                adv_rev.append(lastgae)
            adv = torch.stack(adv_rev[::-1], 1)
            returns = (adv + values) * mask
            adv = masked_whiten(adv, mask) * mask

        self.model.train() # dropout is 0 , train mode only lets the moe count experts for the balance loss
        stats = {"pg_loss": [], "v_loss": [], "clipfrac": [], "approx_kl": []}
        for _ in range(self.ppo_epochs):
            perm = self.rng.permutation(B)
            for s in range(0, B, self.mb):
                mb = torch.as_tensor(perm[s:s + self.mb], device=self.device)
                lg, vp, aux = policy_and_value(self.model, ids[mb])
                lp = logprobs_of(lg, ids[mb])
                m = mask[mb]
                ratio = torch.exp(lp - old_lp[mb])
                pg1 = -ratio * adv[mb]
                pg2 = -torch.clamp(ratio, 1 - self.cliprange, 1 + self.cliprange) * adv[mb]
                pg_loss = masked_mean(torch.max(pg1, pg2), m)
                # clipped value loss (standard ppo) , the new prediction cant jump far from the old one
                vp = vp[:, :-1]
                vp_clip = values[mb] + torch.clamp(vp - values[mb], -self.cliprange, self.cliprange)
                v_loss = 0.5 * masked_mean(torch.max((vp - returns[mb]) ** 2, (vp_clip - returns[mb]) ** 2), m)
                loss = pg_loss + self.v_coef * v_loss + aux
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                self.model.llm.end_global_batch()
                with torch.no_grad():
                    stats["pg_loss"].append(pg_loss.item())
                    stats["v_loss"].append(v_loss.item())
                    stats["clipfrac"].append(masked_mean(((ratio - 1).abs() > self.cliprange).float(), m).item())
                    stats["approx_kl"].append(masked_mean(old_lp[mb] - lp, m).item())

        self.policy_version += 1
        kl_ref = (kl.sum(1) / mask.sum(1).clamp(min=1)).mean().item()
        beta_used = self.kl_beta
        if self.kl_target:
            # proportional controller
            # gentle: at most +-10% per cycle , capped at 1 (a big beta made the rewards huge and unstable)
            err = max(-0.1, min(0.1, kl_ref / self.kl_target - 1))
            self.kl_beta = min(1.0, max(0.01, self.kl_beta * (1 + err)))
        out = {k: float(np.mean(v)) for k, v in stats.items()}
        out.update({
            "trained_on": B,
            "kl_vs_ref": kl_ref,
            "kl_beta": beta_used,
            "logprob_mismatch_max": mismatch,
            "new_policy_version": self.policy_version,
        })
        assert all(math.isfinite(v) for v in out.values()), f"non finite training stats: {out}"
        return out

    # ---------------- grpo ----------------
    # no value head , no gae. the baseline is the other attempts at the same task:
    #   advantage = (reward - mean of its group) / (std of its group)
    # so a reply only gets pushed up if it beat its siblings on the same prompt.
    # kl to sft is a loss term (k3 estimator , always >= 0) instead of being folded into the reward
    def train_on_batch_grpo(self, trajectories):
        trs, ids, mask, old_lp, score, _ = self.collate(trajectories)
        B = ids.shape[0]
        groups = {}
        for i, t in enumerate(trs):
            groups.setdefault(t['task_id'], []).append(i)
        adv_seq = torch.zeros(B, device=self.device)
        flat = 0
        for idx in groups.values():
            r = score[idx]
            if len(idx) < 2 or r.std() < 1e-6:
                flat += len(idx) # every attempt scored the same , nothing to learn from this group
                continue
            adv_seq[idx] = (r - r.mean()) / (r.std() + 1e-6)
        adv = adv_seq[:, None] * mask # same advantage on every token of a reply

        with torch.no_grad():
            self.model.eval()
            logits, _, _ = policy_and_value(self.model, ids)
            cur_lp = logprobs_of(logits, ids)
            ref_lp = logprobs_of(self.ref(ids)[0], ids)
            mismatch = ((cur_lp - old_lp).abs() * mask).max().item()
            kl_ref = ((((old_lp - ref_lp) * mask).sum(1)) / mask.sum(1).clamp(min=1)).mean().item()

        self.model.train()
        beta = self.kl_beta
        stats = {"pg_loss": [], "kl_loss": [], "clipfrac": [], "approx_kl": []}
        for _ in range(self.ppo_epochs):
            perm = self.rng.permutation(B)
            for s in range(0, B, self.mb):
                mb = torch.as_tensor(perm[s:s + self.mb], device=self.device)
                m = mask[mb]
                if m.sum() == 0:
                    continue
                lg, _, aux = policy_and_value(self.model, ids[mb])
                lp = logprobs_of(lg, ids[mb])
                ratio = torch.exp(lp - old_lp[mb])
                pg = torch.max(-ratio * adv[mb], -torch.clamp(ratio, 1 - self.cliprange, 1 + self.cliprange) * adv[mb])
                pg_loss = masked_mean(pg, m)
                d = ref_lp[mb] - lp
                kl_loss = masked_mean(torch.exp(d) - d - 1, m) # k3 , unbiased and never negative
                loss = pg_loss + beta * kl_loss + aux
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                self.model.llm.end_global_batch()
                with torch.no_grad():
                    stats["pg_loss"].append(pg_loss.item())
                    stats["kl_loss"].append(kl_loss.item())
                    stats["clipfrac"].append(masked_mean(((ratio - 1).abs() > self.cliprange).float(), m).item())
                    stats["approx_kl"].append(masked_mean(old_lp[mb] - lp, m).item())

        self.policy_version += 1
        if self.kl_target:
            err = max(-0.1, min(0.1, kl_ref / self.kl_target - 1))
            self.kl_beta = min(1.0, max(0.01, self.kl_beta * (1 + err)))
        out = {k: float(np.mean(v)) if v else 0.0 for k, v in stats.items()}
        out.update({
            "v_loss": 0.0, # no value head in grpo
            "trained_on": B,
            "flat_groups_frac": flat / B,
            "kl_vs_ref": kl_ref,
            "kl_beta": beta,
            "logprob_mismatch_max": mismatch,
            "new_policy_version": self.policy_version,
        })
        assert all(math.isfinite(v) for v in out.values()), f"non finite training stats: {out}"
        return out

    @torch.no_grad()
    def kl_to_ref(self, trajectories):
        # mean per token kl of the served policy vs sft on these rollouts (old_logprobs came from the policy)
        trs = [t for t in trajectories if t['state'] == 'completed']
        if not trs:
            return float("nan")
        _, ids, mask, old_lp, _, _ = self.collate(trajectories)
        ref_lp = logprobs_of(self.ref(ids)[0], ids)
        return (((old_lp - ref_lp) * mask).sum(1) / mask.sum(1).clamp(min=1)).mean().item()

    @torch.no_grad()
    def logprobs_for(self, prompt_ids, completion_ids):
        # used to verify the server is serving exactly these weights
        ids = torch.tensor([prompt_ids + completion_ids], device=self.device)
        self.model.eval()
        lg, _, _ = self.model(ids)
        return logprobs_of(lg, ids)[0, len(prompt_ids) - 1:].cpu()
