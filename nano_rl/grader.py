# second judge for rollouts , the reward model trained on sst2 (reward_model.py , ~78% val accuracy)
# runs in the orchestrator process (cpu) , never in the sandbox , and scores a whole batch in one forward
import torch

from model import MAIConfig
from rlhf_heads import MAIRewardModel
import tokenizer as tok


class RewardModelGrader:
    def __init__(self, path="log/reward_model.pt", device="cpu"):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model = MAIRewardModel(MAIConfig(**{**ck['config'], 'dropout': 0.0}))
        self.model.load_state_dict(ck['model'])
        self.model.to(device).eval()
        self.device = device
        self.max_len = self.model.llm.config.block_size

    @torch.no_grad()
    def score(self, sequences):
        # sequences: prompt_ids + completion_ids per rollout (prompt already starts with eot)
        # the reward is read at an extra eot on the end , same as training , mapped from (0, 1) to (-1, 1)
        seqs = [(s + [tok.EOT])[-self.max_len:] for s in sequences]
        L = max(len(s) for s in seqs)
        x = torch.full((len(seqs), L), tok.EOT, dtype=torch.long) # right pad , causal attention never sees it
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s)
        probs, _ = self.model(x.to(self.device))
        last = torch.tensor([len(s) - 1 for s in seqs], device=self.device)
        p = probs[torch.arange(len(seqs), device=self.device), last]
        return (2 * (p - 0.5)).tolist()
