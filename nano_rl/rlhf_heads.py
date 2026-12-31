# reward head and value head for rlhf , same as ashwani's but on top of our MAI model
# both read the last hidden state from MAI.hidden() and give one number per token
import math
import torch
import torch.nn as nn
from model import MAI


class RewardHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.n_embd
        self.reward = nn.Linear(self.hidden_size, 1)
        self._post_init()

    def _post_init(self):
        nn.init.normal_(self.reward.weight, std=(1.0 / math.sqrt(self.hidden_size + 1)))
        nn.init.zeros_(self.reward.bias)

    def forward(self, hidden_states):
        return self.reward(hidden_states)


class MAIRewardModel(nn.Module):
    # MAI + reward head , gives a score in (0, 1) at every position
    def __init__(self, config):
        super().__init__()
        self.llm = MAI(config)
        self.reward_head = RewardHead(config)

    def forward(self, idx):
        hidden, aux = self.llm.hidden(idx)
        with torch.autocast(device_type=idx.device.type, enabled=False): # head + sigmoid in fp32 so BCE is happy
            reward = self.reward_head(hidden.float()).squeeze(-1)
        return torch.sigmoid(reward), aux


class ValueHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.n_embd
        self.value = nn.Linear(self.hidden_size, 1)
        self._post_init()

    def _post_init(self):
        nn.init.normal_(self.value.weight, std=(1.0 / math.sqrt(self.hidden_size + 1)))
        nn.init.zeros_(self.value.bias)

    def forward(self, hidden_states):
        return self.value(hidden_states)


class MAIWithValueHead(nn.Module):
    # the ppo policy , MAI gives the next token logits and the value head guesses the future reward
    def __init__(self, config):
        super().__init__()
        self.llm = MAI(config)
        self.v_head = ValueHead(config)

    def forward(self, idx):
        hidden, aux = self.llm.hidden(idx)
        with torch.autocast(device_type=idx.device.type, enabled=False): # logits and values in fp32
            logits = self.llm.lm_head(hidden.float())
            value = self.v_head(hidden.float()).squeeze(-1)
        return logits, value, aux

    def generate(self, idx, max_new_tokens, generator=None):
        return self.llm.generate(idx, max_new_tokens, generator=generator)
