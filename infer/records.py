"""
the small records the engine passes around: how to sample , one sequence in flight ,
and the update a caller gets back after every step
"""
from dataclasses import dataclass, field


@dataclass
class Sampling:
    max_tokens: int = 64
    temperature: float = 1.0     # 0 = always the top token
    top_k: int = -1              # -1 = off
    top_p: float = 1.0           # 1 = off
    ignore_eos: bool = False     # keep going past eot (benchmarks want fixed lengths)
    return_logprobs: bool = False  # also keep the full log distribution at every step
    forced_token_ids: list[int] | None = None  # tests: feed these instead of sampling


class Seq:
    """one request from the moment it arrives until it finishes"""

    def __init__(self, sid: str, prompt_ids: list[int], sampling: Sampling, version: int):
        self.sid = sid
        self.ids = list(prompt_ids)   # prompt , then every token we pick gets appended
        self.n_prompt = len(prompt_ids)
        self.sampling = sampling
        self.done_kv = 0      # how many of ids already have k/v sitting in the cache
        self.pages: list[int] = []
        self.keys: list[int] = []     # prefix keys of full pages , filled lazily
        self.n_pub = 0        # pages of ours already offered to the prefix cache
        self.cached = None    # prompt tokens we got for free from the prefix cache
        self.lps: list[float] = []    # logprob of every picked token
        self.dists = []       # full log distributions , only if asked for
        self.finish = None    # "stop" | "length"
        self.v_start = version

    @property
    def n_out(self):
        return len(self.ids) - self.n_prompt

    @property
    def out_ids(self):
        return self.ids[self.n_prompt:]

    @property
    def pending(self):
        # tokens that still need a trip through the model
        return len(self.ids) - self.done_kv


@dataclass
class Update:
    sid: str
    text: str             # everything generated so far
    delta: str            # the new bit since the last update
    prompt_ids: list[int]
    out_ids: list[int]
    logprobs: list[float]
    finished: bool        # last update for this request
    reason: str | None
    n_cached: int         # prompt tokens read from the prefix cache
    v_start: int          # policy version when the request was admitted
    v_end: int            # and when this update was made
    dists: list = field(default_factory=list)

    @property
    def n_prompt(self):
        return len(self.prompt_ids)
