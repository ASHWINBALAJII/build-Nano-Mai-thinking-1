"""
picks what runs in the next forward pass

continuous batching: sequences join and leave between any two steps , nobody waits for the
slowest one in the batch. each step has a token budget:
  1. sequences already running go first , one token each when decoding , or the next chunk
     of their prompt if it was too long for one step (chunked prefill)
  2. whatever budget is left admits new sequences from the queue
if the pool runs out of pages the newest running sequence is pushed back to the front of the
queue and its pages freed. it gets recomputed later (often straight from the prefix cache).
"""
from collections import deque
from dataclasses import dataclass

from .pages import PagePool
from .records import Seq


@dataclass
class Work:
    seq: Seq
    start: int     # first token position fed this step
    count: int     # how many tokens

    @property
    def samples(self):
        # only sample once the whole sequence so far has been through the model
        return self.start + self.count == len(self.seq.ids)


class Batcher:
    def __init__(self, pool: PagePool, max_seqs: int, token_budget: int):
        self.pool = pool
        self.max_seqs = max_seqs
        self.token_budget = token_budget
        self.queue: deque[Seq] = deque()   # not holding pages yet
        self.active: list[Seq] = []        # holding pages , oldest first
        self.n_bumped = 0                  # times a sequence lost its pages (for stats)

    def submit(self, seq: Seq):
        self.queue.append(seq)

    def idle(self):
        return not self.queue and not self.active

    def retire(self, seq: Seq):
        self.active.remove(seq)
        self.pool.release(seq)

    def drop(self, sid: str):
        for s in self.active:
            if s.sid == sid:
                self.retire(s)
                return
        for s in self.queue:
            if s.sid == sid:
                self.queue.remove(s)
                return

    def _bump(self, seq: Seq):
        self.active.remove(seq)
        self.pool.release(seq)
        seq.done_kv = 0
        self.queue.appendleft(seq)
        self.n_bumped += 1

    def plan(self) -> list[Work]:
        left, work, bumped = self.token_budget, [], False

        # 1. the ones already running
        i = 0
        while i < len(self.active) and left > 0:
            s = self.active[i]
            n = min(s.pending, left)
            while not self.pool.grow(s, s.done_kv + n):
                bumped = True
                victim = self.active[-1]
                self._bump(victim)
                if victim is s:
                    break
            if s not in self.active:    # s gave up its own pages , everyone after it already did
                break
            work.append(Work(s, s.done_kv, n))
            left -= n
            i += 1

        # 2. newcomers , but not on a step where memory was already too tight
        while not bumped and self.queue and left > 0 and len(self.active) < self.max_seqs:
            s = self.queue[0]
            hits = self.pool.lookup(s)
            start = len(hits) * self.pool.size
            n = min(len(s.ids) - start, left)
            if not self.pool.grow(s, start + n, hits):
                break
            self.queue.popleft()
            s.done_kv = start
            if s.cached is None:
                s.cached = start
            self.active.append(s)
            work.append(Work(s, start, n))
            left -= n
        return work
