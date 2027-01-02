"""
the engine: requests in , tokens out , one step at a time

    submit()   queue a prompt
    advance()  plan a batch , run the model once , sample , return an update per sampled sequence
    cancel()   forget a request (client went away)

the rl hooks live here too: a policy version on every request , and update_weights() to swap
in a new checkpoint between rollout phases.

Worker puts the engine on its own thread so the async http server never blocks on the gpu.
"""
import asyncio
import os
import queue
import threading
import traceback
import uuid
from dataclasses import dataclass

import torch

from .attention import HAVE_FLASH
from .batcher import Batcher
from .pages import PagePool
from .records import Sampling, Seq, Update
from .runner import Runner
from .sampling import draw
from .text import TextStream


@dataclass
class Settings:
    ckpt: str                  # one of our .pt checkpoints
    device: str = ""           # "" = cuda , else mps , else cpu
    dtype: torch.dtype = torch.bfloat16
    max_len: int = 1024        # prompt + output
    backend: str = "flash_attn"  # "flash_attn" (cuda) | "torch" (anywhere)
    page_size: int = 0         # tokens per page , 0 = 256 for flash , 16 otherwise
    kv_pages: int = 0          # 0 = fill the gpu (cuda) or 512 (mac / cpu)
    gpu_share: float = 0.85    # how much of the gpu we may fill
    max_batch: int = 128       # sequences in flight
    step_tokens: int = 2048    # token budget of one step
    prefix_cache: bool = True
    graphs: bool = True        # cuda graphs for decode
    seed: int = 0

    def settle(self):
        if not self.device:
            self.device = next(d for d, ok in (("cuda", torch.cuda.is_available()),
                                               ("mps", torch.backends.mps.is_available()), ("cpu", True)) if ok)
        flash_ok = self.device == "cuda" and HAVE_FLASH
        if self.backend == "flash_attn" and not flash_ok:
            if self.device == "cuda":
                print("[infer] flash_attn is not installed , falling back to torch attention")
            self.backend = "torch"
        self.graphs = self.graphs and self.backend == "flash_attn"   # torch path loops in python , cant be captured
        self.page_size = self.page_size or (256 if self.backend == "flash_attn" else 16)
        return self


def read_checkpoint(path: str):
    from model import MAIConfig   # model.py next to the launcher (src/ or nano_rl/)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model"]
    if any(k.startswith("llm.") for k in sd):   # rlhf checkpoints wrap the lm in .llm
        sd = {k[4:]: v for k, v in sd.items() if k.startswith("llm.")}
    return MAIConfig(**ck["config"]), sd


def load_into(model, sd):
    # copies into the existing tensors , so dtype / device / captured graphs stay valid
    missing, extra = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith("f_global")]   # older checkpoints
    if missing or extra:
        raise RuntimeError(f"checkpoint does not fit the model: missing {missing[:4]} extra {extra[:4]}")


class InferenceEngine:
    def __init__(self, st: Settings, tok):
        from model import MAI
        self.st = st.settle()
        self.tok = tok    # eot , vocab , encode , decode
        conf, sd = read_checkpoint(st.ckpt)
        if st.max_len > conf.block_size:
            raise ValueError(f"--max-model-len {st.max_len} is past what the model was trained on ({conf.block_size})")
        model = MAI(conf)
        load_into(model, sd)
        model.to(device=st.device, dtype=st.dtype).eval()
        self.vocab = conf.vocab_size

        n_pages = st.kv_pages or self._fit_pages(conf)
        need = -(-st.max_len // st.page_size)
        if n_pages - 1 < need:
            raise ValueError(f"only {n_pages - 1} kv pages , one full length sequence needs {need}")
        self.pool = PagePool(n_pages, st.page_size, st.prefix_cache)
        self.batcher = Batcher(self.pool, st.max_batch, st.step_tokens)
        self.runner = Runner(model, n_pages, st.page_size, st.backend == "flash_attn")
        if st.graphs:
            self.runner.capture(st.max_batch, st.max_len)
        try:
            self.gen = torch.Generator(device=st.device).manual_seed(st.seed)
        except RuntimeError:
            self.gen = torch.Generator().manual_seed(st.seed)
        self.live: dict[str, tuple[Seq, TextStream]] = {}
        self.version = 0
        self.paused = False
        print(f"[infer] {os.path.basename(st.ckpt)} on {st.device} ({str(st.dtype)[6:]}) , "
              f"{n_pages - 1} kv pages of {st.page_size} tokens , {st.backend} attention", flush=True)

    def _fit_pages(self, conf):
        if self.st.device != "cuda":
            return 512
        elem = torch.tensor([], dtype=self.st.dtype).element_size()
        per_page = conf.n_layer * 2 * self.st.page_size * conf.n_kv_head * conf.head_dim * elem
        unused, whole = torch.cuda.mem_get_info()
        others = whole - unused                       # weights , graphs , other processes
        return max(2, int((whole * self.st.gpu_share - others) // per_page))

    # ---------- requests ----------
    def encode(self, text: str) -> list[int]:
        # every pretraining document started with eot , prompts do too
        return [self.tok.eot] + self.tok.encode(text)

    def to_ids(self, prompt) -> list[int]:
        # text gets eot + tokens , a list is taken as token ids already
        return list(prompt) if not isinstance(prompt, str) else self.encode(prompt)

    def problem(self, ids) -> str | None:
        # why these prompt ids cant be served , None if they can
        if not 0 < len(ids) < self.st.max_len:
            return f"prompt is {len(ids)} tokens , it has to be 1 to {self.st.max_len - 1} (--max-model-len)"
        if not all(isinstance(t, int) and 0 <= t < self.vocab for t in ids):
            return f"prompt token ids have to be ints in [0 , {self.vocab})"
        return None

    def submit(self, prompt, sampling: Sampling, sid: str | None = None) -> str:
        ids = self.to_ids(prompt)
        why = self.problem(ids)
        if why:
            raise ValueError(why)
        sid = sid or uuid.uuid4().hex
        seq = Seq(sid, ids, sampling, self.version)
        self.live[sid] = (seq, TextStream(self.tok))
        self.batcher.submit(seq)
        return sid

    def cancel(self, sid: str):
        if self.live.pop(sid, None) is not None:
            self.batcher.drop(sid)

    def busy(self):
        return not self.batcher.idle()

    def advance(self) -> list[Update]:
        work = self.batcher.plan()
        if not work:
            return []
        logits = self.runner.run(work)
        for w in work:
            w.seq.done_kv += w.count
            self.pool.publish(w.seq)
        seqs = [w.seq for w in work if w.samples]
        if not seqs:      # only prompt chunks this step , nothing to sample yet
            return []
        forced = [s.sampling.forced_token_ids[s.n_out] if s.sampling.forced_token_ids else None for s in seqs]
        ids, lps, logp = draw(logits, [s.sampling for s in seqs], self.gen, forced)
        updates = []
        for r, (s, t, lp) in enumerate(zip(seqs, ids, lps)):
            s.ids.append(t)
            s.lps.append(lp)
            if s.sampling.return_logprobs:
                s.dists.append(logp[r].cpu())
            if t == self.tok.eot and not s.sampling.ignore_eos:
                s.finish = "stop"
            elif s.n_out >= s.sampling.max_tokens or len(s.ids) >= self.st.max_len:
                s.finish = "length"
            if s.finish:
                self.batcher.retire(s)
            updates.append(self._report(s))
        return updates

    def _report(self, s: Seq) -> Update:
        done = s.finish is not None
        _, stream = self.live[s.sid]
        text, delta = stream.push(s.out_ids, done)
        if done:
            del self.live[s.sid]
        return Update(s.sid, text, delta, s.ids[:s.n_prompt], s.out_ids, list(s.lps), done, s.finish,
                      s.cached or 0, s.v_start, self.version, list(s.dists))

    def generate(self, prompts: list, sampling: Sampling | list[Sampling]) -> list[Update]:
        # offline: queue everything , step until empty , results in prompt order
        if not isinstance(sampling, list):
            sampling = [sampling for _ in prompts]
        order = [self.submit(prompt, how) for prompt, how in zip(prompts, sampling)]
        final = {}
        while self.busy():
            final.update((u.sid, u) for u in self.advance() if u.finished)
        return [final[sid] for sid in order]

    # ---------- rl ----------
    def update_weights(self, path: str, version: int | None = None) -> int:
        # only between rollout phases , the k/v of running requests would come from two policies
        if self.busy():
            raise RuntimeError("requests are still running , pause and drain first")
        _, sd = read_checkpoint(path)
        load_into(self.runner.model, sd)
        self.runner.refresh_head()
        self.pool.forget_prefixes()
        self.version = self.version + 1 if version is None else version
        return self.version


class Worker:
    """the engine on a background thread. the async side sends messages in , updates come
    back through one asyncio queue per request"""

    def __init__(self, engine: InferenceEngine):
        self.eng = engine
        self.inbox: queue.Queue = queue.Queue()
        self.outboxes: dict[str, tuple] = {}
        threading.Thread(name="engine", daemon=True, target=self._run).start()

    def _send(self, sid, item):
        box = self.outboxes.get(sid)
        if box:
            loop, q = box
            loop.call_soon_threadsafe(q.put_nowait, item)

    def _on_submit(self, sid, prompt, sampling):
        try:
            self.eng.submit(prompt, sampling, sid)
        except Exception as err:
            self._send(sid, err)

    def _on_call(self, fn, args, loop, fut):
        try:
            loop.call_soon_threadsafe(fut.set_result, fn(*args))
        except Exception as err:
            loop.call_soon_threadsafe(fut.set_exception, err)

    def _handle(self, msg):
        handlers = {"submit": self._on_submit, "cancel": self.eng.cancel, "call": self._on_call}
        handlers[msg[0]](*msg[1:])

    def _drain(self):
        while not self.inbox.empty():
            self._handle(self.inbox.get_nowait())

    def _run(self):
        while True:
            if not self.eng.busy():
                self._handle(self.inbox.get())   # nothing to do , sleep until a message comes
            self._drain()
            if not self.eng.busy():
                continue
            try:
                updates = self.eng.advance()
            except Exception as err:
                # a broken step would repeat forever , fail everything in flight instead
                traceback.print_exc()
                for sid in list(self.eng.live):
                    self.eng.cancel(sid)
                    self._send(sid, RuntimeError(f"engine step failed: {err}"))
                continue
            for u in updates:
                self._send(u.sid, u)

    async def stream(self, prompt, sampling: Sampling):
        sid = uuid.uuid4().hex
        box = asyncio.Queue()
        loop = asyncio.get_running_loop()
        self.outboxes[sid] = (loop, box)
        self.inbox.put(("submit", sid, prompt, sampling))
        done = False
        try:
            while not done:
                item = await box.get()
                if isinstance(item, Exception):
                    done = True
                    raise item
                done = item.finished
                yield item
        finally:
            self.outboxes.pop(sid, None)
            if not done:    # client left halfway
                self.inbox.put(("cancel", sid))

    async def call(self, fn, *args):
        # run fn on the engine thread between two steps
        loop = asyncio.get_running_loop()
        answer = loop.create_future()
        self.inbox.put(("call", fn, args, loop, answer))
        return await answer
