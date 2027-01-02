"""
checks for the inference engine , no checkpoint or gpu needed: builds a small random MAI
(6 layers , 32 token window so the sliding window really kicks in) and checks the engine
against model.forward , which is what training and the rl trainer use

    python tests/test_infer.py
"""
import asyncio
import dataclasses
import os
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[1:1] = [ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "nano_rl")]

import model as M
import tokenizer
from infer.engine import InferenceEngine, Settings, Worker
from infer.records import Sampling
from infer.text import ByteTokens

TOK = ByteTokens(tokenizer)
TMP = tempfile.mkdtemp()
TEXTS = ["this movie was", "the acting is great but the plot is thin and slow", "x" * 70, "a film about a dog",
         "i did not like the ending at all , it went on and on and never", "ok"]


def make_ckpt(name, seed):
    torch.manual_seed(seed)
    conf = M.MAIConfig(n_layer=6, n_embd=64, n_head=2, n_kv_head=1, head_dim=32, num_experts=4, top_k=2,
                       window_size=32, block_size=128, vocab_size=tokenizer.VOCAB_SIZE, dropout=0.0)
    m = M.MAI(conf)
    for n, p in m.named_parameters():   # post norms start at 0 , give them weight so every layer counts
        if "post" in n:
            torch.nn.init.normal_(p, 1.0, 0.2)
    path = os.path.join(TMP, name)
    torch.save({"model": m.state_dict(), "config": dataclasses.asdict(conf)}, path)
    return path, m.eval()


CKPT, MODEL = make_ckpt("a.pt", 0)
CKPT_B, MODEL_B = make_ckpt("b.pt", 1)
PROMPTS = [[TOK.eot] + TOK.encode(t) for t in TEXTS]
GREEDY = Sampling(temperature=0.0, max_tokens=40)


def engine(**kw):
    st = dict(ckpt=CKPT, dtype=torch.float32, device="cpu", max_len=128, backend="torch")
    return InferenceEngine(Settings(**{**st, **kw}), TOK)


@torch.no_grad()
def forward_logprobs(model, prompt, out):
    logits, _, _ = model(torch.tensor([prompt + out]))
    return logits.float().log_softmax(-1)[0, len(prompt) - 1:-1]


def test_matches_model_forward():
    for p, u in zip(PROMPTS, engine().generate(PROMPTS, GREEDY)):
        ref = forward_logprobs(MODEL, p, u.out_ids)
        assert u.out_ids == ref.argmax(-1).tolist(), "greedy picks differ from model.forward"
        got = torch.tensor(u.logprobs)
        want = ref.gather(1, torch.tensor(u.out_ids)[:, None]).squeeze(1)
        assert (got - want).abs().max() < 1e-4


def test_full_distributions():
    forced = [104, 105, 33, 32, 101]
    u = engine().generate([PROMPTS[1]], Sampling(max_tokens=5, forced_token_ids=forced, return_logprobs=True))[0]
    assert u.out_ids == forced
    assert (torch.stack(u.dists) - forward_logprobs(MODEL, PROMPTS[1], forced)).abs().max() < 1e-4


def test_scheduling_does_not_change_results():
    want = [u.out_ids for u in engine().generate(PROMPTS, GREEDY)]
    for kw in (dict(step_tokens=5), dict(page_size=4), dict(max_batch=2), dict(prefix_cache=False)):
        assert [u.out_ids for u in engine(**kw).generate(PROMPTS, GREEDY)] == want, kw


def test_preemption_when_pages_run_out():
    want = [u.out_ids for u in engine().generate(PROMPTS * 3, GREEDY)]
    e = engine(kv_pages=9, max_len=128)   # 8 usable pages of 16 , one long sequence fits , not all
    assert [u.out_ids for u in e.generate(PROMPTS * 3, GREEDY)] == want
    assert e.batcher.n_bumped > 0, "expected sequences to be pushed back"
    assert e.pool.n_idle == 8, "pages leaked"


def test_prefix_cache():
    e = engine()
    first = e.generate(PROMPTS, GREEDY)
    again = e.generate(PROMPTS, GREEDY)
    assert [u.out_ids for u in first] == [u.out_ids for u in again]
    assert sum(u.n_cached for u in again) > 0
    assert all(u.n_cached < len(p) for u, p in zip(again, PROMPTS)), "the last prompt token must always run"


def test_stop_length_and_rejects():
    e = engine()
    u = e.generate(["hi"], Sampling(max_tokens=9, forced_token_ids=[33, TOK.eot, 65]))[0]
    assert (u.reason, u.text, u.out_ids) == ("stop", "!", [33, TOK.eot])
    u = e.generate(["y" * 120], Sampling(temperature=0.0, max_tokens=50))[0]
    assert u.reason == "length" and len(u.prompt_ids) + len(u.out_ids) == 128
    u = e.generate(["hi"], Sampling(temperature=0.0, max_tokens=7, ignore_eos=True))[0]
    assert len(u.out_ids) == 7
    for bad in ("z" * 200, [999], []):
        try:
            e.submit(bad, GREEDY)
            raise AssertionError(f"accepted {bad!r}")
        except ValueError:
            pass


def test_utf8_never_split():
    text = "héllo ✓ 😀"
    e = engine()
    e.submit("a", Sampling(max_tokens=len(text.encode()), forced_token_ids=list(text.encode())))
    deltas = []
    while e.busy():
        deltas += [u.delta for u in e.advance()]
    assert "".join(deltas) == text and not any("\ufffd" in d for d in deltas)


def test_sampling():
    hot = Sampling(temperature=1.0, max_tokens=20)
    a = engine(seed=5).generate(PROMPTS, hot)
    b = engine(seed=5).generate(PROMPTS, hot)
    assert [u.out_ids for u in a] == [u.out_ids for u in b], "same seed should repeat"
    greedy = [u.out_ids for u in engine().generate(PROMPTS, Sampling(temperature=0.0, max_tokens=20))]
    assert [u.out_ids for u in engine().generate(PROMPTS, Sampling(temperature=0.7, top_k=1, max_tokens=20))] == greedy
    assert [u.out_ids for u in engine().generate(PROMPTS, Sampling(temperature=0.7, top_p=1e-6, max_tokens=20))] == greedy
    # first token frequencies follow the model (top 10 tokens + the rest)
    n = 3000
    firsts = torch.tensor([u.out_ids[0] for u in engine(seed=1).generate([PROMPTS[0]] * n, Sampling(max_tokens=1))])
    probs = forward_logprobs(MODEL, PROMPTS[0], [0])[0].exp()
    top = probs.topk(10).indices
    seen = torch.stack([(firsts == t).float().mean() for t in top])
    tv = 0.5 * ((seen - probs[top]).abs().sum() + (seen.sum() - probs[top].sum()).abs())
    assert tv < 0.05, f"total variation {tv:.3f}"


def test_update_weights():
    e = engine()
    before = e.generate(PROMPTS, GREEDY)
    assert e.update_weights(CKPT_B) == 1 and e.pool.by_key == {}
    after = e.generate(PROMPTS, GREEDY)
    for p, u in zip(PROMPTS, after):
        assert u.out_ids == forward_logprobs(MODEL_B, p, u.out_ids).argmax(-1).tolist()
        assert u.v_start == u.v_end == 1
    assert [u.out_ids for u in before] != [u.out_ids for u in after]
    assert e.update_weights(CKPT, 7) == 7


def test_http_api():
    from fastapi.testclient import TestClient
    from infer.http import create_app
    e = engine()
    with TestClient(create_app(Worker(e), "a.pt")) as c:
        assert c.get("/health").json()["status"] == "ok"
        assert c.get("/v1/models").json()["data"][0]["vocab_size"] == tokenizer.VOCAB_SIZE
        r = c.post("/v1/completions", json={"prompt": TEXTS[0], "temperature": 0, "max_tokens": 12,
                                            "return_logprobs": True}).json()
        ch = r["choices"][0]
        assert ch["prompt_token_ids"] == PROMPTS[0] and len(ch["completion_token_ids"]) == 12
        assert ch["policy_version"] == ch["policy_version_end"] == r["policy_version"] == 0
        assert r["usage"] == {"prompt_tokens": len(PROMPTS[0]), "completion_tokens": 12,
                              "total_tokens": len(PROMPTS[0]) + 12, "prompt_tokens_details": {"cached_tokens": 0}}
        ref = forward_logprobs(MODEL, PROMPTS[0], ch["completion_token_ids"])
        assert ch["completion_token_ids"] == ref.argmax(-1).tolist()
        chat = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hey"}],
                                                    "temperature": 0, "max_tokens": 5}).json()
        assert chat["choices"][0]["message"]["role"] == "assistant"
        lines = [l for l in c.post("/v1/completions", json={"prompt": "ab", "max_tokens": 6, "temperature": 0,
                                                             "stream": True}).text.split("\n\n") if l]
        assert lines[-1] == "data: [DONE]" and len(lines) == 7
        assert c.post("/v1/completions", json={"prompt": "q" * 300}).status_code == 400
        assert c.post("/admin/update_weights", json={"path": CKPT_B}).status_code == 409
        c.post("/admin/pause")
        assert c.post("/v1/completions", json={"prompt": "hi"}).status_code == 503
        assert c.post("/admin/update_weights", json={"path": CKPT_B, "policy_version": 3}).json() == {"policy_version": 3}
        c.post("/admin/resume")
        r = c.post("/v1/completions", json={"prompt": "hi", "max_tokens": 3, "return_logprobs": True}).json()
        assert r["choices"][0]["policy_version"] == 3


def test_client_leaving_frees_pages():
    e = engine()
    w = Worker(e)
    idle = e.pool.n_idle

    async def leave_early():
        async for u in w.stream(PROMPTS[1], Sampling(temperature=0.0, max_tokens=60)):
            if len(u.out_ids) == 3:
                break
        for _ in range(100):
            await asyncio.sleep(0.01)
            if not e.busy():
                break
    asyncio.run(leave_early())
    assert not e.busy() and e.pool.n_idle == idle


if __name__ == "__main__":
    names = [n for n in dir() if n.startswith("test_")]
    for n in names:
        globals()[n]()
        print(f"ok   {n}")
    print(f"all {len(names)} passed")
