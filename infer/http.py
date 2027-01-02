"""
openai style http api over the worker

    POST /v1/completions        prompt (text or token ids) -> text , optional sse streaming
    POST /v1/chat/completions   messages -> a plain "role: text" transcript -> text
    GET  /v1/models  /health  /metrics

rl extras (what the orchestrator needs to build a trajectory):
    "return_logprobs": true  -> prompt / completion token ids , per token logprobs and the
                                policy version at the start and end of the request
    GET  /v1/policy            current policy version
    POST /admin/pause          stop taking new requests
    POST /admin/update_weights {"path": ..., "policy_version": ...} (only while paused)
    POST /admin/resume
"""
import json
import time
import uuid

from .engine import Worker
from .records import Sampling, Update

SSE = "text/event-stream"
SSE_END = "data: [DONE]\n\n"   # openai's end of stream marker


def transcript(messages) -> str:
    # our model never saw a chat template , so a chat is just lines of "role: text"
    # ending where the assistant should start talking
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"


def as_text(content):
    # content may come as a list of parts , keep the text ones
    if not isinstance(content, list):
        return content
    return "".join(part["text"] for part in content if part.get("type") == "text" and "text" in part)


def first_set(body: dict, keys, fallback):
    return next((body[k] for k in keys if body.get(k) is not None), fallback)


def create_app(worker: Worker, name: str):
    from fastapi import FastAPI
    from fastapi.requests import Request
    from fastapi.responses import JSONResponse
    from fastapi.responses import StreamingResponse

    eng = worker.eng
    app = FastAPI(title="MAI inference")

    def refuse(why: str, status: int = 400):
        err = dict(message=why, type="invalid_request_error")
        return JSONResponse(dict(error=err), status_code=status)

    def read_sampling(body: dict, prompt_len: int) -> Sampling:
        room = eng.st.max_len - prompt_len   # no max_tokens = fill the rest of the context
        cap = first_set(body, ("max_completion_tokens", "max_tokens"), room)
        return Sampling(max_tokens=min(cap, room),
                        temperature=first_set(body, ("temperature",), 1.0),
                        top_k=first_set(body, ("top_k",), -1),
                        top_p=first_set(body, ("top_p",), 1.0),
                        ignore_eos=bool(body.get("ignore_eos")))

    def usage_of(u: Update) -> dict:
        n_out = len(u.out_ids)
        return dict(prompt_tokens=u.n_prompt, completion_tokens=n_out, total_tokens=u.n_prompt + n_out,
                    prompt_tokens_details=dict(cached_tokens=u.n_cached))

    async def serve(prompt, body: dict, chat: bool):
        if eng.paused:
            return refuse("paused while the trainer swaps weights", 503)
        ids = eng.to_ids(prompt)
        why = eng.problem(ids)
        if why:
            return refuse(why)
        sampling = read_sampling(body, len(ids))
        live = bool(body.get("stream"))
        kind = "chat.completion" if chat else "text_completion"
        meta = dict(id=f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex}", created=int(time.time()), model=name)

        def entry(u: Update, text: str) -> dict:
            if not chat:
                return dict(index=0, text=text, finish_reason=u.reason)
            slot = "delta" if live else "message"
            return {"index": 0, slot: dict(role="assistant", content=text), "finish_reason": u.reason}

        if live:
            async def sse_chunks():
                async for u in worker.stream(ids, sampling):
                    piece = dict(meta, object=kind + ".chunk" if chat else kind, choices=[entry(u, u.delta)])
                    if u.finished:
                        piece["usage"] = usage_of(u)
                    yield "data: " + json.dumps(piece) + "\n\n"
                yield SSE_END
            return StreamingResponse(sse_chunks(), media_type=SSE)

        final = None
        try:
            async for u in worker.stream(ids, sampling):
                final = u
        except Exception as err:
            return refuse(f"generation failed: {err}", 500)
        out = entry(final, final.text)
        if body.get("return_logprobs") or body.get("logprobs"):
            out.update(prompt_token_ids=final.prompt_ids, completion_token_ids=final.out_ids,
                       logprobs=final.logprobs, policy_version=final.v_start, policy_version_end=final.v_end)
        return JSONResponse(dict(meta, object=kind, choices=[out], usage=usage_of(final),
                                 policy_version=final.v_start))

    async def text_route(req: Request):
        payload = await req.json()
        return await serve(payload["prompt"], payload, chat=False)

    async def chat_route(req: Request):
        payload = await req.json()
        turns = [dict(m, content=as_text(m.get("content"))) for m in payload["messages"]]
        return await serve(transcript(turns), payload, chat=True)

    async def list_models():
        card = dict(id=name, object="model", created=0, owned_by="mai", max_model_len=eng.st.max_len,
                    vocab_size=eng.vocab)
        return dict(object="list", data=[card])

    async def status():
        b = eng.batcher
        return dict(status="paused" if eng.paused else "ok", model=name, policy_version=eng.version,
                    paused=eng.paused, running=len(b.active), waiting=len(b.queue))

    async def load():
        b = eng.batcher
        return dict(running=len(b.active), waiting=len(b.queue), free_kv_blocks=eng.pool.n_idle)

    async def policy():
        return dict(policy_version=eng.version, paused=eng.paused)

    # sync rl: pause -> trainer trains -> update_weights -> resume
    def toggle(paused: bool):
        async def route():
            eng.paused = paused
            return dict(paused=paused, policy_version=eng.version)
        return route

    async def swap(req: Request):
        payload = await req.json()
        if not eng.paused:
            return refuse("pause before updating weights", 409)
        try:
            v = await worker.call(eng.update_weights, payload["path"], payload.get("policy_version"))
        except Exception as err:
            return refuse(f"update_weights failed: {err}", 500)
        return dict(policy_version=v)

    routes = [
        ("POST", "/v1/completions", text_route),
        ("POST", "/v1/chat/completions", chat_route),
        ("GET", "/v1/models", list_models),
        ("GET", "/health", status),
        ("GET", "/metrics", load),
        ("GET", "/v1/policy", policy),
        ("POST", "/admin/pause", toggle(True)),
        ("POST", "/admin/resume", toggle(False)),
        ("POST", "/admin/update_weights", swap),
    ]
    for method, path, fn in routes:
        app.add_api_route(path, fn, methods=[method])
    return app
