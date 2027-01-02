"""
command line shared by src/serve.py (full model) and nano_rl/serve.py (tiny model)

    serve      http api on --host:--port
    generate   one prompt , print the result
    kv-demo    walk the page pool through a few requests (no model needed)
    attn-demo  paged attention vs dense attention (no model needed)
    bench      naive batching vs the engine vs the engine with prefix caching
"""
import argparse
import os

import torch

COMMANDS = ("serve", "generate", "kv-demo", "attn-demo", "bench")

# flag , type , default , Settings field it feeds (None = used by the cli only) , help
OPTIONS = [
    ("--model", str, "log/latest.pt", "ckpt", "checkpoint: latest.pt , sft_model.pt , ppo_model.pt ..."),
    ("--device", str, "", "device", "'' = cuda , else mps , else cpu"),
    ("--dtype", str, "bfloat16", "dtype", "float32 keeps served logprobs equal to the trainer's (rl needs that)"),
    ("--max-model-len", int, 1024, "max_len", "prompt + output tokens"),
    ("--attention-backend", str, "flash_attn", "backend", "flash_attn (cuda) or torch (anywhere)"),
    ("--num-kv-blocks", int, 0, "kv_pages", "kv pages , 0 = size from gpu memory"),
    ("--gpu-memory-utilization", float, 0.85, "gpu_share", "share of the gpu we may fill"),
    ("--max-num-seqs", int, 128, "max_batch", "sequences in flight"),
    ("--max-num-batched-tokens", int, 2048, "step_tokens", "token budget per step"),
    ("--seed", int, 0, "seed", "sampling seed"),
    ("--host", str, "127.0.0.1", None, "127.0.0.1 = only this machine can reach it"),
    ("--port", int, 8000, None, "http port"),
    ("--policy-version", int, 0, None, "which rl policy these weights are"),
    ("--prompt", str, "", None, "generate: the prompt"),
    ("--max-tokens", int, 64, None, "generate: tokens to make"),
    ("--temperature", float, 0.0, None, "generate: 0 = greedy"),
    ("--bench-num-prompts", int, 100, None, "bench: how many prompts"),
    ("--bench-bins", str, "1,64,256,512", None, "bench: prompt length bin edges in tokens"),
    ("--bench-max-tokens", int, 256, None, "bench: new tokens per prompt"),
    ("--bench-static-batch-size", int, 16, None, "bench: batch size of the naive run"),
    ("--bench-prefix-tokens", int, 128, None, "bench: shared system prompt length , 0 = none"),
]
# on/off flags: flag , Settings field , value when the flag is given , help
SWITCHES = [
    ("--no-cuda-graphs", "graphs", False, "run decode steps eagerly"),
    ("--no-prefix-caching", "prefix_cache", False, "never reuse k/v across requests"),
    ("--ignore-eos", None, True, "bench: every request makes exactly --bench-max-tokens"),
]
CHOICES = {"--dtype": ["float32", "bfloat16"], "--attention-backend": ["flash_attn", "torch"]}


def build_parser(overrides: dict):
    p = argparse.ArgumentParser(description="MAI inference engine")
    p.add_argument("command", choices=COMMANDS)
    for flag, kind, default, _, note in OPTIONS:
        p.add_argument(flag, type=kind, default=overrides.get(flag, default), choices=CHOICES.get(flag), help=note)
    for flag, _, value, note in SWITCHES:
        p.add_argument(flag, action="store_const", const=value, default=not value, help=note)
    return p


def settings_from(args) -> dict:
    # everything the engine needs , pulled out of the parsed flags
    attr = lambda flag: getattr(args, flag[2:].replace("-", "_"))
    picked = {field: attr(flag) for flag, _, _, field, _ in OPTIONS if field}
    picked.update({field: attr(flag) for flag, field, _, _ in SWITCHES if field})
    picked["dtype"] = getattr(torch, picked["dtype"])
    return picked


def main(tok, **overrides):
    # overrides: launcher defaults , e.g. prompt="..." , max_model_len=256 , dtype="float32"
    args = build_parser({"--" + k.replace("_", "-"): v for k, v in overrides.items()}).parse_args()

    if args.command in ("kv-demo", "attn-demo"):
        from .demos import attention_check, pages_demo
        if args.command == "kv-demo":
            pages_demo()
        else:
            attention_check(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        return

    from .engine import InferenceEngine, Settings, Worker
    from .records import Sampling
    base = settings_from(args)
    if args.command == "bench":
        from .bench import run_bench
        run_bench(args, base, tok)
        return

    engine = InferenceEngine(Settings(**base), tok)
    engine.version = args.policy_version
    if args.command == "generate":
        how = Sampling(temperature=args.temperature, max_tokens=args.max_tokens)
        print(args.prompt + engine.generate([args.prompt], how)[0].text)
        return

    import uvicorn
    from .http import create_app
    label = os.path.basename(args.model)
    print(f"[infer] serving {label} on http://{args.host}:{args.port}", flush=True)
    uvicorn.run(create_app(Worker(engine), label), host=args.host, port=args.port, log_level="warning")
