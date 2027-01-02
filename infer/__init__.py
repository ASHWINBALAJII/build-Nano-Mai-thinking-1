"""
a small inference engine for MAI: paged kv cache with prefix sharing , continuous batching ,
chunked prefill , paged attention (torch or flash-attn) , cuda graphs for decode , an openai
style http api , and the hooks sync rl needs (logprobs , policy versions , weight swaps)

    records.py    Sampling , Seq , Update
    pages.py      the kv page pool and prefix cache
    batcher.py    what runs each step
    attention.py  attention over the pages
    runner.py     our MAI weights run over a packed step , cuda graphs
    sampling.py   logits -> next token
    text.py       tokenizers , streaming text
    engine.py     Engine (the step loop) and Worker (engine on a thread)
    http.py       the api
    demos.py      kv-demo , attn-demo
    bench.py      the benchmark
    cli.py        what src/serve.py and nano_rl/serve.py run
"""
