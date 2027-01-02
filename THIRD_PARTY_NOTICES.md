# Third-party notices

## build-nanogpt (Andrej Karpathy)

Source: https://github.com/karpathy/build-nanogpt

The pre-training setup (model skeleton, training loop, data loading, learning-rate schedule, optimizer setup) follows this project. It covers these files:

- `src/model.py`, `src/train.py`
- `nano_rl/model.py`, `nano_rl/train_tiny.py`

The build-nanogpt README states the project is MIT licensed (the repo has no separate LICENSE file, so no year is given):

```
MIT License

Copyright (c) Andrej Karpathy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## RLHF_in_notebooks (Ashwani Kumar)

Source: https://github.com/ash80/RLHF_in_notebooks

The RLHF steps in this repo (SFT → reward model → PPO) follow this project. It covers these files:

- `src/sft.py`, `src/reward_model.py`, `src/ppo.py`, `src/rlhf_heads.py`
- `nano_rl/sft.py`, `nano_rl/reward_model.py`, `nano_rl/ppo.py`, `nano_rl/rlhf_heads.py`, `nano_rl/run_rlhf.sh`

```
MIT License

Copyright (c) 2025 Ashwani Kumar

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## tinyserve (Priyam Mazumdar), acknowledgement only

Source: https://github.com/priyammaz/tinyserve

The inference engine in `infer/` (used by `src/serve.py` and `nano_rl/serve.py`) is my own code. It does the same jobs as tinyserve (paged KV cache, prefix caching, continuous batching, chunked prefill, CUDA graphs, an OpenAI-style API), so credit to Priyam Mazumdar for that feature set, but no tinyserve code is used.

Earlier commits of this repo had an engine adapted from tinyserve. It was replaced by the current one.
