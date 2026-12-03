"""Generation backends. Both take token-id prompts and return raw text (greedy)."""


def _per_prompt(max_new_tokens, n):
    """int -> [int]*n; list stays a list (one max_new_tokens per prompt)."""
    mx = [max_new_tokens] * n if isinstance(max_new_tokens, int) else list(max_new_tokens)
    assert len(mx) == n, "need one max_new_tokens per prompt"
    return mx


class MLXBackend:
    name = "mlx"

    def __init__(self, cfg):
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler
        self.model_id = cfg["model"]["mlx"]
        self.model, self.tok = load(self.model_id)
        self.sampler = make_sampler(temp=0.0)

    def generate(self, prompts, max_new_tokens):
        from mlx_lm import generate
        mx = _per_prompt(max_new_tokens, len(prompts))
        return [generate(self.model, self.tok, prompt=list(ids), max_tokens=m, sampler=self.sampler)
                for ids, m in zip(prompts, mx)]


    def generate_family(self, prompts, max_new_tokens, share=True):
        """Prompts sharing a long common prefix: prefill the prefix once, then generate each member
        from a deep copy of that cache (copy = independent; the original stays at the prefix)."""
        import copy
        import mlx.core as mx
        from mlx_lm import generate
        from mlx_lm.models.cache import make_prompt_cache
        mt = _per_prompt(max_new_tokens, len(prompts))
        n = 0
        while all(len(p) > n and p[n] == prompts[0][n] for p in prompts):
            n += 1
        n = min(n, min(len(p) for p in prompts) - 1)  # keep >= 1 suffix token per member
        if not share or len(prompts) < 2 or n < 1:
            return self.generate(prompts, max_new_tokens)
        cache = make_prompt_cache(self.model)
        for i in range(0, n, 2048):
            self.model(mx.array(prompts[0][i:min(i + 2048, n)])[None], cache=cache)
            mx.eval([c.state for c in cache])
        return [generate(self.model, self.tok, prompt=list(ids[n:]), max_tokens=m, sampler=self.sampler,
                         prompt_cache=copy.deepcopy(cache)) for ids, m in zip(prompts, mt)]


class VLLMBackend:
    name = "vllm"

    def __init__(self, cfg):
        from vllm import LLM  # lazy: not installed on the Mac
        self.model_id = cfg["model"]["vllm"]
        self.seed = cfg["seed"]
        self.llm = LLM(model=self.model_id, tokenizer=cfg["tokenizer"], dtype="half",
                       max_model_len=cfg["max_model_len"], enable_prefix_caching=True,
                       gpu_memory_utilization=0.90, seed=cfg["seed"])

    def generate(self, prompts, max_new_tokens):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        sp = [SamplingParams(temperature=0, max_tokens=m, seed=self.seed)
              for m in _per_prompt(max_new_tokens, len(prompts))]
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=list(p)) for p in prompts],
                                 sp, use_tqdm=False)
        return [o.outputs[0].text for o in outs]


def get_backend(cfg):
    return {"mlx": MLXBackend, "vllm": VLLMBackend}[cfg["backend"]](cfg)
