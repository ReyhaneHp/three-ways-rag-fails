"""Diagnose the C-at-4k collapse seen on vLLM/T4 but not on MLX.
Usage: python -m scripts.diag_c <variant>   (one variant per process)
Same 6 questions as results/mac_c_check (n=6, seed 42): prints B and C(4000) predictions."""
import os
import sys

V = sys.argv[1]
if V == "flex":
    os.environ["VLLM_ATTENTION_BACKEND"] = "FLEX_ATTENTION"
if V == "xformers":
    os.environ["VLLM_ATTENTION_BACKEND"] = "XFORMERS"

import yaml
from transformers import AutoTokenizer

from src.conditions import build_items
from src.data import build_samples, normalize_answer

cfg = yaml.safe_load(open("configs/default.yaml"))
cfg.update(n_questions=6, n_trap=0, lengths=[4000], conditions=["B", "C"])
all_qs, main, trap, _ = build_samples(cfg["data_path"], 6, 0, cfg["seed"])
tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
items = build_items(tok, cfg, all_qs, main, trap)
gold = {q.qid: q.answer for q in main}

from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

kw = dict(model=cfg["model"]["vllm"], tokenizer=cfg["tokenizer"], dtype="half",
          max_model_len=cfg["max_model_len"], gpu_memory_utilization=0.90, seed=cfg["seed"],
          enable_prefix_caching=True)
if V in ("nocache", "nochunk"):
    kw["enable_prefix_caching"] = False
if V == "nochunk":
    kw.update(enable_chunked_prefill=False, max_num_batched_tokens=cfg["max_model_len"])
if V == "eager":
    kw["enforce_eager"] = True
if V == "gptq":
    kw["model"] = "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4"
llm = LLM(**kw)
outs = llm.generate([TokensPrompt(prompt_token_ids=list(i.prompt_ids)) for i in items],
                    SamplingParams(temperature=0, max_tokens=32), use_tqdm=False)
em = {}
for it, o in zip(items, outs):
    p = o.outputs[0].text
    ok = normalize_answer(p) == normalize_answer(gold[it.qid])
    em.setdefault(it.condition, []).append(ok)
    print(f"DIAG {V} {it.condition} {it.level} | {gold[it.qid]} | {p[:90]!r}")
print(f"DIAG {V} SUMMARY", {c: f"{sum(v)}/{len(v)}" for c, v in em.items()}, flush=True)
