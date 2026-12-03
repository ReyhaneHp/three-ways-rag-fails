# Implementation design (authoritative spec for coders)

Read with: `ML-RAG-Project-Brief.md` (goals), `papers/PAPER_NOTES.md` (paper details), `data/hotpotqa/README.md` (data facts).
Already written, do not redesign: `configs/default.yaml`, `src/data.py`.

## 0. Principles
- **Prompts are built as token-id lists**, never re-tokenized text. This is required so whitespace filler has an exact token count (Qwen merges 1000 spaces into 9 tokens; one space = token id 220, assert this at startup).
- Tokenizer: `transformers.AutoTokenizer.from_pretrained(cfg.tokenizer)` for both backends. Build prompts with the model's chat template (default Qwen system prompt is kept).
- Deterministic: every random choice uses `random.Random(f"{seed}|{qid}|{condition}|{k}")` (string seeds are deterministic in Python).
- Greedy decoding (temperature 0) everywhere.
- Every generation is appended to `results/<run>/responses.jsonl` immediately after its batch finishes. Re-running skips keys already present (resumable).
- Python ≥3.10. No torch needed on Mac (MLX backend). Colab uses vLLM.

## 1. Prompt template (single shared layout)
User message text, with a literal marker `<<FILLER>>` where whitespace tokens go:

```
The following are given documents.

Document [1] (Title: {title}) {text}
Document [2] (Title: {title}) {text}
...<<FILLER>>

{INSTRUCTION}

Question: {question}
Answer:
```
- Render with `tok.apply_chat_template([{"role":"user","content":msg}], add_generation_prompt=True, tokenize=False)`, split on `<<FILLER>>`, encode each part with `add_special_tokens=False`, then `ids = part1 + [220]*n_filler + part2`. Use this exact path for **every** condition (n_filler = 0 where unused), so conditions differ only in what they are meant to differ in.
- For the recite step (G1) omit the trailing `\nAnswer:` line.
- Closed book (A): message is `{INSTR_CLOSED_IDK}\n\nQuestion: {question}\nAnswer:` (no documents, no marker).

Instructions (verbatim, from the papers):
- `INSTR_ANSWER` (Paper 2 eval): `Answer the question based on the given documents. Only give me the answer and do not output any other words.`
- `INSTR_IDK` (Paper 3 App. D): `INSTR_ANSWER + ' Please follow the following guideline when formulating your answer: if you are uncertain or don\'t know the answer, respond with "I don\'t know".'`
- `INSTR_CLOSED_IDK` (Paper 3 App. D): `Answer the question based on your own knowledge. Only give me the answer and do not output any other words. Please follow the following guideline when formulating your answer: if you are uncertain or don't know the answer, respond with "I don't know".`
- `INSTR_RECITE` (Paper 1 Fig. 12): `Read the question. Choose the documents most relevant to the question and copy them fully WORD BY WORD. Only give me the relevant documents and do not output any other words. Do not make up documents. Do not repeat documents. Use "# Document <number>" at the start of each document, then copy its full content.`

## 2. Conditions (`src/conditions.py`)
`Item` dataclass: `key, qid, condition, level, step, prompt_ids, max_new_tokens, meta(dict)`.
`key = f"{condition}|{level}|{step}|{qid}"`; `step` ∈ {`answer`, `recite`}; `level` = int (0 if none).
Paragraph lists are passed in display order; numbering is 1..n in that order.

| Cond | Questions | Paragraphs (display order) | Filler | Instruction | level |
|---|---|---|---|---|---|
| A | main | none | – | CLOSED_IDK | 0 |
| B | main | 2 gold, dataset order | 0 | ANSWER | 0 |
| B_idk | main | same as B | 0 | IDK | 0 |
| C | main | same as B | `L - len(B ids)` | ANSWER | L ∈ lengths (total prompt tokens) |
| G (step recite) | main | same as B | **same n_filler as C at L** (shares prefix with C → vLLM prefix cache) | RECITE (no "Answer:" line) | L |
| G (step answer) | main | the **recitation text** (raw model output, stripped) as the whole document block, no `Document [i]` wrapping | 0 | ANSWER | L |
| D | main | gold + top-k distractors, **randomly shuffled** | equalizer pad (§2.1) | ANSWER | k ∈ distractor_counts |
| E | main | gold + k length-matched paragraphs from **other questions**, randomly shuffled | equalizer pad | ANSWER | k |
| F | main | D's set, ordered by **BM25 score with Paper 2 Eq. 1** | equalizer pad | ANSWER | k |
| F_oracle | main | D's set: gold₁ first, gold₂ last, distractors in between in D's relative order | equalizer pad | ANSWER | k |
| H | main | 8 distractors, shuffled | 0 | IDK | 8 |
| H_trap | trap | 8 distractors, shuffled | 0 | IDK | 8 |

Details:
- **BM25** (`rank_bm25.BM25Okapi`): corpus = the question's 10 paragraphs, document tokens = `normalize_answer(title + " " + text).split()`, query likewise. Top-k distractors for D = the k distractors with highest score (ties by dataset order). F orders D's k+2 paragraphs by this score descending d1..dn, then places d_i at position `(i+1)//2` if i odd else `n+1-i//2` (1-based; Paper 2 Alg. 2). Record in meta whether F happened to put both golds at the ends.
- **E pool**: every distractor paragraph of every *other* loaded question (all ~7.3k questions, not just the sample), de-duplicated by title, excluding paragraphs whose title equals any of this question's 10 titles and paragraphs that `contains_answer(q.answer, ...)`. Precompute token lengths of `"Document [1] (Title: t) text"` once. For each of D's k distractors (in D order) pick a random unused pool paragraph whose token length is within ±10% of it (widen to ±25%, then nearest-length, if none).
- **2.1 Length equalization**: for each (question, k) compute the token lengths of D, E, F, F_oracle prompts; pad every one of them with filler up to the maximum of the four. Record `n_filler` and `len_before_pad` in meta. Result: the four conditions have identical prompt length per (q,k). Assert it.
- C: assert `len(B ids) < L` for all L; skip and log otherwise.
- meta always includes: `n_prompt_tokens`, `n_filler`, `paragraph_titles` (display order), `gold_positions` (1-based).

## 3. Backends (`src/model.py`)
`get_backend(cfg)` → object with `generate(list[list[int]], max_new_tokens) -> list[str]`.
- `MLXBackend`: `mlx_lm.load(cfg.model.mlx)`; loop `mlx_lm.generate(model, tok, prompt=ids, max_tokens=n, sampler=make_sampler(temp=0.0))`.
- `VLLMBackend`: `LLM(model=cfg.model.vllm, tokenizer=cfg.tokenizer, dtype="half", max_model_len=cfg.max_model_len, enable_prefix_caching=True, gpu_memory_utilization=0.90, seed=cfg.seed)`; `generate([TokensPrompt(prompt_token_ids=ids)...], SamplingParams(temperature=0, max_tokens=n, seed=cfg.seed))`. Import vllm lazily (not installed on Mac).
- Both return text only; strip nothing here.

## 4. Runner (`src/run.py`)
CLI: `python -m src.run --config configs/default.yaml --run-name full [--n N] [--lengths ...] [--conditions ...] [--backend mlx|vllm] [--batch-size 256] [--dry-run]`
1. Load config (+ CLI overrides), `build_samples`, tokenizer, build all items except G-answer.
2. Write `results/<run>/manifest.json` once: config, sample qids (main + trap), data stats, tokenizer id, model id, backend, item counts per condition, max prompt length. If a manifest exists with different sample qids or model → abort (never mix runs).
3. Skip keys already in `responses.jsonl`. Sort pending by prompt length (long first) and run in batches; append one JSON line per item:
   `key, qid, condition, level, step, qtype, is_yesno, question, gold_answer, prediction (raw), n_prompt_tokens, prompt (tok.decode(prompt_ids)), meta, model, backend, gen_seconds_batch`.
4. Phase 2: for every G recite result, build the G answer item from its prediction; run pending ones the same way.
5. `--dry-run`: build everything, print counts + length stats per condition, write nothing.
6. Check `max(n_prompt_tokens) + max_new_tokens <= max_model_len` before starting.

## 5. Metrics (`src/metrics.py`)
- `clean_prediction(raw)`: strip; drop a leading `Answer:` (case-insens.); take first non-empty line; strip surrounding quotes and a trailing period.
- `em`, `f1`: copy the official logic from `data/hotpotqa/hotpot_evaluate_v1.py` (incl. yes/no/noanswer zeroing) — do not import that file (it needs ujson).
- `is_abstain(pred)`: regex on lowercase for `i don't know|i do not know|don't know|unknown|cannot (be )?determine|can't determine|not enough information|no information|not (mentioned|provided|specified)|unable to (answer|determine)`.
- `outcome(pred, gold)` ∈ {correct, abstain, hallucinate}: abstain if `is_abstain`; correct if EM or `contains_answer(gold, pred)`; else hallucinate. (Lexical stand-in for Paper 3's LLM judge = their "Contains Answer" metric.)
- `recite_score(recitation, supporting_sentences)`: fraction of supporting sentences whose whitespace-normalized text occurs verbatim in the whitespace-normalized recitation; plus `recite_exact` = 1.0 if all occur.
- `bootstrap_ci(values, n_boot=10000, seed=0)` → (mean, lo, hi), percentile 95%.
- `paired_bootstrap_diff(a, b)` → mean diff + 95% CI.
- `mcnemar_exact(a_bool, b_bool)` → (n01, n10, p) via `scipy.stats.binomtest(min(n01,n10), n01+n10, 0.5)` two-sided; p=1 if no discordant pairs.

## 6. Analysis (`src/analyze.py`)
`python -m src.analyze --run results/full` → writes into the run dir:
- `scored.jsonl` (each response + em, f1, outcome, abstain, recite metrics).
- `tables.md`: for each (condition, level): n, EM, F1 with 95% CIs; plus same split by `qtype` and by `is_yesno`; abstain/correct/hallucinate rates for A, B_idk, H, H_trap; recite score per L for G.
- `tests.md`: McNemar on EM + paired bootstrap on F1 for: C(L) vs B for each L; G(L) vs C(L); D(k) vs E(k); F(k) vs D(k); F_oracle(k) vs D(k); A vs H on abstention rate and on correct rate; also "H answered-correct among questions A got right".
- `fig1_length.png`: x = total prompt tokens (B at its mean length, then C lengths), y = F1 with CI bars; lines C and G (G at the same x as C).
- `fig2_distractors.png`: x = k (0 = B), y = F1 with CIs; lines D, E, F, F_oracle.
- `fig3_sufficiency.png`: stacked bars correct/abstain/hallucinate for A, B_idk (sufficient), H (insufficient), H_trap.
- matplotlib only, no seaborn; readable at slide size; title + axis labels; save at dpi 200.

## 7. Colab packaging (`scripts/make_colab_bundle.py`)
Creates `colab/bundle.b64`: base64 of a tar.gz containing `src/`, `configs/`, `docs/DESIGN.md`, `requirements-colab.txt`, `scripts/colab_run.sh`. Prints its size. A Colab cell will be typed by hand containing only a decode-and-extract one-liner plus the base64 string, so keep the bundle small (exclude caches, results, data, .venv).
`scripts/colab_run.sh <run-name> [extra args]`: installs nothing; runs `python -m src.run ...` then `python -m src.analyze ...`, then `tar czf /content/<run-name>.tgz results/<run-name>`.
`requirements.txt` (Mac): mlx-lm, transformers, pandas, pyarrow, rank-bm25, matplotlib, scipy, pyyaml, tqdm. `requirements-colab.txt`: vllm, rank-bm25 (rest ships with Colab).

## 8. Verification required before handing back
- `--dry-run` on the full config: per-condition counts, prompt-length min/median/max, assert equal lengths in D/E/F/F_oracle groups, assert C/G lengths.
- Local MLX smoke: `--backend mlx --n 3 --n-trap 2 --lengths 1000 2000 --run-name mac_tiny` end to end, then `src.analyze` on it. Print 3 sample prompts (decoded, filler collapsed) and outputs for review.

## 9. Changes after the Mac smoke test (2026-12-03)
1. **`G_all` (new).** Same as G, but the recite instruction is: `Copy all of the given documents fully WORD BY WORD. Only give me the documents and do not output any other words. Do not make up documents. Do not repeat documents. Use "# Document <number>" at the start of each document, then copy its full content.`
   - Why: with Paper 1's RULER prompt (G: "choose the most relevant documents"), Qwen copied only one of the two gold paragraphs on 2-hop questions. A multi-hop hint (tried as `G_mh`, now removed) didn't fix it.
   - Paper 1's main mitigation (Fig. 7, GSM8K +31%) recites the *whole* evidence. In C every document is evidence, so G_all is the faithful analog of that.
   - G is kept as the RULER-verbatim variant. G vs G_all separates "selection failure" from "length removal".
2. **`A_noidk` (new).** Closed book without the "I don't know" option: `Answer the question based on your own knowledge. Only give me the answer and do not output any other words.`
   - Why: A (with IDK, per Paper 3) abstained on everything, so it gives no knowledge baseline.
   - A stays as the abstention reference for A vs H. A_noidk is the knowledge reference for "did the distractors in H pull the model away from what it knew?".
3. **`is_abstain`** also matches `do(es)? not (provide|contain|mention|include)`, `none of the (given |provided )?documents`, `not (stated|given) in`.
4. **Manifest check** compares only the sample qids, model and backend, so conditions can be added to an existing run.
5. **Colab:** vllm 0.34.0 (Python 3.13, T4) needs `nvidia-cutlass-dsl`, otherwise engine init fails with `No module named 'cutlass'`.
6. **Recite prompt length:** G and G_all recite prompts are ~40–60 tokens longer than L. They use C's `n_filler` to share C's prefix, and that is asserted. The G answer step is short and has no filler.

## 10. Changes after the Colab smoke run (n=30, T4, 2026-12-03)
Smoke results (30 questions, EM): B 0.53; C 0.47 / 0.40 / 0.03 / 0.00 at 1k/2k/4k/8k; G_all 0.57 / 0.43 / 0.13 / 0.07; D/E/F/F_oracle 0.37–0.50, flat across k; H abstains 97%. Wall time was 76 min, of which 44 min was the 512-token recite group.

1. **G is dropped from the default run and G_all is kept.**
   - In C every document is evidence, so "copy all documents" is Paper 1's recitation.
   - The smoke run already gives the G vs G_all comparison as a pilot: recite_score at 1k is 0.67 for G and 0.94 for G_all; recite_exact is 0.33 for G and 0.87 for G_all. Report this as a pilot finding: the RULER prompt causes a selection failure on 2-hop questions.
2. **Prefix-family batching.** C answer and G_all recite for the same (question, L) are sent in the same vLLM call, with max_tokens set per request. This lets them share the ~L-token prefix in the prefix cache. Before, they were in separate max_new groups and the long prefix was prefilled twice.
3. **Recite cap stays 512.** Gold-pair length in the 200-question sample: median 225, p99 435, max 629 tokens. Lower caps would truncate real recitations. At 4k/8k most recitations are degenerate and run to the cap; that is a result, not a bug.
4. **Two shards, same run dir (`results/full`).**
   - Shard 1 is the cheap Paper 2/3 conditions: A A_noidk B B_idk D E F F_oracle H H_trap.
   - Shard 2 is the long-context Paper 1 conditions: B C G_all. B is already done and is reused.
   - Download the tarball after each shard. A Colab disconnect then costs at most one shard.
5. **Launch detached:** `(setsid nohup bash scripts/colab_run.sh ... > log 2>&1 < /dev/null &)`. A plain `!cmd &` keeps the cell busy.
6. **Interpreting C at ≥4k.**
   - The model answers as if no documents were given ("you haven't provided any documents about X"). It sees the question, which sits after the filler, but not the evidence before it.
   - This is Paper 1's effect in its extreme form. Paper 1 reports drops of up to 85% and says most of the drop happens within 7k tokens.
   - A cross-backend check (MLX 4-bit on the Mac vs vLLM AWQ fp16 on T4) rules out an fp16/T4 numerical artifact. See §10.7.
7. **Cross-backend check: the T4 collapse looks like an artifact.**
   - The test ran B and C(4000/8000) for 6 questions on the Mac with MLX 4-bit. The MLX weights and scales are fp16.
   - Results (EM): B 3/6, C(4000) 4/6, C(8000) 1/6. The MLX answers stay on-topic.
   - On vLLM AWQ on the T4, C(4000) was 1/30, with "no documents provided" replies.
   - Because both backends run in fp16, fp16 alone is not the cause. The suspects are the vLLM path on sm75: the TRITON_ATTN fallback (FA2 is unavailable), chunked prefill, prefix caching, or the AWQ kernels.
   - `scripts/diag_c.py` runs the same 6 prompts under each variant on Colab.
   - The Paper 1 shard waits until the cause is known. The vLLM smoke numbers for C/G_all at 4k/8k are not to be reported.
8. **Diagnosis: the AWQ quantization is at fault.** `scripts/diag_c.py` ran the same 6 questions on Colab T4 with vLLM 0.34 (EM for B / C(4000)):
   | Setup | B | C(4000) |
   |---|---|---|
   | AWQ, as configured | 3/6 | 0/6 |
   | AWQ, no prefix cache | 3/6 | 0/6 |
   | AWQ, chunked-prefill flag off | 3/6 | 0/6 |
   | AWQ, eager mode | 3/6 | 0/6 |
   | AWQ, FLEX / XFORMERS env var | 3/6 | 0/6 |
   | **GPTQ-Int4** | **4/6** | **3/6** |
   | MLX 4-bit (Mac) | 3/6 | 4/6 |
   - The chunked-prefill flag was not honored for this model, and both env-var variants still logged TRITON_ATTN, so those rows do not test a different chunking or attention kernel.
   - GPTQ reproduces even MLX's two wrong C answers ("Pedro Calomino", "Caesars Palace and The Mirage"). The AWQ outputs are digit strings or claims that the documents say nothing.
   - **Decision:** use `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4` on vLLM. All AWQ smoke numbers are discarded, and the full run starts fresh.
   - Side finding for the talk: the *quantization method* decides whether a 4-bit model survives 4k tokens of whitespace. Paper 1's length effect has to be measured on a backend that is numerically sound at long length.
