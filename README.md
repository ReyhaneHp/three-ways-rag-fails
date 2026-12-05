<p align="center">
  <img src="assets/banner.svg" alt="Three Ways RAG Fails — a replication study on HotpotQA with Qwen2.5-7B" width="100%">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-191102?style=flat-square">
  <img alt="Model" src="https://img.shields.io/badge/model-Qwen2.5--7B--Instruct-510D0A?style=flat-square">
  <img alt="Data" src="https://img.shields.io/badge/data-HotpotQA%20distractor-A29F15?style=flat-square">
  <img alt="Backends" src="https://img.shields.io/badge/backends-vLLM%20%C2%B7%20MLX-F3B61F?style=flat-square&labelColor=191102">
  <img alt="Model generations" src="https://img.shields.io/badge/model%20generations-6%2C050-BBD8B3?style=flat-square&labelColor=191102">
  <img alt="Status" src="https://img.shields.io/badge/status-complete-A29F15?style=flat-square">
</p>

<p align="center">
  <b>Does retrieval-augmented generation break when the input is long, when the retrieved documents are look-alikes, or when the evidence is missing?</b><br>
  We re-test three recent papers on one shared, tightly controlled testbed.
</p>

<p align="center">
  <a href="#-results-at-a-glance">Results</a> ·
  <a href="#-how-the-experiment-works">Design</a> ·
  <a href="#-paper-1--length-alone-hurts">Paper 1</a> ·
  <a href="#-paper-2--look-alike-distractors">Paper 2</a> ·
  <a href="#-paper-3--sufficient-context">Paper 3</a> ·
  <a href="#-reproduce">Reproduce</a> ·
  <a href="#-repository-map">Files</a>
</p>

---

## 🧭 Results at a glance

| | Paper | Claim we tested | What we found | Verdict |
|:-:|---|---|---|:-:|
| 📏 | **Du et al. 2025**<br><sub>Context Length Alone Hurts</sub> | Input length alone lowers accuracy, even when the extra text is blank whitespace | No effect up to 2k tokens; then EM **0.58 → 0.07** at 8k tokens (105 questions lost, 3 gained, p < 0.0001) | ✅ **Confirmed** |
| 🔁 | | "Recite the evidence, then answer" fixes it | Helps only at 8k (+0.18 F1); hurts at 1k–2k because the copies are incomplete | 🟡 **Partial** |
| 🎭 | **Jin et al. 2025**<br><sub>Long-Context LLMs Meet RAG</sub> | Hard negatives hurt more than random documents | About −0.06 F1 at k = 4 and k = 8 (CI excludes 0) | ✅ **Confirmed, small effect** |
| 🔀 | | Reordering documents (best at both ends) helps | No significant difference at any k, even with oracle order | ❌ **Not confirmed** |
| 🕳️ | **Joren et al. 2025**<br><sub>Sufficient Context</sub> | Insufficient context makes the model abstain *less* and hallucinate more | Abstention went **up**: 0.64 → 0.91 (59 vs 6, p < 0.0001) | 🔄 **Reversed** |
| 🌀 | | Small models hallucinate even with sufficient context | 27% hallucinations with both gold documents present | ✅ **Confirmed** |

> **Count:** 6,050 model generations = 5,250 final answers + 800 recitation steps (Paper 1's two-step fix).

<details dir="rtl">
<summary><b>خلاصه به فارسی</b></summary>

<br>

این پروژه ادعاهای سه مقاله‌ی جدید درباره‌ی شکست RAG را روی مدل متن‌باز Qwen2.5-7B و دیتاست HotpotQA دوباره آزمایش می‌کند.

- **مقاله‌ی ۱:** طول ورودی، حتی با فاصله‌ی خالی، دقت را پایین می‌آورد. **تأیید شد:** در ۸ هزار توکن EM از ۰.۵۸ به ۰.۰۷ افتاد.
- **مقاله‌ی ۲:** سندهای شبیه ولی بی‌جواب مضرترند. **تأیید شد** (حدود ۶ امتیاز F1)، ولی مرتب‌سازی اسناد اثری نداشت.
- **مقاله‌ی ۳:** با زمینه‌ی ناکافی مدل کمتر «نمی‌دانم» می‌گوید. **برعکس شد:** امتناع از ۰.۶۴ به ۰.۹۱ رسید.

برای توضیح کامل و ساده از صفر تا صد، فایل [RAG_Project_Guide_FA.docx](docs/explainer/RAG_Project_Guide_FA.docx) را ببینید. حکم‌ها با همه‌ی عددها در [results/VERDICTS.md](results/VERDICTS.md) هستند و اسلایدهای ارائه در پوشه‌ی [slides](slides/) است.

</details>

---

## 🧩 The three ways RAG can fail

```mermaid
flowchart LR
    Q([❓ Question]) --> R[🔎 Retriever]
    R --> P[📄 Prompt<br/>docs + question]
    P --> M[🧠 LLM]
    M --> A([💬 Answer])

    P -. "① too long<br/>(Paper 1)" .-> F1{{📏 evidence lost in length}}
    R -. "② look-alike decoys<br/>(Paper 2)" .-> F2{{🎭 hard negatives mislead}}
    R -. "③ evidence missing<br/>(Paper 3)" .-> F3{{🕳️ answer or abstain?}}

    classDef ok fill:#BBD8B3,stroke:#191102,color:#191102;
    classDef core fill:#F3B61F,stroke:#191102,color:#191102;
    classDef fail fill:#510D0A,stroke:#510D0A,color:#FBF8EE;
    class Q,A ok;
    class R,P,M core;
    class F1,F2,F3 fail;
```

---

## 🔬 How the experiment works

**One model, one dataset, the same 200 questions for every condition**, so every comparison is paired question by question.

| Ingredient | Choice | Why |
|---|---|---|
| 📚 Data | [HotpotQA](https://hotpotqa.github.io/) distractor, validation split (7,405 questions) | Every question has **2 gold paragraphs** and **8 retrieved distractors**, so we know exactly where the evidence is |
| 🎯 Sample | 200 questions, stratified (161 bridge / 39 comparison) + 50 "trap" questions | Main questions: the answer string appears in **no** distractor, so removing the gold docs makes the context truly insufficient |
| 🧠 Model | Qwen2.5-7B-Instruct, 4-bit, greedy decoding | Open weights, runs on a laptop, fully reproducible |
| ⚙️ Backends | vLLM + GPTQ-Int4 on a Colab T4 (Papers 2, 3) · MLX 4-bit on a MacBook M5 (Paper 1) | Comparisons are always made **within** one backend |
| 📐 Metrics | EM and F1 (official HotpotQA normalization) | Standard for HotpotQA |
| 📊 Statistics | Exact McNemar test on EM · paired bootstrap (10,000 resamples) for ΔF1 with 95% CI | Paired data, small n: test what changed per question |

### The conditions

Every pair of conditions differs in **one thing only**. Prompts are built directly as **token-id lists**, so lengths are exact to the token.

| Condition | What the model sees | Paper |
|---|---|:-:|
| `A` / `A_noidk` | Question only (closed book), with / without an "I don't know" option | 3 |
| `B` / `B_idk` | 🟨🟨 2 gold docs + question (baseline) / same with "I don't know" option | all / 3 |
| `C` | 🟨🟨 2 gold docs + `␣␣␣` whitespace filler up to **L = 1k, 2k, 4k, 8k** tokens + question | 1 |
| `G_all` | Step 1: "copy the documents word by word" on the `C` input → Step 2: short new prompt with only the copy + question | 1 |
| `D` | 🟨🟨 + **k** 🟥 hard negatives (BM25-ranked HotpotQA distractors), shuffled, **k = 2, 4, 8** | 2 |
| `E` | 🟨🟨 + **k** 🟩 random paragraphs from other questions, same length | 2 |
| `F` / `F_oracle` | `D`'s documents reordered by BM25 score with Paper 2's Eq. 1 / gold docs placed first and last | 2 |
| `H` / `H_trap` | 🟥×8 distractors, **no** gold doc, "I don't know" allowed / on the 50 trap questions | 3 |

> [!NOTE]
> `D`, `E`, `F` and `F_oracle` are padded to **exactly the same token length** for each question and k, so any difference between them comes from content, not length. Whitespace filler is token id `220` repeated `n` times, because Qwen's tokenizer merges 1,000 typed spaces into just 9 tokens.

```mermaid
flowchart TB
    subgraph C["Condition C · Paper 1"]
      direction LR
      c1[🟨 gold 1] --> c2[🟨 gold 2] --> c3["whitespace filler to L"] --> c4[❓ question]
    end
    subgraph G["Condition G_all · the fix"]
      direction LR
      g1[C input] --> g2[📝 'copy the docs'] --> g3[copy] --> g4[copy + ❓] --> g5[💬 answer]
    end
    C ~~~ G
```

---

## 📏 Paper 1 · Length alone hurts

> **Claim** (Du et al., Findings of EMNLP 2025): across 5 models, accuracy drops 13.9–85% as the input grows, even when the added text is only whitespace and the evidence is perfectly retrieved.

<p align="center"><img src="assets/fig_paper1_length.png" alt="F1 versus total prompt tokens for conditions C, G_all and baseline B" width="85%"></p>

| Total prompt | EM | F1 | ΔF1 vs B [95% CI] | McNemar (B-only / C-only) |
|---|:-:|:-:|:-:|:-:|
| `B` (~330 tokens) | 0.580 | 0.734 | — | — |
| 1k | 0.590 | 0.739 | +0.005 | 3 / 5 · p = 0.73 |
| 2k | 0.600 | 0.744 | +0.010 | 8 / 12 · p = 0.50 |
| 4k | 0.465 | 0.624 | **−0.110** [−0.161, −0.059] | 32 / 9 · p = 0.0004 |
| 8k | **0.070** | 0.152 | **−0.582** | 105 / 3 · p < 0.0001 |

**The fix (recite, then answer)** only pays off where the baseline has already collapsed, because reciting is itself a long-context task:

| L | Full recitations | F1 `C` | F1 `G_all` | Δ [95% CI] |
|---|:-:|:-:|:-:|:-:|
| 1k | 76% | 0.74 | 0.69 | −0.046 |
| 2k | 43% | 0.74 | 0.60 | −0.142 |
| 4k | 7% | 0.62 | 0.60 | −0.022 [−0.083, 0.037] |
| 8k | 0% | 0.15 | 0.33 | **+0.177** [+0.121, +0.234] |

> [!IMPORTANT]
> **Side finding: the quantization method matters.** Our first Paper 1 run used the AWQ 4-bit build on a T4 GPU. From 4k whitespace tokens on, it collapsed into outputs like `0 0 0 0 …`. A 6-question diagnostic at 4k tokens gave **AWQ 0/6, GPTQ 3/6, MLX 4/6** correct (all three get 3–4/6 without filler), so the collapse was a property of that build, not of length. We switched to GPTQ and MLX. Details: [`docs/DESIGN.md` §10.8](docs/DESIGN.md).

---

## 🎭 Paper 2 · Look-alike distractors

> **Claim** (Jin et al., ICLR 2025): hard negatives, which look relevant but lack the answer, hurt more than random documents; reordering retrieved documents so the best sit at both ends mitigates this.

**Reordering (Eq. 1):** rank 1 goes first, rank 2 last, rank 3 second, rank 4 second-to-last, and so on.

```
position in prompt →   1   2   3   4   5   6
retriever rank      →   1   3   5   6   4   2      (weakest in the middle)
```

<p align="center"><img src="assets/fig_paper2_forest.png" alt="Forest plot of F1 differences with 95% confidence intervals" width="85%"></p>

| EM | k = 2 | k = 4 | k = 8 |
|---|:-:|:-:|:-:|
| `B` (no extra docs) | 0.615 | 0.615 | 0.615 |
| `D` hard negatives | 0.545 | 0.510 | 0.525 |
| `E` random | 0.565 | 0.570 | 0.575 |
| `F` reordered (Eq. 1) | 0.540 | 0.525 | 0.510 |
| `F_oracle` | 0.550 | 0.500 | 0.520 |

- **Random documents are almost harmless:** `E` stays at ~0.57.
- **Hard negatives cost ~6 F1 points** at k = 4 (p = 0.029) and k = 8 (CI excludes 0).
- **Reordering does nothing here**, even with oracle order. Our prompts are short (≤ ~3.3k tokens), and Paper 1's result shows this model is insensitive to length and position below 2k tokens; Paper 2 itself reports reordering gains mainly with tens to hundreds of passages.
- The paper's inverted-U curve was **not testable**: our gold documents are always present.

---

## 🕳️ Paper 3 · Sufficient context

> **Claim** (Joren et al., ICLR 2025): with insufficient context, models abstain *less* and hallucinate more than closed-book; small models hallucinate even with sufficient context.

<p align="center"><img src="assets/fig_paper3_outcomes.png" alt="Stacked bars of correct, abstain and hallucinate rates per condition" width="85%"></p>

| Condition | ✅ correct | 🤷 abstain | 🌀 hallucinate |
|---|:-:|:-:|:-:|
| `A` closed book | 0.105 | 0.640 | 0.255 |
| `A_noidk` closed book, no "I don't know" | 0.185 | 0.000 | 0.815 |
| `B_idk` sufficient context | 0.555 | 0.175 | 0.270 |
| `H` insufficient context | 0.020 | **0.905** | 0.075 |
| `H_trap` answer string in an unrelated doc | 0.180 | 0.700 | 0.120 |

- **Reversed:** irrelevant documents made Qwen *more* cautious (A → H abstention 0.64 → 0.91, 59 vs 6, p < 0.0001).
- **Hidden cost:** of the 37 questions the model answered correctly from memory (`A_noidk`), it refused 33 once irrelevant documents were added. The context suppressed its own knowledge.
- **Confirmed:** 27% hallucinations even with both gold documents.
- **The "I don't know" option has a price:** EM falls from 0.615 (`B`) to 0.495 (`B_idk`).

> [!CAUTION]
> Correct / abstain / hallucinate labels come from lexical answer matching, not the paper's LLM autorater (the paper reports ~81% agreement for this kind of check). Our insufficient contexts are constructed to contain no part of the answer, unlike the paper's naturally retrieved ones.

---

## 💡 Lessons for building RAG

| | |
|:-:|---|
| 📏 | **Keep prompts short.** A 32k-token window does not mean 32k tokens are used well; this model collapsed at a quarter of it. |
| 🎯 | **Precise retrieval beats more retrieval.** Look-alike documents cost accuracy; random ones barely do. |
| 🤷 | **"I don't know" is not free.** It cuts hallucinations and correct answers together. |
| 🔁 | **Check effects on two backends.** One quantized build fabricated a dramatic "effect". |

**Limitations:** one model, one dataset, n = 200; Paper 1 ran on MLX and Papers 2–3 on vLLM; lexical hallucination labels; Paper 2's training-based fixes were not tested.

---

## 🚀 Reproduce

<details open>
<summary><b>🍎 Mac (Apple Silicon, MLX 4-bit)</b></summary>

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m src.run --backend mlx --dry-run                     # counts + length stats, no model
.venv/bin/python -m src.run --backend mlx --n 3 --n-trap 2 --lengths 1000 2000 --run-name mac_tiny
.venv/bin/python -m src.analyze --run results/mac_tiny

# Paper 1 conditions over a question range (prefix-cache sharing, resumable)
bash scripts/mac_run.sh 0 200 mac_p1
```
</details>

<details>
<summary><b>☁️ Colab (T4 GPU, vLLM + GPTQ-Int4)</b></summary>

```bash
python scripts/make_colab_bundle.py      # -> colab/bundle.b64; decode and extract it in a Colab cell
pip install -r requirements-colab.txt    # includes nvidia-cutlass-dsl (vllm 0.34 needs it)
bash scripts/colab_run.sh full           # results tarball: /content/full.tgz
```
</details>

- The HotpotQA parquet is **downloaded automatically** (pinned Hugging Face revision) if it is missing.
- Runs are **resumable**: the same `--run-name` skips finished items. Never mix backends in one run.
- Everything is deterministic: greedy decoding and string-seeded sampling.
- README figures: `.venv/bin/python scripts/readme_figures.py`.

---

## 🗂️ Repository map

**Docs index:** [`docs/README.md`](docs/README.md) — README, DESIGN, paper notes, verdicts, guide, slides.

```
├── src/                 experiment code
│   ├── data.py          HotpotQA loading, sampling, normalization (auto-download)
│   ├── conditions.py    builds every condition as token-id prompts (filler, BM25, Eq. 1, equal length)
│   ├── model.py         vLLM and MLX backends (MLX: shared-prefix cache)
│   ├── run.py           batching, resumable generation → responses.jsonl
│   ├── metrics.py       EM / F1 / contains-answer
│   └── analyze.py       tables, McNemar, paired bootstrap, figures
├── configs/default.yaml model ids, sample sizes, lengths, k values
├── scripts/             Colab and Mac runners, AWQ diagnostic, progress bar, README figures
├── docs/                DESIGN.md · README index
│   └── explainer/       RAG_Project_Guide_FA.docx (39-page Persian guide)
├── papers/PAPER_NOTES.md  what each paper actually does, and how we matched it
├── data/hotpotqa/       dataset card, facts we checked, official evaluator
├── results/
│   ├── VERDICTS.md      per-paper verdicts with all numbers (Persian)
│   ├── full/            Papers 2 + 3 · vLLM GPTQ · responses, scores, tables, tests
│   └── mac_p1/          Paper 1 · MLX · responses, scores, tables, tests
├── slides/              pptx + PDF backup + slide README (Persian)
├── assets/              README banner and figures
└── LICENSE              all rights reserved; HotpotQA has its own CC BY-SA 4.0 license
```

---

## 📄 License

**All rights reserved.** See [`LICENSE`](LICENSE). The HotpotQA dataset is licensed separately under **CC BY-SA 4.0**; see [`data/hotpotqa/DATASET_CARD.md`](data/hotpotqa/DATASET_CARD.md). The three papers are cited, not redistributed.

---

## 📚 References

1. Du et al. **Context Length Alone Hurts LLM Performance Despite Perfect Retrieval.** Findings of EMNLP 2025. [arXiv:2510.05381](https://arxiv.org/abs/2510.05381)
2. Jin et al. **Long-Context LLMs Meet RAG: Overcoming Challenges for Long Inputs in RAG.** ICLR 2025. [arXiv:2410.05983](https://arxiv.org/abs/2410.05983)
3. Joren et al. **Sufficient Context: A New Lens on Retrieval Augmented Generation Systems.** ICLR 2025. [arXiv:2411.06037](https://arxiv.org/abs/2411.06037)
4. Yang et al. **HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering.** EMNLP 2018. Data licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
5. Liu et al. **Lost in the Middle: How Language Models Use Long Contexts.** TACL 2024.
6. Qwen Team. **Qwen2.5 Technical Report.** 2024.

<sub>Prompts are taken verbatim from the papers' appendices. Paper PDFs are not redistributed here; follow the arXiv links. `data/hotpotqa/hotpot_evaluate_v1.py` is the official HotpotQA evaluator. Built with mlx-lm, vLLM, transformers, rank-bm25, scipy and matplotlib.</sub>
