# Paper notes: exact experimental details, and where the brief needs correcting

These notes come from reading all three PDFs in this folder in full (arXiv versions: 2510.05381v1, 2410.05983v1, 2411.06037v3). As the brief says, where the full text and the brief disagree, the full text wins. All six supplementary arXiv IDs in brief §2 were also checked: each resolves to the title the brief gives.

**Verdict:** all three papers fit the project, and HotpotQA-distractor is a good shared testbed. Three conditions should change to match the papers: **G**, **F** and **D**. The novelty claim in brief §5 needs rewording.

---

## Paper 1: Du et al., *Context Length Alone Hurts…* (Findings of EMNLP 2025)

- **Models:** Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3 (open). GPT-4o, Claude 3.7 Sonnet and Gemini 2.0 (closed; the paper's Table 2 calls the Claude model "3.5").
- **Tasks:** VarSum (synthetic), GSM8K, MMLU, HumanEval. Their "QA" is **MMLU multiple-choice**, not open-domain QA. HotpotQA is still a close fit: their RULER experiment uses QA2, which is built on HotpotQA, and their Fig. 13 example is a HotpotQA question.
- **Input layout (main):** `[Evidence] [Distraction] [Question]`. The evidence is one contiguous chunk placed **at the start** (the easiest position), and the question is at the end.
- **Prompt template (Fig. 6/8):** `# Problem Description {evidence} # Others {distraction} # Question {question} # Answer`
- **Distraction types, from strongest to weakest:**
  1. Paul Graham essays
  2. **Whitespace**, counted in tokens (Fig. 1 uses "25,000 white spaces")
  3. **Attention masking** of all filler tokens. This needs direct control of the attention mask in HF `transformers`. It is not possible with ollama, mlx-lm or an API.
- **Position control (§4.1, Fig. 4b):** `[Whitespace] [Evidence] [Question]`, so the evidence sits right next to the question. The drop still happens (up to −20% for Llama at 30k).
- **Lengths:** 0 / 3.75k / 7.5k / 15k / 30k filler tokens. "A large portion of the drop happens within 7k tokens", so the brief's 1k–8k range is reasonable.
- **Key whitespace numbers (Table 7):**
  - Llama VarSum −48 at 30k
  - Mistral GSM8K −30 at 30k
  - Llama MMLU −11.5 already at 3.75k
- **"Retrieval" check:** the model recites the evidence verbatim, scored by **exact match**. HotpotQA supporting-fact sentences let us run the same check.
- **Mitigation, which is TWO-STEP (§5, Fig. 12–13):**
  1. Prompt: *"Choose the documents most relevant to the question and copy them fully WORD BY WORD… Use '# Document <number>'…"*
  2. A **new, short prompt** that holds only the recited text and the question. The long context is gone.
  - Results: Mistral GSM8K 35.5 → 66.7 at 26k. GPT-4o RULER QA2 up to +4 (at 32k).

**Change for condition G:** the brief's single prompt ("recite, then answer") is the paper's *retrieval-measurement* prompt (Fig. 7/9/11), not its fix. Implement G as the two-step version. Optionally keep the single-pass version as G′ to compare against.

**Change for condition C:** use the paper's placement, evidence first and filler in the middle. Optionally add the filler-first variant. Drop "random/middle" placement, because that tests lost-in-the-middle, not pure length.

---

## Paper 2: Jin et al., *Long-Context LLMs Meet RAG* (ICLR 2025)

- **§3.1 (inverted U):**
  - Data: NQ (PopQA in the appendix)
  - Retrievers: e5 and BM25
  - Models: Gemma-7B, Gemma-2-9B-Chat, Mistral-Nemo-12B, Gemini-1.5-Pro
  - k goes from 1 to hundreds of passages. With e5 accuracy rises and then falls. With BM25 it mostly rises or plateaus.
- **§3.3 (hard negatives), Alg. 1, the closest match to our condition D:**
  - Input: **1 gold passage + K negatives**.
  - Negatives are taken in retriever order, **skipping any passage that contains the answer string**.
  - The whole set is **randomly shuffled**: `[I, S1..SK, q]`.
  - K = 5…40.
  - Negative sources compared: e5, Contriever, BM25, and **random sampling**.
  - Finding: harder (e5) negatives hurt most, and random negatives hurt least.
- **Reordering (§4, Alg. 2, Eq. 1):** passages are sorted by **retriever score**. d1 goes first, d2 last, d3 second, d4 second-to-last, and so on. The gains are "negligible with smaller retrieval sets" and only clear with large k (tens to hundreds of passages).
- **Eval:** max 32 new tokens. Prompt: `Answer the question based on the given document. Only give me the answer and do not output any other words. The following are given documents. {reference}` … `Question: {question}. Answer:`
- **Training methods (§5–6):** RAG fine-tuning, and fine-tuning with intermediate reasoning. These are presented only, not implemented (per the brief).

**Change to the novelty claim:** Paper 2 already compares hard negatives with random negatives (Fig. 3). That comparison is our D vs E, matched on passage count. What is actually new in our design:
- (a) **exact token-length matching** between D and E
- (b) a pure-length control (C) on the **same items with the same model**

**Change for condition D:** apply Alg. 1's filter and drop distractors that contain the answer string. Alternatively, sample only questions whose 8 distractors don't contain it (see the data README: 24.7% of non-yes/no questions fail this).

**Change for condition F:**
- The paper's method reorders by *retriever score*, not by oracle gold position. Implement F faithfully: BM25 (or e5) scores over the paragraphs, then Eq. 1. Keep the "gold at both ends" version as an oracle upper bound (F*).
- With at most 10 paragraphs, the paper itself predicts little or no gain. "Not confirmed" is therefore a legitimate, explainable outcome.

**Range limitation:** HotpotQA gives at most 8 hard negatives, about 1.2k tokens in total. Paper 2's decline happens over 5–40+ passages. Optional extension: mine extra hard negatives with BM25 over the pooled ~66k dev paragraphs to reach K = 16 or 32.

---

## Paper 3: Joren et al., *Sufficient Context* (ICLR 2025)

- **Definition:** a context is sufficient if there is a plausible answer that can be inferred from the context alone. No ground truth is needed.
- **Autorater:** Gemini 1.5 Pro, 1-shot, 93% accuracy on 115 human labels. The simple **"Contains GT"** baseline still reaches 0.81 accuracy. That is the lexical check the brief uses for the condition-H trap.
- **Datasets:**
  - **HotpotQA:** 500 dev questions, top-5 e5 retrieval from wiki-18 (FlashRAG/REPLUG), contexts truncated to 6k tokens. 46.2% sufficient.
  - **Musique:** 44.6% sufficient.
  - **FreshQA:** 77.4% sufficient.
- **Models:** Gemini 1.5 Pro, GPT-4o, Claude 3.5 Sonnet, Gemma-2-27B, Mistral-7B-Instruct-v0.3.
- **Scoring:** an LLM judge sorts each answer into correct / abstain / hallucinate ("I don't know"-style answers count as abstain). Table 5 also reports lexical "contains answer", which is stricter but shows the same trends.
- **Prompt with an "I don't know" option (App. D). Use it verbatim for A and H:**
  - Closed book (A): `Answer the question based on your own knowledge. Only give me the answer and do not output any other words. Please follow the following guideline when formulating your answer: if you are uncertain or don't know the answer, respond with "I don't know". ### Question <question> ### Answer`
  - With context (H): `Answer the question based on the given document. Only give me the answer and do not output any other words. The following are given references. ### References <references> Please follow the following guideline… "I don't know". ### Question <question> ### Answer`
- **Reference numbers to compare against (Mistral-7B on HotpotQA, Table 3, %C / %A / %H):**
  - closed book: 32.0 / 7.6 / 60.4
  - vanilla RAG: 46.6 / 9.2 / 44.2
- **Claims we can test directly:**
  - (1) Adding context lowers abstention. Paper example: Claude 84.1% → 52%. Test this with **A vs H**.
  - (2) Small open models hallucinate more than they abstain.
  - (3) Models are still correct 35–62% of the time with insufficient context. On HotpotQA the paper attributes this to yes/no and comparison questions, so report by `type` and yes/no.
- **Not implemented here:** selective generation, which needs P(True) from 20 samples plus the FLAMe autorater, and the fine-tuning.

**Caveat for condition H:** Paper 3's insufficient contexts arise naturally from retrieval. Ours are *constructed* by removing gold paragraphs, so say so on the slide. Optional H′: one gold paragraph plus distractors, which gives a "partial multi-hop" insufficient case (Paper 3, Table 2).

---

## Brief claims checked

| Brief claim | Full text |
|---|---|
| P1: 13.9–85% drop, 5 models, math/QA/code | ✓ (QA = MMLU) |
| P1: drop persists with whitespace and with masking | ✓ |
| P1: recitation +4% GPT-4o on RULER | ✓, but the method is two-step (see G) |
| P2: inverted U, hard negatives as the main cause | ✓ (mostly with strong retrievers like e5) |
| P2: reordering puts the best passages at both ends | ✓, ordered by **retriever score**, and gains appear mainly at large k |
| P2 setup: e5/BM25, Gemma-2-9B, Mistral-Nemo-12B, NQ/PopQA | ✓ |
| P3: big models hallucinate instead of abstaining; small ones hallucinate even with sufficient context; 35–62% correct with insufficient context; +2–10% selective accuracy | ✓ |
| §5: "D vs E separation is done in neither paper" | ✗ Paper 2 compares hard vs random negatives. Our addition is exact token matching plus the C control |
