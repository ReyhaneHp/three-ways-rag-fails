# HotpotQA — distractor setting, validation split

| File | Source | SHA-256 |
|---|---|---|
| `hotpot_qa_distractor_validation.parquet` | Hugging Face `hotpotqa/hotpot_qa`, config `distractor`, split `validation`, revision `1908d6afbbead072334abe2965f91bd2709910ab` | `c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6` |
| `hotpot_evaluate_v1.py` | Official eval script, github.com/hotpotqa/hotpot (master) | `d35fc91a6db21d791dbdda11daf3856e9359f5701d54e3eefba20d88fecc02c0` |
| `DATASET_CARD.md` | HF dataset card (same revision) | `3cfab003a856275d3198b031c6b2ac46c63178fb462a4123705f652b71b22813` |

- Downloaded 2026-12-03. The official CMU mirror (`curtis.ml.cmu.edu`) was unreachable, so the HF copy is used. Same content: 7,405 questions.
- License: CC BY-SA 4.0. Cite Yang et al., EMNLP 2018 (arXiv:1809.09600) on the slides.
- Load: `pd.read_parquet(...)`. Columns: `id, question, answer, type, level, supporting_facts{title,sent_id}, context{title,sentences}`.
- Gold paragraphs = the `context` titles that appear in `supporting_facts.title`. All other paragraphs are distractors.
- The official script imports `ujson`. Install it, or swap in `json`.

## Checked facts (all 7,405 rows)

| Check | Result | What it means for us |
|---|---|---|
| Questions | 7,405 (unique ids) | ✓ matches the brief |
| Type | bridge 5,918 (79.9%), comparison 1,487 (20.1%) | 200-question sample → 160 bridge / 40 comparison |
| Gold paragraphs per question | exactly 2, for every row | ✓ condition B |
| Distractors per question | 8 for 7,345 rows. **60 rows have 0–7** | Drop those 60 before sampling (D with 8, and H) |
| Supporting-fact ids valid | 7,404 / 7,405 | Drop the 1 bad row |
| Yes/no answers | 458 (6.2%) | Report separately, as the brief says |
| Non-yes/no answer string found in gold paragraphs | 6,945 / 6,947 | Gold is a near-perfect "sufficient" context |
| **Non-yes/no answer string found in ≥1 distractor** | **1,719 / 6,947 (24.7%)** | The condition-H label trap is common. See notes |
| Length, 2 gold paragraphs | median 131 words (~180 tokens) | Base of condition C padding |
| Length, all 10 paragraphs | median 875 words (~1.2k tokens) | D/E/F top out at about 1.2k tokens |
