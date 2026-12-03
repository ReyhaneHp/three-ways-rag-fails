"""HotpotQA (distractor, validation): load, split gold vs distractor paragraphs, sample questions."""
import os
import random
import re
import string
import urllib.request
from dataclasses import dataclass

import pandas as pd

HF_URL = ("https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/"
          "1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet")


def normalize_answer(s: str) -> str:
    """Official HotpotQA / SQuAD normalization: lowercase, drop punctuation and articles."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def contains_answer(answer: str, text: str) -> bool:
    """Word-boundary containment of the normalized answer in normalized text."""
    a = normalize_answer(answer)
    return bool(a) and f" {a} " in f" {normalize_answer(text)} "


@dataclass
class Paragraph:
    title: str
    sentences: list

    @property
    def text(self) -> str:
        return "".join(self.sentences).strip()


@dataclass
class Question:
    qid: str
    question: str
    answer: str
    qtype: str                 # bridge | comparison
    gold: list                 # 2 Paragraphs (dataset order)
    distractors: list          # 8 Paragraphs (dataset order)
    supporting_sentences: list # gold sentence strings

    @property
    def is_yesno(self) -> bool:
        return normalize_answer(self.answer) in ("yes", "no")

    def answer_in(self, p: Paragraph) -> bool:
        return (not self.is_yesno) and contains_answer(self.answer, p.title + " " + p.text)

    @property
    def trap(self) -> bool:
        """True if the answer string appears in a distractor (the condition-H label trap)."""
        return any(self.answer_in(p) for p in self.distractors)


def ensure_data(path: str) -> str:
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(HF_URL, path)
    return path


def load_questions(path: str) -> list:
    df = pd.read_parquet(ensure_data(path))
    out = []
    for _, r in df.iterrows():
        titles = list(r["context"]["title"])
        sents = [list(s) for s in r["context"]["sentences"]]
        sf = list(zip(r["supporting_facts"]["title"], map(int, r["supporting_facts"]["sent_id"])))
        if len(titles) != 10:
            continue  # 60 rows have fewer than 8 distractors
        if not all(t in titles and i < len(sents[titles.index(t)]) for t, i in sf):
            continue  # 1 row has an invalid supporting-fact id
        gold_titles = {t for t, _ in sf}
        paras = [Paragraph(t, s) for t, s in zip(titles, sents)]
        gold = [p for p in paras if p.title in gold_titles]
        dis = [p for p in paras if p.title not in gold_titles]
        if len(gold) != 2 or len(dis) != 8:
            continue
        sup = [sents[titles.index(t)][i].strip() for t, i in sf]
        out.append(Question(r["id"], r["question"], r["answer"], r["type"], gold, dis, sup))
    return out


def type_fractions(questions: list) -> dict:
    n = len(questions)
    return {t: sum(q.qtype == t for q in questions) / n for t in ("bridge", "comparison")}


def stratified_sample(pool: list, n: int, fractions: dict, seed: int) -> list:
    """Sample n questions with the given type fractions; deterministic for a seed."""
    rng = random.Random(seed)
    counts = {"bridge": round(n * fractions["bridge"])}
    counts["comparison"] = n - counts["bridge"]
    chosen = []
    for t, k in counts.items():
        cands = sorted((q for q in pool if q.qtype == t), key=lambda q: q.qid)
        chosen += rng.sample(cands, k)
    rng.shuffle(chosen)
    return chosen


def build_samples(path: str, n: int, n_trap: int, seed: int):
    """Main sample: clean pool (no distractor contains the answer -> Paper 2 Alg. 1 filter holds
    for D, and H is insufficient by construction). Trap sample: answer appears in a distractor."""
    qs = load_questions(path)
    fr = type_fractions(qs)  # fractions from the whole split, as the brief asks
    clean = [q for q in qs if not q.trap]
    trap = [q for q in qs if q.trap]
    main = stratified_sample(clean, n, fr, seed)
    rng = random.Random(seed + 1)
    trap_sample = rng.sample(sorted(trap, key=lambda q: q.qid), n_trap) if n_trap else []
    stats = {"n_all": len(qs), "n_clean": len(clean), "n_trap_pool": len(trap),
             "trap_rate_non_yesno": len(trap) / max(1, sum(not q.is_yesno for q in qs)),
             "type_fractions": fr}
    return qs, main, trap_sample, stats
