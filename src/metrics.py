"""Answer metrics (copied from the official HotpotQA evaluator), abstention, recitation, statistics."""
import re
from collections import Counter

import numpy as np
from scipy.stats import binomtest

from src.data import contains_answer, normalize_answer

_ABSTAIN = re.compile(
    r"i don't know|i do not know|don't know|unknown|cannot (be )?determine|can't determine|"
    r"not enough information|no information|not (mentioned|provided|specified)|"
    r"unable to (answer|determine)|"
    r"do(es)? not (provide|contain|mention|include)|none of the (given |provided )?documents|"
    r"not (stated|given) in")


def clean_prediction(raw):
    s = (raw or "").strip()
    s = re.sub(r"^answer\s*:", "", s, flags=re.I).strip()
    lines = [l.strip() for l in s.splitlines() if l.strip()]
    s = lines[0] if lines else ""
    s = s.strip().strip("\"'“”").strip()
    if s.endswith("."):
        s = s[:-1]
    return s.strip().strip("\"'“”").strip()


def f1(pred, gold):
    p, g = normalize_answer(pred), normalize_answer(gold)
    if p in ("yes", "no", "noanswer") and p != g:
        return 0.0
    if g in ("yes", "no", "noanswer") and p != g:
        return 0.0
    pt, gt = p.split(), g.split()
    same = sum((Counter(pt) & Counter(gt)).values())
    if same == 0:
        return 0.0
    prec, rec = same / len(pt), same / len(gt)
    return 2 * prec * rec / (prec + rec)


def em(pred, gold):
    return float(normalize_answer(pred) == normalize_answer(gold))


def is_abstain(pred):
    return bool(_ABSTAIN.search(pred.lower()))


def outcome(pred, gold):
    if is_abstain(pred):
        return "abstain"
    if em(pred, gold) or contains_answer(gold, pred):
        return "correct"
    return "hallucinate"


def _ws(s):
    return " ".join(s.split())


def recite_score(recitation, supporting_sentences):
    rec = _ws(recitation)
    hits = [_ws(s) in rec for s in supporting_sentences]
    frac = sum(hits) / len(hits) if hits else 0.0
    return frac, float(all(hits) and bool(hits))


def bootstrap_ci(values, n_boot=10000, seed=0):
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap_diff(a, b, n_boot=10000, seed=0):
    return bootstrap_ci(np.asarray(a, dtype=float) - np.asarray(b, dtype=float), n_boot, seed)


def mcnemar_exact(a_bool, b_bool):
    a, b = np.asarray(a_bool, bool), np.asarray(b_bool, bool)
    n01 = int((~a & b).sum())   # a wrong, b right
    n10 = int((a & ~b).sum())   # a right, b wrong
    if n01 + n10 == 0:
        return n01, n10, 1.0
    return n01, n10, float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)
