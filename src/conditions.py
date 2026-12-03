"""Build prompt items (token-id lists) for conditions A-H. See docs/DESIGN.md sections 1-2."""
import bisect
import random
import statistics
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi

from src.data import Paragraph, contains_answer, normalize_answer

FILLER_ID = 220  # one space in the Qwen tokenizer
MARK = "<<FILLER>>"

INSTR_ANSWER = ("Answer the question based on the given documents. "
                "Only give me the answer and do not output any other words.")
INSTR_IDK = (INSTR_ANSWER + ' Please follow the following guideline when formulating your answer: '
             'if you are uncertain or don\'t know the answer, respond with "I don\'t know".')
INSTR_CLOSED_IDK = ("Answer the question based on your own knowledge. "
                    "Only give me the answer and do not output any other words. "
                    "Please follow the following guideline when formulating your answer: "
                    "if you are uncertain or don't know the answer, respond with \"I don't know\".")
INSTR_RECITE = ("Read the question. Choose the documents most relevant to the question and copy them "
                "fully WORD BY WORD. Only give me the relevant documents and do not output any other "
                "words. Do not make up documents. Do not repeat documents. Use \"# Document <number>\" "
                "at the start of each document, then copy its full content.")
INSTR_RECITE_ALL = ("Copy all of the given documents fully WORD BY WORD. Only give me the documents and do not "
                    "output any other words. Do not make up documents. Do not repeat documents. "
                    "Use \"# Document <number>\" at the start of each document, then copy its full content.")
INSTR_CLOSED = ("Answer the question based on your own knowledge. "
                "Only give me the answer and do not output any other words.")


@dataclass
class Item:
    key: str
    qid: str
    condition: str
    level: int
    step: str
    prompt_ids: list
    max_new_tokens: int
    meta: dict = field(default_factory=dict)


def make_key(condition, level, step, qid):
    return f"{condition}|{level}|{step}|{qid}"


# ---------------------------------------------------------------- prompt building
def check_tokenizer(tok):
    ids = tok.encode(" ", add_special_tokens=False)
    assert ids == [FILLER_ID], f"expected single space == token {FILLER_ID}, got {ids}"


def _render(tok, msg):
    return tok.apply_chat_template([{"role": "user", "content": msg}],
                                   add_generation_prompt=True, tokenize=False)


def build_ids(tok, docs, n_filler, instruction, question, answer_line=True):
    msg = (f"The following are given documents.\n\n{docs}{MARK}\n\n{instruction}\n\n"
           f"Question: {question}" + ("\nAnswer:" if answer_line else ""))
    parts = _render(tok, msg).split(MARK)
    assert len(parts) == 2, "filler marker must occur exactly once"
    p1 = tok.encode(parts[0], add_special_tokens=False)
    p2 = tok.encode(parts[1], add_special_tokens=False)
    return p1 + [FILLER_ID] * n_filler + p2


def build_closed_ids(tok, question, instr=INSTR_CLOSED_IDK):
    msg = f"{instr}\n\nQuestion: {question}\nAnswer:"
    return tok.encode(_render(tok, msg), add_special_tokens=False)


def docs_block(paras):
    return "\n".join(f"Document [{i}] (Title: {p.title}) {p.text}" for i, p in enumerate(paras, 1))


# ---------------------------------------------------------------- retrieval helpers
def bm25_scores(q):
    """BM25 scores of the question's 10 paragraphs (gold first, then distractors, dataset order)."""
    paras = list(q.gold) + list(q.distractors)
    corpus = [normalize_answer(p.title + " " + p.text).split() for p in paras]
    scores = BM25Okapi(corpus).get_scores(normalize_answer(q.question).split())
    return paras, [float(s) for s in scores]


def paper2_order(sorted_desc):
    """Paper 2 Alg. 2: d_i (1-based, best first) goes to (i+1)//2 if i odd else n+1-i//2."""
    n = len(sorted_desc)
    out = [None] * n
    for i, p in enumerate(sorted_desc, 1):
        pos = (i + 1) // 2 if i % 2 == 1 else n + 1 - i // 2
        out[pos - 1] = p
    return out


class EPool:
    """Distractor paragraphs of all loaded questions, deduped by title, with token lengths."""

    def __init__(self, tok, all_qs):
        seen, paras = set(), []
        for q in all_qs:
            for p in q.distractors:
                if p.title not in seen:
                    seen.add(p.title)
                    paras.append(p)
        self.paras = paras
        texts = [f"Document [1] (Title: {p.title}) {p.text}" for p in paras]
        self.lens = []
        for i in range(0, len(texts), 2000):
            self.lens += [len(x) for x in tok(texts[i:i + 2000], add_special_tokens=False)["input_ids"]]
        self.norm = [" " + normalize_answer(p.title + " " + p.text) + " " for p in paras]
        self.title_idx = {p.title: i for i, p in enumerate(paras)}
        order = sorted(range(len(paras)), key=lambda i: (self.lens[i], i))
        self.sorted_idx = order
        self.sorted_len = [self.lens[i] for i in order]
        self.tok = tok

    def length_of(self, p):
        return len(self.tok.encode(f"Document [1] (Title: {p.title}) {p.text}", add_special_tokens=False))

    def pick(self, q, targets, rng):
        own = {p.title for p in q.gold + q.distractors}
        ans = None if q.is_yesno else " " + normalize_answer(q.answer) + " "
        used, out = set(), []

        def ok(i):
            return (i not in used and self.paras[i].title not in own
                    and not (ans and ans in self.norm[i]))

        for t in targets:
            choice = None
            for frac in (0.10, 0.25):
                lo = bisect.bisect_left(self.sorted_len, int(t * (1 - frac)))
                hi = bisect.bisect_right(self.sorted_len, int(t * (1 + frac) + 0.999))
                cands = sorted(self.sorted_idx[lo:hi])
                rng.shuffle(cands)
                choice = next((i for i in cands if ok(i)), None)
                if choice is not None:
                    break
            if choice is None:
                choice = next(i for i in sorted(self.sorted_idx, key=lambda i: (abs(self.lens[i] - t), i))
                              if ok(i))
            used.add(choice)
            out.append(self.paras[choice])
        return out


# ---------------------------------------------------------------- item construction
def _meta(q, paras, n_filler, ids, **extra):
    gold_titles = {p.title for p in q.gold}
    m = {"n_prompt_tokens": len(ids), "n_filler": n_filler,
         "paragraph_titles": [p.title for p in paras],
         "gold_positions": [i for i, p in enumerate(paras, 1) if p.title in gold_titles]}
    m.update(extra)
    return m


def make_g_answer(tok, cfg, q, level, recitation, recite_key, condition="G"):
    rec = recitation.strip()
    ids = build_ids(tok, rec, 0, INSTR_ANSWER, q.question)
    meta = {"n_prompt_tokens": len(ids), "n_filler": 0, "paragraph_titles": [],
            "gold_positions": [], "recite_key": recite_key}
    return Item(make_key(condition, level, "answer", q.qid), q.qid, condition, level, "answer", ids,
                cfg["max_new_tokens"]["answer"], meta)


def build_items(tok, cfg, all_qs, main, trap):
    """All items except G-answer (which depends on model output)."""
    check_tokenizer(tok)
    conds = set(cfg["conditions"])
    lengths, ks = cfg["lengths"], cfg["distractor_counts"]
    seed = cfg["seed"]
    mx_a, mx_r = cfg["max_new_tokens"]["answer"], cfg["max_new_tokens"]["recite"]
    items = []

    def add(q, cond, level, step, ids, paras, n_filler, mx, **extra):
        items.append(Item(make_key(cond, level, step, q.qid), q.qid, cond, level, step, ids, mx,
                          _meta(q, paras, n_filler, ids, **extra)))

    pool = EPool(tok, all_qs) if conds & {"E"} else None
    skipped_c = 0
    for q in main:
        gold = list(q.gold)
        if "A" in conds:
            ids = build_closed_ids(tok, q.question)
            add(q, "A", 0, "answer", ids, [], 0, mx_a)
        if "A_noidk" in conds:
            add(q, "A_noidk", 0, "answer", build_closed_ids(tok, q.question, INSTR_CLOSED), [], 0, mx_a)
        b_ids = build_ids(tok, docs_block(gold), 0, INSTR_ANSWER, q.question)
        if "B" in conds:
            add(q, "B", 0, "answer", b_ids, gold, 0, mx_a)
        if "B_idk" in conds:
            add(q, "B_idk", 0, "answer",
                build_ids(tok, docs_block(gold), 0, INSTR_IDK, q.question), gold, 0, mx_a)
        for L in lengths:
            if not conds & {"C", "G", "G_all"}:
                break
            if len(b_ids) >= L:
                print(f"[skip] C/G L={L} for {q.qid}: B prompt has {len(b_ids)} tokens")
                skipped_c += 1
                continue
            nf = L - len(b_ids)
            if "C" in conds:
                ids = build_ids(tok, docs_block(gold), nf, INSTR_ANSWER, q.question)
                assert len(ids) == L, (len(ids), L)
                add(q, "C", L, "answer", ids, gold, nf, mx_a)
            for gc, ins in (("G", INSTR_RECITE), ("G_all", INSTR_RECITE_ALL)):
                if gc in conds:
                    ids = build_ids(tok, docs_block(gold), nf, ins, q.question, answer_line=False)
                    add(q, gc, L, "recite", ids, gold, nf, mx_r,
                        supporting_sentences=q.supporting_sentences)
        if conds & {"D", "E", "F", "F_oracle"}:
            paras10, scores = bm25_scores(q)
            score_of = {id(p): s for p, s in zip(paras10, scores)}
            for k in ks:
                top = sorted(q.distractors, key=lambda p: -score_of[id(p)])[:k]  # stable: ties by dataset order
                top_in_order = [p for p in q.distractors if any(p is t for t in top)]
                cand = {}
                rng = random.Random(f"{seed}|{q.qid}|D|{k}")
                d_set = gold + top_in_order
                d_disp = d_set[:]
                rng.shuffle(d_disp)
                cand["D"] = d_disp
                if "E" in conds:
                    rng = random.Random(f"{seed}|{q.qid}|E|{k}")
                    targets = [pool.length_of(p) for p in top_in_order]
                    others = pool.pick(q, targets, rng)
                    e_disp = gold + others
                    rng.shuffle(e_disp)
                    cand["E"] = e_disp
                f_sorted = sorted(d_set, key=lambda p: -score_of[id(p)])  # stable
                f_disp = paper2_order(f_sorted)
                cand["F"] = f_disp
                g1, g2 = gold
                mid = [p for p in d_disp if p is not g1 and p is not g2]
                cand["F_oracle"] = [g1] + mid + [g2]
                cand = {c: v for c, v in cand.items() if c in conds}
                base = {c: build_ids(tok, docs_block(v), 0, INSTR_ANSWER, q.question) for c, v in cand.items()}
                target = max(len(v) for v in base.values())
                gt = {p.title for p in gold}
                ends = f_disp[0].title in gt and f_disp[-1].title in gt
                for c, v in cand.items():
                    nf = target - len(base[c])
                    ids = build_ids(tok, docs_block(v), nf, INSTR_ANSWER, q.question)
                    assert len(ids) == target
                    extra = {"len_before_pad": len(base[c])}
                    if c == "F":
                        extra["f_golds_at_ends"] = ends
                    add(q, c, k, "answer", ids, v, nf, mx_a, **extra)
    for cond, qs in (("H", main), ("H_trap", trap)):
        if cond not in conds:
            continue
        for q in qs:
            rng = random.Random(f"{seed}|{q.qid}|{cond}|8")
            ds = list(q.distractors)
            rng.shuffle(ds)
            ids = build_ids(tok, docs_block(ds), 0, INSTR_IDK, q.question)
            add(q, cond, 8, "answer", ids, ds, 0, mx_a)
    check_items(items)
    return items


def check_items(items):
    """Equal-length groups for D/E/F/F_oracle; C exact length; G shares C's filler and prefix."""
    groups, c_items, g_items = {}, {}, []
    for it in items:
        if it.condition in ("D", "E", "F", "F_oracle"):
            groups.setdefault((it.qid, it.level), {})[it.condition] = len(it.prompt_ids)
        elif it.condition == "C":
            c_items[(it.qid, it.level)] = it
        elif it.condition in ("G", "G_all") and it.step == "recite":
            g_items.append(it)
    for key, d in groups.items():
        assert len(set(d.values())) == 1, f"unequal lengths for {key}: {d}"
    for key, it in c_items.items():
        assert len(it.prompt_ids) == it.level, key
    for g in g_items:
        key = (g.qid, g.level)
        c = c_items.get(key)
        if c is not None:
            assert g.meta["n_filler"] == c.meta["n_filler"], key
            # shared prefix: everything up to and including the filler is identical
            n = c.meta["n_filler"]
            f0 = c.prompt_ids.index(FILLER_ID) if n else None
            if n:
                pre = f0 + n
                assert g.prompt_ids[:pre] == c.prompt_ids[:pre], f"G/C prefix differs for {key}"
    return {"equal_length_groups": len(groups), "c_items": len(c_items), "g_items": len(g_items)}


def length_table(items):
    rows = {}
    for it in items:
        rows.setdefault((it.condition, it.level, it.step), []).append(len(it.prompt_ids))
    out = []
    for (c, l, s), v in sorted(rows.items()):
        out.append((c, l, s, len(v), min(v), int(statistics.median(v)), max(v)))
    return out
