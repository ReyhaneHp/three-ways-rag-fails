"""Score responses, write tables.md / tests.md / figures. Usage: python -m src.analyze --run results/full"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.metrics import (bootstrap_ci, clean_prediction, em, f1, is_abstain, mcnemar_exact, outcome,
                         paired_bootstrap_diff, recite_score)

ORDER = ["A", "A_noidk", "B", "B_idk", "C", "G", "G_all", "D", "E", "F", "F_oracle", "H", "H_trap"]


def score(rec):
    r = dict(rec)
    if rec["step"] == "recite":
        frac, exact = recite_score(rec["prediction"], rec["meta"].get("supporting_sentences", []))
        r.update(recite_score=frac, recite_exact=exact)
        return r
    p = clean_prediction(rec["prediction"])
    g = rec["gold_answer"]
    r.update(clean=p, em=em(p, g), f1=f1(p, g), abstain=float(is_abstain(p)), outcome=outcome(p, g))
    return r


def fmt(ci):
    m, lo, hi = ci
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def groups(rows, extra=None):
    out = {}
    for r in rows:
        if r["step"] != "answer":
            continue
        k = (r["condition"], r["level"]) + ((r[extra],) if extra else ())
        out.setdefault(k, []).append(r)
    return dict(sorted(out.items(), key=lambda kv: (ORDER.index(kv[0][0]) if kv[0][0] in ORDER else 99,
                                                    kv[0][1:])))


def table(rows, extra=None):
    head = "| cond | level |" + (f" {extra} |" if extra else "") + " n | EM | F1 |"
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for k, v in groups(rows, extra).items():
        mid = f" {k[2]} |" if extra else ""
        lines.append(f"| {k[0]} | {k[1]} |{mid} {len(v)} | {fmt(bootstrap_ci([x['em'] for x in v]))} | "
                     f"{fmt(bootstrap_ci([x['f1'] for x in v]))} |")
    return "\n".join(lines)


def paired(rows, c1, l1, c2, l2, step="answer"):
    d1 = {r["qid"]: r for r in rows if r["condition"] == c1 and r["level"] == l1 and r["step"] == step}
    d2 = {r["qid"]: r for r in rows if r["condition"] == c2 and r["level"] == l2 and r["step"] == step}
    ids = sorted(set(d1) & set(d2))
    return [d1[i] for i in ids], [d2[i] for i in ids]


def test_line(rows, label, c1, l1, c2, l2):
    a, b = paired(rows, c1, l1, c2, l2)
    if not a:
        return None  # a condition is missing from this run
    n01, n10, p = mcnemar_exact([x["em"] for x in a], [x["em"] for x in b])
    d = paired_bootstrap_diff([x["f1"] for x in a], [x["f1"] for x in b])
    return f"| {label} | {len(a)} | {n01}/{n10} | {p:.4f} | {fmt(d)} |"


def rate_line(rows, cond):
    v = [r for r in rows if r["condition"] == cond and r["step"] == "answer"]
    if not v:
        return None
    n = len(v)
    rt = {o: sum(r["outcome"] == o for r in v) / n for o in ("correct", "abstain", "hallucinate")}
    return n, rt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    run = ap.parse_args().run
    recs = [json.loads(l) for l in open(os.path.join(run, "responses.jsonl")) if l.strip()]
    rows = [score(r) for r in recs]
    with open(os.path.join(run, "scored.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    ans = [r for r in rows if r["step"] == "answer"]
    levels = lambda c: sorted({r["level"] for r in ans if r["condition"] == c})

    T = [f"# Results: {run}\n", f"{len(rows)} responses. Values: mean [95% bootstrap CI].\n",
         "## EM / F1 by condition and level\n", table(ans),
         "\n## By question type\n", table(ans, "qtype"),
         "\n## By yes/no answer\n", table(ans, "is_yesno"),
         "\n## Outcome rates (lexical Contains-Answer stand-in)\n",
         "| cond | n | correct | abstain | hallucinate |", "|---|---|---|---|---|"]
    for c in ("A", "A_noidk", "B_idk", "H", "H_trap"):
        x = rate_line(ans, c)
        if x:
            T.append(f"| {c} | {x[0]} | {x[1]['correct']:.3f} | {x[1]['abstain']:.3f} | {x[1]['hallucinate']:.3f} |")
    T += ["\n## Recitation quality (supporting sentences copied verbatim)\n",
          "| cond | L | n | recite_score | recite_exact |", "|---|---|---|---|---|"]
    for gc in ("G", "G_all"):
        for L in sorted({r["level"] for r in rows if r["step"] == "recite" and r["condition"] == gc}):
            v = [r for r in rows if r["step"] == "recite" and r["level"] == L and r["condition"] == gc]
            T.append(f"| {gc} | {L} | {len(v)} | {fmt(bootstrap_ci([x['recite_score'] for x in v]))} | "
                     f"{fmt(bootstrap_ci([x['recite_exact'] for x in v]))} |")
    open(os.path.join(run, "tables.md"), "w").write("\n".join(T) + "\n")

    S = ["# Paired tests (EM: exact McNemar, n01 = first wrong/second right, n10 = reverse; "
         "F1: paired bootstrap of mean difference, first minus second)\n",
         "| comparison | n | n01/n10 | McNemar p | dF1 [95% CI] |", "|---|---|---|---|---|"]
    add = lambda line: S.append(line) if line else None
    for L in levels("C"):
        add(test_line(ans, f"C({L}) vs B", "C", L, "B", 0))
    for L in levels("G"):
        add(test_line(ans, f"G({L}) vs C({L})", "G", L, "C", L))
    for L in levels("G_all"):
        add(test_line(ans, f"G_all({L}) vs C({L})", "G_all", L, "C", L))
        add(test_line(ans, f"G_all({L}) vs G({L})", "G_all", L, "G", L))
    add(test_line(ans, "A_noidk vs B", "A_noidk", 0, "B", 0))
    for k in levels("D"):
        add(test_line(ans, f"D({k}) vs E({k})", "D", k, "E", k))
        add(test_line(ans, f"F({k}) vs D({k})", "F", k, "D", k))
        add(test_line(ans, f"F_oracle({k}) vs D({k})", "F_oracle", k, "D", k))
    S += ["\n## Abstention / correctness, closed book vs insufficient context (main questions)\n"]

    def cmp(ca, ch, name, key):
        a, h = paired(ans, ca, 0, ch, 8)
        if not a:
            return
        f = (lambda x: x["abstain"]) if key == "abstain" else (lambda x: float(x["outcome"] == "correct"))
        xa, xh = [f(x) for x in a], [f(x) for x in h]
        n01, n10, p = mcnemar_exact(xa, xh)
        S.append(f"- {name}: {ca} {np.mean(xa):.3f}, {ch} {np.mean(xh):.3f}, n={len(a)}, n01/n10={n01}/{n10}, "
                 f"McNemar p={p:.4f}, diff {fmt(paired_bootstrap_diff(xa, xh))}")

    cmp("A", "H", "abstention rate", "abstain")
    cmp("A", "H", "correct rate", "correct")
    cmp("A_noidk", "H", "correct rate", "correct")
    a, h = paired(ans, "A_noidk", 0, "H", 8)
    sub = [y for x, y in zip(a, h) if x["outcome"] == "correct"]
    if sub:
        n = len(sub)
        S.append(f"- Among {n} questions A_noidk got right, H: " + ", ".join(
            f"{o} {sum(y['outcome'] == o for y in sub)}/{n}" for o in ("correct", "abstain", "hallucinate")))
    else:
        S.append("- no questions A_noidk got right")
    open(os.path.join(run, "tests.md"), "w").write("\n".join(S) + "\n")

    def series(cond, lv):
        v = [r["f1"] for r in ans if r["condition"] == cond and r["level"] == lv]
        return bootstrap_ci(v) if v else None

    def plot_lines(path, title, xlabel, lines):
        if not any(ci for pts in lines.values() for _, ci in pts):
            return  # nothing to draw (conditions missing)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for label, pts in lines.items():
            pts = [(x, ci) for x, ci in pts if ci]
            if not pts:
                continue
            xs = [p[0] for p in pts]
            m = np.array([p[1][0] for p in pts])
            lo = np.array([p[1][1] for p in pts])
            hi = np.array([p[1][2] for p in pts])
            ax.errorbar(xs, m, yerr=[m - lo, hi - m], marker="o", capsize=3, label=label, linewidth=2)
        ax.set_title(title, fontsize=14)
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel("F1 (95% CI)", fontsize=12)
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(run, path), dpi=200)
        plt.close(fig)

    bl = [r["n_prompt_tokens"] for r in ans if r["condition"] == "B"]
    bx = float(np.mean(bl)) if bl else 0
    lengths = levels("C")
    if lengths:
        plot_lines("fig1_length.png", "Effect of context length (whitespace filler)", "Total prompt tokens",
                   {"C: gold + filler": [(bx, series("B", 0))] + [(L, series("C", L)) for L in lengths],
                    "G: recite then answer": [(L, series("G", L)) for L in levels("G")],
                    "G_all: recite all docs": [(L, series("G_all", L)) for L in levels("G_all")]})
    ks = levels("D")
    if ks:
        plot_lines("fig2_distractors.png", "Effect of extra paragraphs", "Number of extra paragraphs k (0 = gold only)",
                   {c: [(0, series("B", 0))] + [(k, series(c, k)) for k in ks] for c in ("D", "E", "F", "F_oracle")})

    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = {"A": "A: closed book (IDK)", "A_noidk": "A_noidk: closed book", "B_idk": "B_idk: sufficient", "H": "H: insufficient", "H_trap": "H_trap: trap"}
    present = [(c, rate_line(ans, c)) for c in labels if rate_line(ans, c)]
    if not present:
        print("wrote scored.jsonl, tables.md, tests.md, fig1-2 in", run)
        return
    bottom = np.zeros(len(present))
    for o, col in (("correct", "#2a9d8f"), ("abstain", "#e9c46a"), ("hallucinate", "#e76f51")):
        vals = np.array([x[1]["" + o] for _, x in present])
        ax.bar([labels[c] for c, _ in present], vals, bottom=bottom, label=o, color=col)
        bottom += vals
    ax.set_title("Correct / abstain / hallucinate by sufficiency", fontsize=14)
    ax.set_ylabel("Fraction of answers", fontsize=12)
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(run, "fig3_sufficiency.png"), dpi=200)
    plt.close(fig)
    print("wrote scored.jsonl, tables.md, tests.md, fig1-3 in", run)


if __name__ == "__main__":
    main()
