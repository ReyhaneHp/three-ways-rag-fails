"""Draw the three README figures from results/*/tables.md and tests.md."""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets"
OUT.mkdir(exist_ok=True)

CELADON, SUN, OLD, CHERRY, INK = "#BBD8B3", "#F3B61F", "#A29F15", "#510D0A", "#191102"
CREAM, GRID, MUTED = "#FBF8EE", "#D8D0B8", "#46391F"
BAND = "#E4EEDD"  # light celadon, opaque

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "figure.facecolor": CREAM, "axes.facecolor": CREAM, "savefig.facecolor": CREAM,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.labelsize": 12,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
})

NUM = r"(-?\d+\.\d+)"
CI = rf"{NUM} \[{NUM}, {NUM}\]"


def titles(fig, title, sub, y=0.97):
    fig.text(0.04, y, title, fontsize=16, fontweight="bold", ha="left", va="top")
    fig.text(0.04, y - 0.058, sub, fontsize=11, color=MUTED, ha="left", va="top")


def first_table_f1(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("## ") and rows:
            break
        m = re.match(rf"\|\s*(\w+)\s*\|\s*(\d+)\s*\|\s*\d+\s*\|\s*{CI}\s*\|\s*{CI}\s*\|", line)
        if m:
            c, lv = m.group(1), int(m.group(2))
            rows[(c, lv)] = dict(em=tuple(map(float, m.group(3, 4, 5))),
                                 f1=tuple(map(float, m.group(6, 7, 8))))
    return rows


# ---------------------------------------------------------------- Figure 1
def fig1():
    d = first_table_f1(ROOT / "results/mac_p1/tables.md")
    levels = [1000, 2000, 4000, 8000]
    fig, ax = plt.subplots(figsize=(10, 6.2))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.84, bottom=0.12)
    titles(fig, "Paper 1 · Length alone hurts",
           "F1 vs. total prompt length (95% bootstrap CI, n = 200): flat to 2k tokens, a significant drop at 4k, collapse at 8k.")
    ax.axvspan(0, 2000, color=BAND, zorder=0)
    ax.text(1000, 0.815, "no effect", ha="center", va="center", fontsize=11,
            fontstyle="italic", color=MUTED)
    ax.grid(axis="y")

    def series(cond, color, label, marker, dx=0):
        ys = [d[(cond, l)]["f1"] for l in levels]
        xs = [l + dx for l in levels]
        m = [y[0] for y in ys]
        err = [[y[0] - y[1] for y in ys], [y[2] - y[0] for y in ys]]
        ax.errorbar(xs, m, yerr=err, color=color, lw=2.4, marker=marker, ms=7,
                    capsize=4, elinewidth=1.6, label=label, zorder=3)
        return xs, m

    series("C", CHERRY, "C · gold docs + whitespace filler", "o", -40)
    series("G_all", SUN, "G_all · recite, then answer", "s", 40)

    b = d[("B", 0)]["f1"]
    ax.errorbar([330], [b[0]], yerr=[[b[0] - b[1]], [b[2] - b[0]]], color=OLD, marker="D",
                ms=10, capsize=4, elinewidth=1.8, ls="none", zorder=4)
    ax.annotate("B: no filler", (330, b[1]), xytext=(150, b[1] - 0.04), ha="left",
                va="top", fontsize=11, fontweight="bold", color=OLD)

    em_lo, em_hi = d[("B", 0)]["em"][0], d[("C", 8000)]["em"][0]
    c8 = d[("C", 8000)]["f1"]
    ax.annotate(f"EM {em_lo:.2f} → {em_hi:.2f}", xy=(7960, c8[0]), xytext=(6000, 0.10),
                fontsize=12, fontweight="bold", color=CHERRY, ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", color=CHERRY, lw=1.6,
                                shrinkA=2, shrinkB=6, connectionstyle="arc3,rad=0"))

    ax.set_xlim(0, 8600)
    ax.set_ylim(0, 0.85)
    ax.set_xticks([330, 1000, 2000, 4000, 8000])
    ax.set_xticklabels(["B\n(~330)", "1,000", "2,000", "4,000", "8,000"])
    ax.set_xlabel("Total prompt tokens")
    ax.set_ylabel("F1")
    leg = ax.legend(loc="upper right", frameon=False, fontsize=11)
    fig.savefig(OUT / "fig_paper1_length.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- Figure 2
def fig2():
    txt = (ROOT / "results/full/tests.md").read_text()
    t = {}
    for m in re.finditer(rf"\|\s*(\w+)\((\d)\) vs (\w+)\((\d)\)\s*\|\s*\d+\s*\|[^|]*\|\s*([\d.]+)\s*\|\s*{CI}\s*\|", txt):
        t[(m.group(1), m.group(3), int(m.group(2)))] = tuple(map(float, m.group(6, 7, 8)))
    groups = [("Hard − random\n(D − E)", "D", "E"),
              ("Reordered − hard\n(F − D)", "F", "D"),
              ("Oracle order − hard\n(F_oracle − D)", "F_oracle", "D")]
    ks = [2, 4, 8]
    fig, ax = plt.subplots(figsize=(10, 6.4))
    fig.subplots_adjust(left=0.27, right=0.70, top=0.84, bottom=0.12)
    titles(fig, "Paper 2 · Which differences are real?",
           "Paired bootstrap, 10,000 resamples, n = 200. Equal prompt length within each k.")
    ypos, y = [], 0
    centers = []
    for gi, (gl, a, b) in enumerate(groups):
        ys = []
        for k in ks:
            m, lo, hi = t[(a, b, k)]
            sig = lo > 0 or hi < 0
            col, lw = (CHERRY, 3.6) if sig else (OLD, 2.2)
            ax.plot([lo, hi], [y, y], color=col, lw=lw, solid_capstyle="butt", zorder=3)
            ax.plot([m], [y], "o", color=col, ms=8 if sig else 7, zorder=4)
            ax.text(1.02, y, f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]".replace("-", "−"),
                    transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=11,
                    color=CHERRY if sig else INK, fontweight="bold" if sig else "normal")
            ypos.append((y, f"k = {k}"))
            ys.append(y)
            y += 1
        centers.append((gl, ys))
        if gi < 2:
            ax.axhline(y + 0.0, color=GRID, lw=1.0, zorder=1)
        y += 1
    ax.axvline(0, color=INK, lw=1.4, zorder=2)
    ax.set_yticks([p[0] for p in ypos])
    ax.set_yticklabels([p[1] for p in ypos])
    ax.set_ylim(y - 1.3, -0.8)
    for gl, ys in centers:
        ax.text(-0.14, sum(ys) / 3, gl, transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=11.5, fontweight="bold")
    ax.set_xlim(-0.14, 0.09)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("ΔF1 (first − second), 95% CI")
    fig.savefig(OUT / "fig_paper2_forest.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- Figure 3
def fig3():
    rates = {}
    sec = False
    for line in (ROOT / "results/full/tables.md").read_text().splitlines():
        if line.startswith("## "):
            sec = line.startswith("## Outcome rates")
            continue
        m = re.match(r"\|\s*(\w+)\s*\|\s*\d+\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", line)
        if sec and m:
            rates[m.group(1)] = tuple(float(m.group(i)) for i in (2, 3, 4))
    rows = [("A", "A · closed book"), ("A_noidk", "A_noidk · closed book, no IDK option"),
            ("B_idk", "B_idk · sufficient context"), ("H", "H · insufficient context"),
            ("H_trap", "H_trap · answer string in an unrelated doc")]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(left=0.37, right=0.96, top=0.77, bottom=0.12)
    titles(fig, "Paper 3 · Correct, abstain or hallucinate?",
           "Share of 200 answers per condition (50 for H_trap), lexical Contains-Answer outcome classifier.")
    segs = [("Correct", OLD, INK), ("Abstain", SUN, INK), ("Hallucinate", CHERRY, CREAM)]
    for i, (key, _) in enumerate(rows):
        left = 0
        for j, (nm, col, tc) in enumerate(segs):
            v = rates[key][j] * 100
            ax.barh(i, v, left=left, color=col, edgecolor=CREAM, linewidth=1.5, height=0.62,
                    label=nm if i == 0 else None, zorder=3)
            if v >= 6:
                ax.text(left + v / 2, i, f"{v:.1f}%", ha="center", va="center",
                        color=tc, fontsize=11, fontweight="bold", zorder=4)
            left += v
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xticklabels([f"{x}%" for x in range(0, 101, 20)])
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Share of responses")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.55, 1.02), ncol=3, frameon=False,
              fontsize=11, handlelength=1.2, columnspacing=1.8)
    fig.savefig(OUT / "fig_paper3_outcomes.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig1(); fig2(); fig3()
