"""Figures for the MapReduce article.

Drawn from mapreduce.py's own stage and cost model, so what the
reader sees is what the script measured.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mapreduce as M

OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
BG = "#FFFFFF"
TEXT = "#1F2937"
MUTED = "#6B7280"
BLUE = "#2563EB"
RED = "#DC2626"
GREEN = "#059669"
GREY = "#94A3B8"
AMBER = "#D97706"


def style(ax, title=None, xl=None, yl=None):
    ax.set_facecolor(BG)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_edgecolor(GREY)
    ax.tick_params(colors=MUTED, labelsize=9)
    if title:
        ax.set_title(title, fontsize=11.5, color=TEXT, pad=6)
    if xl:
        ax.set_xlabel(xl, fontsize=10, color=MUTED)
    if yl:
        ax.set_ylabel(yl, fontsize=10, color=MUTED)


def make_header():
    """Reducer loads under two skews, and what a combiner does."""
    fig, axes = plt.subplots(1, 3, figsize=(1750 / 150, 620 / 150),
                             dpi=150)
    fig.patch.set_facecolor(BG)
    R = 16
    for ax, (s, comb, title) in zip(axes, (
            (0.0, None, "uniform keys"),
            (1.25, None, "skewed keys"),
            (1.25, M.sum_reduce, "skewed, with a combiner"))):
        d = M.make_corpus(M.N_DOCS, M.DOC_LEN, s, seed=0)
        _, info = M.run(d, 8, R, combiner=comb)
        L = info["loads"]
        colours = [RED if v == L.max() else BLUE for v in L]
        ax.bar(range(R), L, color=colours, width=0.82)
        ax.axhline(L.mean(), color=GREY, lw=1.2, ls="--")
        style(ax, "%s\nspeedup %.2f of %d" % (title, M.speedup(L), R),
              "reducer", "records received" if ax is axes[0] else None)
        ax.set_ylim(0, max(L.max() * 1.15, 1))
    fig.suptitle("MapReduce: the job ends when the slowest reducer "
                 "does",
                 fontsize=15, fontweight="bold", color=TEXT, y=0.99)
    fig.text(0.5, 0.035,
             "Same code, same cluster, same 120,000 records. The "
             "dashed line is the average load and the red bar is the "
             "one that decides when the job finishes. Skew alone "
             "takes 16 machines from 15.72x down to 3.70x; "
             "pre-aggregation hands it back.",
             ha="center", fontsize=10, color=MUTED, fontstyle="italic")
    plt.tight_layout(rect=(0, 0.09, 1, 0.92))
    fig.savefig(OUT + "header_mapreduce.png", dpi=150, facecolor=BG,
                bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print("wrote header_mapreduce.png")


def make_ceiling():
    """Adding machines against a hot key."""
    d = M.make_corpus(M.N_DOCS, M.DOC_LEN, M.SKEW_HOT, seed=0)
    c = M.sequential_counts(d)
    tot = float(sum(c.values()))
    bound = tot / max(c.values())
    Rs = np.array(M.REDUCER_SWEEP, float)
    h = [M.speedup(M.loads_hash(c, int(R))) for R in Rs]
    r = [M.speedup(M.loads_range(c, int(R))) for R in Rs]
    l = [M.speedup(M.loads_lpt(c, int(R))) for R in Rs]

    fig, ax = plt.subplots(figsize=(1550 / 150, 640 / 150), dpi=150)
    fig.patch.set_facecolor(BG)
    ax.plot(Rs, Rs, color=GREY, lw=1.4, ls=":", label="ideal (linear)")
    ax.axhline(bound, color=RED, lw=2.0, ls="--",
               label="hot-key bound %.2f" % bound)
    ax.plot(Rs, l, color=GREEN, lw=2.2, marker="o", ms=6,
            label="optimal schedule (LPT)")
    ax.plot(Rs, h, color=BLUE, lw=2.0, marker="s", ms=5,
            label="hash partitioning")
    ax.plot(Rs, r, color=AMBER, lw=2.0, marker="^", ms=5,
            label="range partitioning")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    style(ax, None, "reducers (log)", "speedup (log)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("No number of machines gets under the hot key",
                 fontsize=14, fontweight="bold", color=TEXT, pad=10)
    fig.text(0.5, 0.015,
             "At this skew the commonest key is 0.2429 of all "
             "records, so a reduce that needs all of a key's values "
             "at once can never beat 4.12x. An optimal schedule "
             "reaches exactly that at 8 reducers and stays there "
             "through 256.",
             ha="center", fontsize=10, color=MUTED, fontstyle="italic")
    plt.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(OUT + "ceiling.png", dpi=150, facecolor=BG,
                bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print("wrote ceiling.png  (bound %.4f)" % bound)
    assert abs(l[0] - l[-1]) < 1e-6, "the flat line is the figure"


def make_skew():
    """Speedup against skew, with and without a combiner."""
    ss = np.array(M.ZIPF_SWEEP, float)
    plain, comb, ratio = [], [], []
    for s in ss:
        d = M.make_corpus(M.N_DOCS, M.DOC_LEN, s, seed=0)
        _, a = M.run(d, 8, 16, combiner=None)
        _, b = M.run(d, 8, 16, combiner=M.sum_reduce)
        plain.append(M.speedup(a["loads"]))
        comb.append(M.speedup(b["loads"]))
        ratio.append(b["shuffled"] / a["shuffled"])

    fig, axes = plt.subplots(1, 2, figsize=(1650 / 150, 600 / 150),
                             dpi=150)
    fig.patch.set_facecolor(BG)
    ax = axes[0]
    ax.axhline(16, color=GREY, lw=1.2, ls=":", label="16 machines")
    ax.plot(ss, comb, color=GREEN, lw=2.2, marker="o", ms=6,
            label="with a combiner")
    ax.plot(ss, plain, color=RED, lw=2.2, marker="s", ms=6,
            label="without")
    style(ax, "parallelism against skew", "Zipf exponent s",
          "speedup of 16 reducers")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_ylim(0, 17.5)

    ax = axes[1]
    ax.plot(ss, ratio, color=BLUE, lw=2.2, marker="D", ms=6)
    style(ax, "shuffle traffic the combiner removes",
          "Zipf exponent s", "records moved, as a fraction")
    ax.set_ylim(0, 0.38)

    fig.suptitle("A combiner is not only a bandwidth optimisation",
                 fontsize=15, fontweight="bold", color=TEXT, y=0.99)
    fig.text(0.5, 0.035,
             "Pre-aggregation collapses each key to one record per "
             "split, so reducer load stops tracking how OFTEN keys "
             "occur and starts tracking how MANY there are. The "
             "skew stays in the data; it leaves the shuffle.",
             ha="center", fontsize=10, color=MUTED, fontstyle="italic")
    plt.tight_layout(rect=(0, 0.09, 1, 0.92))
    fig.savefig(OUT + "skew.png", dpi=150, facecolor=BG,
                bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print("wrote skew.png")
    assert plain[-1] < 3.0 and comb[-1] > 14.0, "the gap is the figure"


if __name__ == "__main__":
    make_header()
    make_ceiling()
    make_skew()
