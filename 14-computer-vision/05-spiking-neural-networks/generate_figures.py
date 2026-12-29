"""Figures for the spiking neural networks article.

Drawn from spiking.py's own neuron and its frozen configuration, so
what the reader sees is what the script measured.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spiking as S

OUT = os.path.dirname(os.path.abspath(__file__)) + "/"
BG = "#FFFFFF"
TEXT = "#1F2937"
MUTED = "#6B7280"
LINE = "#2563EB"
SPIKE = "#DC2626"
GOOD = "#059669"
GREY = "#94A3B8"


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


def trace_one_neuron(current, T=20):
    """The membrane of a single LIF neuron under constant input."""
    V, vs, sp = 0.0, [], []
    for t in range(T):
        V = S.BETA * V + current - (S.THETA if (sp and sp[-1]) else 0)
        fired = V > S.THETA
        vs.append(V)
        sp.append(bool(fired))
    return np.array(vs), np.array(sp)


def make_header():
    fig, axes = plt.subplots(1, 2, figsize=(1700 / 150, 640 / 150),
                             dpi=150)
    fig.patch.set_facecolor(BG)

    # left: a neuron integrating and firing
    T = 20
    vs, sp = trace_one_neuron(0.35, T)
    ax = axes[0]
    ax.plot(range(T), vs, color=LINE, lw=1.8, zorder=3)
    ax.axhline(S.THETA, color=SPIKE, lw=1.2, ls="--", zorder=2)
    ax.text(T - 0.3, S.THETA + 0.03, "threshold", color=SPIKE,
            fontsize=9, ha="right")
    for t in np.where(sp)[0]:
        ax.plot([t, t], [0, S.THETA * 1.25], color=SPIKE, lw=2.4,
                alpha=0.75, zorder=1)
    style(ax, "a neuron integrates, then fires",
          "timestep", "membrane potential")
    ax.set_ylim(0, S.THETA * 1.35)

    # right: the step, its derivative, and the fabrication
    ax = axes[1]
    v = np.linspace(-1.0, 1.0, 801)
    ax.plot(v, S.hard_spike(v), color=TEXT, lw=2.2,
            label="the spike: a step", zorder=3)
    ax.plot(v, S.hard_grad(v), color=SPIKE, lw=2.6,
            label="its derivative: zero", zorder=4)
    for k, a in ((2.0, 0.35), (5.0, 0.65), (20.0, 1.0)):
        ax.plot(v, S.surrogate_grad(v, k), color=GOOD, lw=1.6,
                alpha=a, zorder=2, label="surrogate k=%g" % k)
    style(ax, "what is computed, and what is differentiated",
          "membrane potential minus threshold")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_ylim(-0.08, 1.15)

    fig.suptitle("Spiking Neural Networks: training with a gradient "
                 "that does not exist",
                 fontsize=15, fontweight="bold", color=TEXT, y=0.99)
    fig.text(0.5, 0.04,
             "The red line is the true derivative of a spike. It is "
             "zero everywhere, so backpropagation returns nothing and "
             "no weight ever moves. The green curves are what gets "
             "substituted in its place — derivatives of a "
             "function the network does not compute.",
             ha="center", fontsize=10, color=MUTED, fontstyle="italic")
    plt.tight_layout(rect=(0, 0.09, 1, 0.93))
    fig.savefig(OUT + "header_spiking.png", dpi=150, facecolor=BG,
                bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print("wrote header_spiking.png")


def make_locality():
    """The headline: agreement against probe scale."""
    eps = np.array(S.EPS_SWEEP, float)
    corr = np.array([0.5396, 0.3756, 0.2175, 0.0903, 0.0810])
    sd = np.array([0.0503, 0.1313, 0.1185, 0.1490, 0.0776])
    sign = np.array([0.6575, 0.5825, 0.5800, 0.5000, 0.5175])

    fig, axes = plt.subplots(1, 2, figsize=(1650 / 150, 620 / 150),
                             dpi=150)
    fig.patch.set_facecolor(BG)

    ax = axes[0]
    ax.errorbar(eps, corr, yerr=sd, color=LINE, lw=2.0, marker="o",
                ms=6, capsize=4, zorder=3)
    ax.axhline(0, color=GREY, lw=1.0, ls="--")
    ax.set_xscale("log")
    style(ax, "does it predict the true change?",
          "probe scale (log)", "correlation")
    ax.set_ylim(-0.15, 0.75)

    ax = axes[1]
    ax.plot(eps, sign, color=GOOD, lw=2.0, marker="s", ms=6,
            zorder=3)
    ax.axhline(0.5, color=SPIKE, lw=1.2, ls="--")
    ax.text(eps.max(), 0.508, "chance", color=SPIKE, fontsize=9,
            ha="right")
    ax.set_xscale("log")
    style(ax, "does it even get the sign right?",
          "probe scale (log)", "sign agreement")
    ax.set_ylim(0.45, 0.72)

    fig.suptitle("A surrogate gradient is not a local derivative",
                 fontsize=15, fontweight="bold", color=TEXT, y=0.99)
    fig.text(0.5, 0.04,
             "Along random parameter directions, the surrogate's "
             "prediction is compared with the true change in the "
             "discrete loss. Every probe moved the loss — this "
             "is not a flat landscape. Agreement simply evaporates "
             "as the probe shrinks toward an actual derivative.",
             ha="center", fontsize=10, color=MUTED, fontstyle="italic")
    plt.tight_layout(rect=(0, 0.10, 1, 0.92))
    fig.savefig(OUT + "locality.png", dpi=150, facecolor=BG,
                bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print("wrote locality.png")
    assert corr[0] > 5 * corr[-1], "the collapse is the whole figure"


def make_width():
    """Descent reliability and learning pull in opposite directions."""
    k = np.array(S.K_SWEEP, float)
    desc = np.array([0.9410, 0.9035, 0.8610, 0.9205, 0.9480])
    acc = np.array([0.6120, 0.6433, 0.6480, 0.6360, 0.6033])
    dsd = np.array([0.0151, 0.0248, 0.0166, 0.0379, 0.0208])
    asd = np.array([0.0167, 0.0233, 0.0165, 0.0230, 0.0145])

    fig, ax = plt.subplots(figsize=(1500 / 150, 620 / 150), dpi=150)
    fig.patch.set_facecolor(BG)
    ax.errorbar(k, desc, yerr=dsd, color=LINE, lw=2.0, marker="o",
                ms=6, capsize=4, label="descent rate")
    style(ax, None, "surrogate width k (log)", "descent rate")
    ax.set_xscale("log")
    ax.set_ylim(0.80, 1.00)
    ax.tick_params(axis="y", colors=LINE)
    ax.yaxis.label.set_color(LINE)

    ax2 = ax.twinx()
    ax2.errorbar(k, acc, yerr=asd, color=GOOD, lw=2.0, marker="s",
                 ms=6, capsize=4, label="test accuracy")
    ax2.set_ylabel("test accuracy", fontsize=10, color=GOOD)
    ax2.tick_params(axis="y", colors=GOOD, labelsize=9)
    for sp in ("top",):
        ax2.spines[sp].set_visible(False)
    ax2.spines["right"].set_edgecolor(GOOD)
    # wide enough that no error bar is clipped off the axis
    ax2.set_ylim(0.575, 0.675)

    ax.set_title("The width that descends most reliably learns worst",
                 fontsize=14, fontweight="bold", color=TEXT, pad=10)
    fig.text(0.5, 0.015,
             "k=20 reduces the true loss on 0.9480 of steps and ends "
             "at 0.6033; k=5 descends on only 0.8610 and ends at "
             "0.6480. A narrow surrogate passes gradient only to "
             "neurons almost exactly at threshold — a safe step, "
             "and a small one.",
             ha="center", fontsize=10, color=MUTED, fontstyle="italic")
    plt.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(OUT + "width.png", dpi=150, facecolor=BG,
                bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print("wrote width.png")
    assert desc.argmax() != acc.argmax(), "the inversion is the point"
    lo = min((acc - asd).min(), (acc + asd).max())
    assert ax2.get_ylim()[0] <= (acc - asd).min(), "a bar is clipped"
    assert ax2.get_ylim()[1] >= (acc + asd).max(), "a bar is clipped"


if __name__ == "__main__":
    make_header()
    make_locality()
    make_width()
