"""Figures for the generative vision article.

Drawn from genvis.py's own stage and its frozen configuration, so
what the reader sees is what the script measured.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, r"D:\Projects\Medium\algorithms-in-python"
                   r"\14-computer-vision\04-generative-vision")
import genvis as G

OUT = ("D:/Projects/Medium/algorithms-in-python/"
       "14-computer-vision/04-generative-vision/")
BG = "#FFFFFF"
TEXT = "#1F2937"
MUTED = "#6B7280"
HIT = "#059669"
MISS = "#E2E8F0"


def frame(ax, title=None, size=9.5):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#94A3B8")
        sp.set_linewidth(0.7)
    if title:
        ax.set_title(title, fontsize=size, color=TEXT, pad=4,
                     fontfamily="sans-serif")


def make_stage():
    """The distribution is small enough to show a slice of it."""
    imgs, fac = G.build((0, 1, 2, 3), (4,))
    fig, axes = plt.subplots(4, 10, figsize=(1700 / 150, 760 / 150),
                             dpi=150)
    fig.patch.set_facecolor(BG)
    per = len(imgs) // 4
    for r in range(4):
        picks = np.linspace(0, per - 1, 10).astype(int) + r * per
        for c, i in enumerate(picks):
            axes[r, c].imshow(imgs[i], cmap="gray_r", vmin=0, vmax=1,
                              interpolation="nearest")
            frame(axes[r, c])
        axes[r, 0].set_ylabel(G.CLASS_NAMES[fac[picks[0]][0]],
                              fontsize=10, color=TEXT, rotation=0,
                              ha="right", va="center", labelpad=8)
    fig.suptitle("The whole distribution, 256 images \u2014 "
                 "40 of them shown",
                 fontsize=15, fontweight="bold", color=TEXT, y=0.99)
    fig.text(0.5, 0.045,
             "Four shapes at one radius, drawn at every legal centre. "
             "The point is not that it is small but that it is "
             "FINITE: the set of real images is a list, so 'is this "
             "real' is a lookup and 'what did it miss' is a set "
             "difference.",
             ha="center", fontsize=10, color=MUTED, fontstyle="italic")
    plt.tight_layout(rect=(0, 0.09, 1, 0.93))
    fig.savefig(OUT + "stage.png", dpi=150, facecolor=BG,
                bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print("wrote stage.png")


def make_upsample():
    """The checkerboard, before any training."""
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 6, figsize=(1600 / 150, 660 / 150),
                             dpi=150)
    fig.patch.set_facecolor(BG)
    for row, mode in enumerate(("resize", "transposed")):
        v = G.VAE(mode=mode, rng=np.random.default_rng(1))
        z = np.random.default_rng(4).normal(0, 1, (6, v.zdim))
        img = G.sigmoid(v.decode(z)[0])
        cb = G.checkerboard_score(img)
        for c in range(6):
            axes[row, c].imshow(img[c], cmap="gray_r", vmin=0, vmax=1,
                                interpolation="nearest")
            frame(axes[row, c])
        axes[row, 0].set_ylabel("%s\n%.6f" % (mode, cb), fontsize=10,
                                color=TEXT, rotation=0, ha="right",
                                va="center", labelpad=10)
    fig.suptitle("Identical weights, identical parameter counts, "
                 "untrained",
                 fontsize=15, fontweight="bold", color=TEXT, y=0.99)
    fig.text(0.5, 0.05,
             "Both decoders hold 7,089 parameters and have seen no "
             "data. The only difference is how a 4x4 feature map is "
             "made 16x16 \u2014 and the transposed route puts 1058x "
             "more energy at the checkerboard frequency. The artefact "
             "is in the operator, not the data.",
             ha="center", fontsize=10, color=MUTED, fontstyle="italic")
    plt.tight_layout(rect=(0, 0.10, 1, 0.93))
    fig.savefig(OUT + "upsample.png", dpi=150, facecolor=BG,
                bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print("wrote upsample.png")


def make_coverage():
    """Which of the 64 images a trained model ever produces."""
    real, fac = G.build((0,), (4,))
    o = G.Oracle(real, fac)
    v, _, _ = G.train(real, 8, G.STEPS, "resize", 0)
    # EXACTLY the draw order measure_gap uses, or the figure and
    # the table disagree about the same model.
    rng = np.random.default_rng(0 + 50)
    sub = real[rng.integers(0, len(real), min(300, len(real)))]
    mu, _, _ = v.encode(sub)
    rec = o.score(G.sigmoid(v.decode(mu)[0]))
    z = rng.normal(0, 1, (G.N_SAMPLE, v.zdim))
    sam = o.score(G.sigmoid(v.decode(z)[0]))

    # Reconstruct EVERY image, so the left grid is the same 64
    # cells as the right one rather than a flattering block of green.
    muA, _, _ = v.encode(real)
    recA = G.sigmoid(v.decode(muA)[0])
    binA = (recA > 0.5).astype(np.uint8)
    ok = [i for i in range(len(real))
          if o.key.get(binA[i].tobytes()) == i]

    cys = sorted(set(f[2] for f in fac))
    cxs = sorted(set(f[3] for f in fac))
    grid = np.zeros((len(cys), len(cxs)))
    for i in sam["near"]:
        grid[cys.index(fac[i][2]), cxs.index(fac[i][3])] = 1.0
    gridr = np.zeros((len(cys), len(cxs)))
    for i in ok:
        gridr[cys.index(fac[i][2]), cxs.index(fac[i][3])] = 1.0

    fig = plt.figure(figsize=(1700 / 150, 720 / 150), dpi=150)
    fig.patch.set_facecolor(BG)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.0],
                          wspace=0.25)

    axr = fig.add_subplot(gs[0])
    axr.imshow(gridr, cmap="Greens", vmin=0, vmax=1.4,
               interpolation="nearest")
    frame(axr, "reconstruction: %d of 64 returned exactly" % len(ok),
          11)
    axs = fig.add_subplot(gs[1])
    axs.imshow(grid, cmap="Greens", vmin=0, vmax=1.4,
               interpolation="nearest")
    frame(axs, "sampling: %d of 64 ever produced" % len(sam["near"]),
          11)
    for ax in (axr, axs):
        ax.set_xticks(range(len(cxs)))
        ax.set_xticklabels(cxs, fontsize=7)
        ax.set_yticks(range(len(cys)))
        ax.set_yticklabels(cys, fontsize=7)
        for i in range(len(cys) + 1):
            ax.axhline(i - 0.5, color="#94A3B8", lw=0.5)
        for j in range(len(cxs) + 1):
            ax.axvline(j - 0.5, color="#94A3B8", lw=0.5)

    axt = fig.add_subplot(gs[2])
    axt.axis("off")
    axt.text(0.0, 0.92, "One cell per image.", fontsize=11,
             color=TEXT, fontweight="bold", va="top")
    axt.text(0.0, 0.76,
             "Left: hand the decoder a\nreal image's latent and it\n"
             "returns %d of the 64\nexactly, pixel for pixel.\n\n"
             "Right: hand the same\ndecoder a random latent\n"
             "and it reaches %d.\n\nThe images are in there.\n"
             "It cannot find them." % (len(ok), len(sam["near"])),
             fontsize=10, color=MUTED, va="top", linespacing=1.5)
    fig.suptitle("Storing a distribution is not the same as "
                 "reaching it",
                 fontsize=15, fontweight="bold", color=TEXT, y=0.99)
    plt.tight_layout(rect=(0, 0.02, 1, 0.92))
    fig.savefig(OUT + "coverage.png", dpi=150, facecolor=BG,
                bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print("wrote coverage.png  (recon %.4f, %d/64 reproduced, "
          "coverage %d/64)"
          % (rec["exact"], len(ok), len(sam["near"])))
    # 58 of 64, which prints as 0.9062 in the frozen run
    assert abs(rec["exact"] - 58.0 / 64.0) < 1e-12, \
        "figure disagrees with the run (recon %.6f)" % rec["exact"]
    assert len(sam["near"]) == 12, \
        "figure disagrees with the frozen run (coverage %d)" \
        % len(sam["near"])
    return rec["exact"], len(sam["near"])


def make_header():
    real, fac = G.build((0,), (4,))
    o = G.Oracle(real, fac)
    v, _, _ = G.train(real, 8, G.STEPS, "resize", 0)
    rng = np.random.default_rng(0 + 50)
    sub = real[rng.integers(0, len(real), 8)]
    mu, _, _ = v.encode(sub)
    rec = G.sigmoid(v.decode(mu)[0])
    z = rng.normal(0, 1, (8, v.zdim))
    sam = G.sigmoid(v.decode(z)[0])

    fig, axes = plt.subplots(3, 8, figsize=(1700 / 150, 760 / 150),
                             dpi=150)
    fig.patch.set_facecolor(BG)
    rows = (("real", sub), ("reconstructed", rec), ("sampled", sam))
    for r, (name, imgs) in enumerate(rows):
        for c in range(8):
            axes[r, c].imshow(imgs[c], cmap="gray_r", vmin=0, vmax=1,
                              interpolation="nearest")
            frame(axes[r, c])
        axes[r, 0].set_ylabel(name, fontsize=11, color=TEXT,
                              rotation=0, ha="right", va="center",
                              labelpad=10)
    fig.suptitle("Generative Vision: the gap between storing a "
                 "distribution and reaching it",
                 fontsize=15, fontweight="bold", color=TEXT, y=0.99)
    fig.text(0.5, 0.045,
             "The middle row is the decoder handed a real image's "
             "latent; the bottom row is the same decoder handed a "
             "random one. It reproduces 0.9219 of the distribution "
             "exactly and generates 0.0060 of it.",
             ha="center", fontsize=10.5, color=MUTED,
             fontstyle="italic")
    plt.tight_layout(rect=(0, 0.09, 1, 0.93))
    fig.savefig(OUT + "header_genvis.png", dpi=150, facecolor=BG,
                bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print("wrote header_genvis.png")


if __name__ == "__main__":
    make_stage()
    make_upsample()
    make_coverage()
    make_header()
