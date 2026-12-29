"""Data tables for the spiking neural networks article.

Medium collapses runs of whitespace, so every table ships as an
image and no fenced block in the article depends on alignment.
Values are transcribed from one frozen run of spiking.py.
"""

from _renderer import (render, TEXT, NOTE_C, GOOD, BAD, NEUTRAL)


def table_cannot_move():
    rows = [
        ["surrogate gradient", "0.1487 ±0.0138", "0.6847 ±0.0226",
         "7.655e-01", "learns"],
        ["true gradient", "0.1487 ±0.0138", "0.1487 ±0.0138",
         "0.000e+00", "cannot move"],
    ]

    def col(v, r):
        return GOOD if r == 0 else BAD

    render("truegrad_table.png",
           "Identical networks, identical budget, different gradient",
           ["Trained with", "Before", "After 1500 steps",
            "Largest weight\nchange", "Verdict"],
           rows, [6.6, 5.0, 5.4, 5.2, 5.0],
           ["l", "c", "c", "c", "l"],
           [TEXT, NOTE_C, col, col, NOTE_C],
           footnote="5 seeds, chance is 0.1667. The true-gradient "
                    "network's accuracy is identical before and after "
                    "to four decimals because not one weight moved by "
                    "any amount — Adam with a zero gradient has a "
                    "zero numerator.")
    assert rows[1][1] == rows[1][2], "the whole point is nothing moved"
    assert rows[1][3] == "0.000e+00"


def table_width():
    rows = [
        ["1.0", "0.9410 ±0.0151", "0.6120 ±0.0167", "widest reach"],
        ["2.0", "0.9035 ±0.0248", "0.6433 ±0.0233", ""],
        ["5.0", "0.8610 ±0.0166", "0.6480 ±0.0165",
         "learns best, descends least"],
        ["10.0", "0.9205 ±0.0379", "0.6360 ±0.0230", ""],
        ["20.0", "0.9480 ±0.0208", "0.6033 ±0.0145",
         "descends best, learns worst"],
    ]

    def desc_c(v, r):
        return GOOD if v.startswith("0.948") else TEXT

    def acc_c(v, r):
        return GOOD if v.startswith("0.648") else (
            BAD if v.startswith("0.603") else TEXT)

    render("width_table.png",
           "Descending reliably and learning are not the same thing",
           ["Surrogate\nwidth k", "Descent rate",
            "Test accuracy", "Note"],
           rows, [4.2, 5.4, 5.4, 7.6],
           ["c", "c", "c", "l"],
           [NEUTRAL, desc_c, acc_c, NOTE_C],
           footnote="'Descent rate' is the share of surrogate steps "
                    "that actually reduced the true discrete loss, "
                    "evaluated directly. k=5 beats k=20 by +0.0447 on "
                    "accuracy against a 0.0233 seed spread, while "
                    "descending on 0.0870 fewer steps.")
    d = [float(r[1].split()[0]) for r in rows]
    a = [float(r[2].split()[0]) for r in rows]
    assert d.index(max(d)) != a.index(max(a)), "the inversion"


def table_locality():
    rows = [
        ["0.200", "+0.5396 ±0.0503", "0.6575", "1.0000"],
        ["0.100", "+0.3756 ±0.1313", "0.5825", "1.0000"],
        ["0.050", "+0.2175 ±0.1185", "0.5800", "1.0000"],
        ["0.020", "+0.0903 ±0.1490", "0.5000", "1.0000"],
        ["0.010", "+0.0810 ±0.0776", "0.5175", "1.0000"],
    ]

    def corr_c(v, r):
        x = float(v.split()[0])
        return GOOD if x > 0.4 else (BAD if x < 0.15 else NEUTRAL)

    def sign_c(v, r):
        return BAD if float(v) < 0.53 else TEXT

    render("locality_table.png",
           "Agreement with the true change, by probe scale",
           ["Probe scale", "Correlation", "Sign agreement",
            "Probes that\nmoved the loss"],
           rows, [4.4, 5.8, 5.6, 5.4],
           ["c", "c", "c", "c"],
           [NEUTRAL, corr_c, sign_c, NOTE_C],
           footnote="Random parameter directions, 5 seeds. Chance "
                    "sign agreement is 0.5000. Every probe at every "
                    "scale moved the loss, so the decay is not a flat "
                    "landscape — the surrogate carries no local "
                    "information.")
    assert float(rows[0][1].split()[0]) > 5 * float(
        rows[-1][1].split()[0]), "the collapse is the claim"


def table_cost():
    rows = [
        ["5", "0.6800 ±0.0209", "97.1", "0.2773"],
        ["10", "0.6853 ±0.0296", "193.9", "0.2770"],
        ["20", "0.6847 ±0.0226", "379.8", "0.2713"],
        ["40", "0.6647 ±0.0273", "753.4", "0.2691"],
    ]

    def acc_c(v, r):
        return BAD if v.startswith("0.664") else TEXT

    render("cost_table.png",
           "Eight times the compute, slightly worse",
           ["Timesteps", "Test accuracy", "Spikes per image",
            "Spike density"],
           rows, [4.0, 5.6, 5.2, 4.8],
           ["c", "c", "c", "c"],
           [NEUTRAL, acc_c, NOTE_C, NEUTRAL],
           footnote="Density is the share of all (neuron, timestep) "
                    "slots that fired. Roughly 73% of them stay "
                    "silent, and a silent slot is a message an "
                    "event-driven machine never sends — which is the "
                    "argument for building one.")
    a = [float(r[1].split()[0]) for r in rows]
    assert a[-1] < max(a), "more timesteps must not have helped"


if __name__ == "__main__":
    table_cannot_move()
    table_width()
    table_locality()
    table_cost()
