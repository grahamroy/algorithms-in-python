"""Data tables for the generative vision article.

Medium collapses runs of whitespace, so every table ships as an
image and no fenced block in the article depends on alignment.
Values are transcribed from one frozen run of genvis.py, and each
builder asserts the claim its table exists to support.
"""

from _renderer import (render, TEXT, NOTE_C, GOOD, BAD, NEUTRAL)


# =====================================================================
# Measurement 2 -- storing a distribution vs reaching it.
# =====================================================================
def table_gap():
    rows = [
        ["1 class, 1 radius", "64", "0.9219 ±0.0156",
         "0.0060 ±0.0000", "15.5 / 64", "154x"],
        ["4 classes, 1 radius", "256", "0.5449 ±0.0762",
         "0.0010 ±0.0010", "1.5 / 256", "545x"],
        ["4 classes, 2 radii", "656", "0.1667 ±0.0133",
         "0.0010 ±0.0010", "2.5 / 656", "167x"],
    ]

    def rec_c(v, _r=0):
        return GOOD if float(v.split()[0]) > 0.8 else (
            BAD if float(v.split()[0]) < 0.3 else NEUTRAL)

    render("gap_table.png",
           "The same decoder, asked two different questions",
           ["Distribution", "Images", "Reconstruction\n(exact)",
            "Sampling\n(exact)", "Coverage", "Ratio"],
           rows, [6.4, 3.0, 5.0, 5.0, 4.2, 3.2],
           ["l", "c", "c", "c", "c", "c"],
           [TEXT, NEUTRAL, rec_c, BAD, NOTE_C, TEXT],
           footnote="VAE, width 16, 3000 steps, 2 seeds, 1000 samples "
                    "each. 'Exact' means every one of the 256 pixels "
                    "matches a real image — no tolerance. "
                    "'Coverage' counts how many distinct real images "
                    "the model ever produced.")
    assert float(rows[0][2].split()[0]) > 0.9
    assert float(rows[0][3].split()[0]) < 0.01


# =====================================================================
# Measurement 3 -- is the prior to blame?
# =====================================================================
def table_prior():
    rows = [
        ["1 class, 1 radius", "0.0210", "0.0500", "+0.0290",
         "3.2607", "2.8133"],
        ["4 classes, 1 radius", "0.0020", "0.0045", "+0.0025",
         "3.8759", "3.4444"],
        ["4 classes, 2 radii", "0.0025", "0.0020", "-0.0005",
         "3.4613", "3.2429"],
    ]

    def chg(v, _r=0):
        return GOOD if v.startswith("+") else BAD

    render("prior_table.png",
           "Aiming the prior properly helps, and does not rescue it",
           ["Distribution", "within 1px\nfrom N(0,I)",
            "within 1px\nfrom fitted", "Change",
            "Distance\nfrom N(0,I)", "Distance\nfrom fitted"],
           rows, [6.4, 4.4, 4.4, 3.4, 4.4, 4.4],
           ["l", "c", "c", "c", "c", "c"],
           [TEXT, TEXT, TEXT, chg, NOTE_C, NOTE_C],
           footnote="'Fitted' samples from a full-covariance Gaussian "
                    "fitted to the encoded training set instead of the "
                    "N(0,I) the loss assumed. Every distance falls and "
                    "the best hit rate more than doubles — to "
                    "exactly 5%, and no further. The aim was slightly "
                    "wrong; the reach is what is binding.")
    assert rows[0][3].startswith("+"), "the fitted prior does help"
    assert float(rows[0][2]) <= 0.05, \
        "and still fails in absolute terms"


if __name__ == "__main__":
    table_gap()
    table_prior()
