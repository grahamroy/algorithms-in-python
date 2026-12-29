"""Data tables for the MapReduce article.

Medium collapses runs of whitespace, so every table ships as an
image and no fenced block in the article depends on alignment.
Values are transcribed from one frozen run of mapreduce.py.
"""

from _renderer import (render, TEXT, NOTE_C, GOOD, BAD, NEUTRAL)


def table_skew():
    rows = [
        ["0.00", "0.0004", "120,000", "37,983", "15.72", "15.89"],
        ["0.50", "0.0072", "120,000", "35,600", "14.90", "15.81"],
        ["1.00", "0.1119", "120,000", "22,096", "6.52", "15.42"],
        ["1.25", "0.2429", "120,000", "12,066", "3.70", "15.23"],
        ["1.50", "0.3860", "120,000", "5,586", "2.50", "15.10"],
    ]

    def plain_c(v, r):
        x = float(v)
        return BAD if x < 5 else (GOOD if x > 14 else NEUTRAL)

    def comb_c(v, r):
        return GOOD

    render("skew_table.png",
           "What skew costs, and what a combiner gives back",
           ["Zipf s", "Hottest key\nshare", "Records in",
            "Shuffled with\na combiner", "Speedup\nwithout",
            "Speedup\nwith"],
           rows, [3.6, 4.6, 4.4, 5.2, 4.6, 4.4],
           ["c", "c", "c", "c", "c", "c"],
           [NEUTRAL, NOTE_C, NOTE_C, NOTE_C, plain_c, comb_c],
           footnote="16 reducers, 8 splits. Speedup is total work "
                    "over the largest reducer load. Skew alone takes "
                    "the job from 15.72x to 2.50x; pre-aggregation "
                    "holds it above 15x at every skew, because it "
                    "removes the data's skew from the shuffle.")
    assert float(rows[-1][4]) < 3.0 and float(rows[-1][5]) > 15.0
    # hot-key shares must rise monotonically with s, and these exact
    # values appear in SELF-TEST 2 of the frozen run
    shares = [float(r[1]) for r in rows]
    assert shares == sorted(shares), "skew must increase with s"
    assert shares[0] == 0.0004 and shares[-1] == 0.3860


def table_stage():
    rows = [
        ["0.00", "5000", "0.0004", "0.0034", "uniform"],
        ["0.50", "5000", "0.0072", "0.0356", ""],
        ["1.00", "4912", "0.1119", "0.3213", "roughly natural text"],
        ["1.25", "3948", "0.2429", "0.5762", ""],
        ["1.50", "2176", "0.3860", "0.7737", "one key dominates"],
    ]

    def hot_c(v, r):
        x = float(v)
        return BAD if x > 0.2 else (GOOD if x < 0.01 else NEUTRAL)

    render("stage_table.png",
           "Skew as a dial, not a property of the dataset",
           ["Zipf s", "Distinct keys", "Hottest key\nshare",
            "Top-10 share", "Note"],
           rows, [3.6, 4.8, 4.8, 4.6, 6.4],
           ["c", "c", "c", "c", "l"],
           [NEUTRAL, NOTE_C, hot_c, NOTE_C, NOTE_C],
           footnote="Word w gets probability proportional to "
                    "1/(w+1)^s over a 5,000-word vocabulary. Real "
                    "key distributions — users, URLs, product "
                    "IDs, error codes — all have a head like "
                    "this, which is why the skewed rows are the "
                    "normal case rather than the pathological one.")
    shares = [float(r[2]) for r in rows]
    assert shares == sorted(shares), "skew must increase with s"


def table_ceiling():
    rows = [
        ["8", "3.25", "1.10", "4.12", "1.0000"],
        ["16", "3.70", "1.15", "4.12", "1.0000"],
        ["32", "3.94", "1.21", "4.12", "1.0000"],
        ["64", "4.05", "1.30", "4.12", "1.0000"],
        ["128", "4.09", "1.42", "4.12", "1.0000"],
        ["256", "4.11", "1.58", "4.12", "1.0000"],
    ]

    def rng_c(v, r):
        return BAD

    render("ceiling_table.png",
           "Thirty-two times the machines, the same job length",
           ["Reducers", "Hash", "Range", "Optimal (LPT)",
            "Fraction of\nthe bound"],
           rows, [4.2, 4.2, 4.2, 5.4, 5.2],
           ["c", "c", "c", "c", "c"],
           [NEUTRAL, TEXT, rng_c, GOOD, NOTE_C],
           footnote="Zipf s=1.25, no combiner, so the reduce needs "
                    "every value for a key at once. The hottest key "
                    "is 0.2429 of all records, which bounds any "
                    "schedule at 4.1176x — and an optimal one "
                    "sits exactly on it from 8 reducers to 256.")
    assert rows[0][3] == rows[-1][3], "the flat column is the point"


def table_combiner():
    rows = [
        ["no combiner", "0 of 4912", "—", "120,000", "exact"],
        ["mean of means", "3386 of 4912", "0.4504", "22,096",
         "silently wrong"],
        ["emit (sum, count)", "0 of 4912", "7.6e-15", "22,096",
         "exact, same traffic"],
    ]

    def wrong_c(v, r):
        return BAD if r == 1 else GOOD

    render("combiner_table.png",
           "The same bandwidth saving, one of them wrong",
           ["Combiner", "Keys wrong", "Worst relative\nerror",
            "Records\nshuffled", "Verdict"],
           rows, [5.6, 4.8, 5.0, 4.4, 5.6],
           ["l", "c", "c", "c", "l"],
           [TEXT, wrong_c, wrong_c, NOTE_C, NOTE_C],
           footnote="Averaging a per-occurrence value over 4,912 "
                    "keys. A mean of means is wrong on 69% of them "
                    "and by up to 45%, while moving exactly as many "
                    "records as the correct version — the saving "
                    "never depended on being wrong.")
    assert rows[1][3] == rows[2][3], "identical traffic is the point"


if __name__ == "__main__":
    table_stage()
    table_skew()
    table_ceiling()
    table_combiner()
