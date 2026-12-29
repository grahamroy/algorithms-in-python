"""MapReduce: the cost the programming model hides.

Section 14 asked what a model computes.  This section asks what it
costs to run one, and MapReduce is where that question starts,
because it is the clearest case of an abstraction that makes
parallelism easy to WRITE and makes its price invisible.

You supply two functions.  map() turns a record into key-value
pairs; reduce() turns all the values for one key into an answer.
Neither mentions a network, a machine, or a disk.  The framework
handles the rest -- and "the rest" is a shuffle that moves every
intermediate record across the cluster, which is where the time
actually goes.

So this script implements the thing honestly, checks it against a
plain sequential pass, and then measures the three costs the model
does not show you:

  * how many records cross the network, and what pre-aggregation
    does to that number;
  * what happens to a job when one key is far commoner than the
    rest, which is the normal case rather than the pathological
    one;
  * what a combiner costs in CORRECTNESS when the reduce it is
    folded into is not associative.

The headline is a bound rather than a benchmark.  When a reduce
needs all of a key's values at once, the commonest key sets a floor
on the makespan that no partitioner and no number of machines can
get under -- and this script measures that floor exactly, then
shows an optimal scheduler failing to beat it with 256 reducers.

A note on the cost model, since everything depends on it.  A
reducer's load is the number of records it receives; the job's
makespan is the largest load; speedup is total work over makespan.
That ignores constant factors, startup, disk and bandwidth, and it
is deliberately generous to the framework: it assumes perfect
overlap and free communication.  The ceilings below hold anyway,
which is the point of choosing a model that flatters the system.

Dependencies: numpy.  Runs in a few seconds.
"""

import sys
import time
from collections import defaultdict, Counter, OrderedDict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

SEPARATOR = "=" * 72


def banner(title):
    print()
    print(SEPARATOR)
    print(title)
    print(SEPARATOR)
    print()


def fmt_pm(v):
    v = np.asarray(v, float)
    return "%.4f +-%.4f" % (v.mean(), v.std())


# -----------------------------------------------------------------------
# The stage: a corpus with a dial for skew.
#
# Word w gets probability proportional to 1/(w+1)^s.  s=0 is uniform,
# s near 1 is roughly natural language, and larger s concentrates
# everything onto a handful of keys.  Making skew an input rather
# than a property of whichever dataset was handy is what turns every
# claim below into a measurement.
# -----------------------------------------------------------------------

VOCAB = 5000
N_DOCS = 2000
DOC_LEN = 60


def make_corpus(n_docs, doc_len, zipf_s, seed):
    rng = np.random.default_rng(seed)
    p = np.arange(1, VOCAB + 1, dtype=float) ** (-zipf_s)
    p /= p.sum()
    return rng.choice(VOCAB, size=(n_docs, doc_len), p=p)


def make_values(docs, seed):
    """One value per OCCURRENCE, varying within a key.

    Response time per request, price per transaction: the key says
    which thing, the value says what happened that time.  Values
    that vary within a key are what make grouping matter, and the
    first version of the combiner test got this wrong -- it used a
    value fixed per key, where a mean of means is trivially right.
    """
    rng = np.random.default_rng(seed)
    return rng.gamma(2.0, 2.0, size=docs.shape)


def sequential_counts(docs):
    """The oracle: the answer, computed with no parallelism at all."""
    c = Counter()
    for doc in docs:
        c.update(doc.tolist())
    return dict(c)


# -----------------------------------------------------------------------
# The framework.
# -----------------------------------------------------------------------

def wordcount_map(doc):
    for w in doc.tolist():
        yield (w, 1)


def sum_reduce(key, values):
    return sum(values)


def hash_partition(k, R):
    return hash(k) % R


def run(docs, n_splits, n_reducers, mapper=wordcount_map,
        reducer=sum_reduce, combiner=None, partition=hash_partition):
    """Map, optionally combine, shuffle, reduce.

    Returns the answer plus the accounting the programming model
    hides: records crossing the network, and the load handed to
    each reducer.
    """
    splits = np.array_split(docs, n_splits)
    buckets = [defaultdict(list) for _ in range(n_reducers)]
    shuffled = 0
    for split in splits:
        pairs = []
        for doc in split:
            pairs.extend(mapper(doc))
        if combiner is not None:
            local = defaultdict(list)
            for k, v in pairs:
                local[k].append(v)
            pairs = [(k, combiner(k, vs)) for k, vs in local.items()]
        for k, v in pairs:
            buckets[partition(k, n_reducers)][k].append(v)
            shuffled += 1
    out, loads = {}, []
    for b in buckets:
        loads.append(sum(len(vs) for vs in b.values()))
        for k, vs in b.items():
            out[k] = reducer(k, vs)
    return out, dict(shuffled=shuffled, loads=np.array(loads, float))


def speedup(loads):
    """Total work over the slowest reducer: the job ends when it
    does."""
    return float(loads.sum() / loads.max())


# -----------------------------------------------------------------------
# Partitioners, for when a combiner is not available.
# -----------------------------------------------------------------------

def loads_hash(counts, R):
    L = np.zeros(R)
    for k, c in counts.items():
        L[hash(k) % R] += c
    return L


def loads_range(counts, R):
    """Contiguous key ranges, as a sorted partitioner produces."""
    keys = sorted(counts)
    L = np.zeros(R)
    per = int(np.ceil(len(keys) / R))
    for i, k in enumerate(keys):
        L[min(i // per, R - 1)] += counts[k]
    return L


def loads_lpt(counts, R):
    """Longest processing time first.

    Deliberately unfair to reality: it needs every key's exact size
    before the job starts, which is the thing you ran the job to
    find out.  It stands in for 'the best any partitioner could
    possibly do'.
    """
    L = np.zeros(R)
    for k, c in sorted(counts.items(), key=lambda kv: -kv[1]):
        L[int(np.argmin(L))] += c
    return L


# -----------------------------------------------------------------------
# Averaging, where a combiner stops being safe.
# -----------------------------------------------------------------------

def true_means(docs, vals):
    s, n = defaultdict(float), defaultdict(int)
    for d, v in zip(docs, vals):
        for w, x in zip(d.tolist(), v.tolist()):
            s[w] += x
            n[w] += 1
    return {k: s[k] / n[k] for k in s}


def run_mean(docs, vals, n_splits, n_reducers, naive_combiner):
    idx = np.array_split(np.arange(len(docs)), n_splits)
    buckets = [defaultdict(list) for _ in range(n_reducers)]
    shuffled = 0
    for part in idx:
        pairs = []
        for i in part:
            for w, x in zip(docs[i].tolist(), vals[i].tolist()):
                pairs.append((w, x))
        if naive_combiner:
            local = defaultdict(list)
            for k, v in pairs:
                local[k].append(v)
            # WRONG: a mean of means forgets how many each came from
            pairs = [(k, float(np.mean(vs)))
                     for k, vs in local.items()]
        for k, v in pairs:
            buckets[hash(k) % n_reducers][k].append(v)
            shuffled += 1
    out = {}
    for b in buckets:
        for k, vs in b.items():
            out[k] = float(np.mean(vs))
    return out, shuffled


def run_mean_fixed(docs, vals, n_splits, n_reducers):
    """The repair: emit (sum, count), which IS associative."""
    idx = np.array_split(np.arange(len(docs)), n_splits)
    buckets = [defaultdict(list) for _ in range(n_reducers)]
    shuffled = 0
    for part in idx:
        local = defaultdict(lambda: [0.0, 0])
        for i in part:
            for w, x in zip(docs[i].tolist(), vals[i].tolist()):
                local[w][0] += x
                local[w][1] += 1
        for k, (s, n) in local.items():
            buckets[hash(k) % n_reducers][k].append((s, n))
            shuffled += 1
    out = {}
    for b in buckets:
        for k, parts in b.items():
            out[k] = (sum(p[0] for p in parts)
                      / sum(p[1] for p in parts))
    return out, shuffled


def compare(got, truth):
    keys = sorted(truth)
    err = np.array([abs(got[k] - truth[k]) for k in keys])
    rel = np.array([abs(got[k] - truth[k]) / abs(truth[k])
                    for k in keys])
    return dict(wrong=int((err > 1e-9).sum()), n=len(keys),
                worst=float(err.max()), rel=float(rel.max()),
                relmean=float(rel.mean()))


# =======================================================================
# Self-tests.
# =======================================================================

def selftest_framework():
    banner("SELF-TEST 1: the framework computes the right answer")
    docs = make_corpus(N_DOCS, DOC_LEN, 1.0, seed=0)
    truth = sequential_counts(docs)
    print("corpus %d docs x %d words, vocabulary %d, %d distinct "
          "words seen" % (N_DOCS, DOC_LEN, VOCAB, len(truth)))
    print("total occurrences %d" % sum(truth.values()))
    print()
    for splits, R, comb in ((1, 1, None), (8, 4, None),
                            (8, 4, sum_reduce), (37, 13, sum_reduce),
                            (N_DOCS, 64, sum_reduce)):
        got, _ = run(docs, splits, R, combiner=comb)
        ok = got == truth
        print("  %4d splits, %3d reducers, combiner %-5s -> %s"
              % (splits, R, bool(comb), "exact" if ok else "WRONG"))
        assert ok, "the framework disagrees with the oracle"
    print()
    print("Every configuration returns the sequential answer exactly,")
    print("so nothing below is measuring a broken implementation.")


def selftest_stage():
    banner("SELF-TEST 2: skew is a dial, and it is turned")
    print("  s      distinct keys   hottest key share   top-10 share")
    prev = -1.0
    for s in ZIPF_SWEEP:
        d = make_corpus(N_DOCS, DOC_LEN, s, seed=0)
        c = sequential_counts(d)
        tot = float(sum(c.values()))
        top = sorted(c.values(), reverse=True)
        share = top[0] / tot
        print("  %.2f   %13d   %17.4f   %12.4f"
              % (s, len(c), share, sum(top[:10]) / tot))
        assert share > prev, "skew must increase with s"
        prev = share
    print()
    print("At the top of that range a single key carries most of the")
    print("work, which is what makes the rest of the article a")
    print("statement about data rather than about frameworks.")


def selftest_schedulers():
    banner("SELF-TEST 3: the partitioners behave as claimed")
    d = make_corpus(N_DOCS, DOC_LEN, 1.25, seed=0)
    c = sequential_counts(d)
    tot = float(sum(c.values()))
    bound = tot / max(c.values())
    print("hot-key bound at s=1.25: %.4f" % bound)
    print()
    for R in (8, 16, 32):
        h = speedup(loads_hash(c, R))
        r = speedup(loads_range(c, R))
        l = speedup(loads_lpt(c, R))
        print("  R=%-3d  hash %.4f   range %.4f   LPT %.4f"
              % (R, h, r, l))
        assert l >= h - 1e-9, "LPT should not lose to hashing"
        assert l <= bound + 1e-9, "nothing may beat the hot-key bound"
        assert l <= R + 1e-9, "nothing may beat the machine count"
    print()
    print("LPT never loses to hashing, and never beats either the")
    print("hot-key bound or the number of machines.  Those two are")
    print("the only ceilings in play.")


# =======================================================================
# Measurements.
# =======================================================================

def measure_shuffle():
    banner("MEASUREMENT 1: what the model does not show you")
    print("map() and reduce() mention no network.  Count what crosses")
    print("one.")
    print()
    print("  s      records in   shuffled, plain   with a combiner"
          "   ratio")
    rows = OrderedDict()
    for s in ZIPF_SWEEP:
        d = make_corpus(N_DOCS, DOC_LEN, s, seed=0)
        _, a = run(d, 8, 16, combiner=None)
        _, b = run(d, 8, 16, combiner=sum_reduce)
        rows[s] = (a["shuffled"], b["shuffled"])
        print("  %.2f   %10d   %15d   %15d   %.4f"
              % (s, N_DOCS * DOC_LEN, a["shuffled"], b["shuffled"],
                 b["shuffled"] / a["shuffled"]))
    print()
    print("Without pre-aggregation every single word occurrence is")
    print("sent across the cluster -- the shuffle is the input, not a")
    print("summary of it.  A combiner folds each key once per split")
    print("before anything moves, and the more skewed the data the")
    print("more it saves, because a hot key collapses hardest.")
    return rows


def measure_straggler():
    banner("MEASUREMENT 2: the job ends when the slowest reducer does")
    print("16 reducers.  Load is the number of records a reducer")
    print("receives; the makespan is the largest load.")
    print()
    print("  s      max load   mean load   max/mean   speedup of 16")
    rows = OrderedDict()
    for s in ZIPF_SWEEP:
        d = make_corpus(N_DOCS, DOC_LEN, s, seed=0)
        _, a = run(d, 8, 16, combiner=None)
        L = a["loads"]
        rows[s] = speedup(L)
        print("  %.2f   %8d   %9.1f   %8.2f   %13.2f"
              % (s, int(L.max()), L.mean(), L.max() / L.mean(),
                 rows[s]))
    print()
    print("Same code, same cluster, same number of records.  The only")
    print("thing that changed is how unevenly the keys are")
    print("distributed, and the parallelism fell from %.2f to %.2f."
          % (list(rows.values())[0], list(rows.values())[-1]))
    return rows


def measure_combiner_rescue():
    banner("MEASUREMENT 3: a combiner is not only a bandwidth trick")
    print("The same corpora, the same 16 reducers, with the combiner")
    print("turned on.")
    print()
    print("  s      speedup, plain   speedup, combined   max/mean")
    rows = OrderedDict()
    for s in ZIPF_SWEEP:
        d = make_corpus(N_DOCS, DOC_LEN, s, seed=0)
        _, a = run(d, 8, 16, combiner=None)
        _, b = run(d, 8, 16, combiner=sum_reduce)
        rows[s] = (speedup(a["loads"]), speedup(b["loads"]))
        print("  %.2f   %14.2f   %17.2f   %8.2f"
              % (s, rows[s][0], rows[s][1],
                 b["loads"].max() / b["loads"].mean()))
    print()
    print("Pre-aggregation collapses every key to one record per")
    print("split, so a reducer's load stops tracking how OFTEN keys")
    print("occur and starts tracking how MANY there are -- which is")
    print("nearly uniform.  The combiner does not reduce the skew in")
    print("the data; it removes the data's skew from the shuffle.")
    return rows


def measure_bound():
    banner("MEASUREMENT 4: the ceiling a cluster cannot raise")
    print("When a reduce needs all of a key's values at once -- a")
    print("median, an exact distinct count -- no combiner exists and")
    print("a key cannot be split.  So give the scheduler everything:")
    print("exact key sizes in advance, and longest-processing-time")
    print("assignment.  No real system has either.")
    print()
    d = make_corpus(N_DOCS, DOC_LEN, SKEW_HOT, seed=0)
    c = sequential_counts(d)
    tot = float(sum(c.values()))
    bound = tot / max(c.values())
    print("at s=%.2f the hottest key is %.4f of all records,"
          % (SKEW_HOT, max(c.values()) / tot))
    print("so no schedule can beat a speedup of %.4f." % bound)
    print()
    print("  reducers   hash    range     LPT    LPT / bound")
    rows = OrderedDict()
    for R in REDUCER_SWEEP:
        h = speedup(loads_hash(c, R))
        r = speedup(loads_range(c, R))
        l = speedup(loads_lpt(c, R))
        rows[R] = (h, r, l)
        print("  %8d   %5.2f   %6.2f   %5.2f   %12.4f"
              % (R, h, r, l, l / bound))
    big = rows[REDUCER_SWEEP[-1]][2]
    small = rows[REDUCER_SWEEP[0]][2]
    print()
    if abs(big - small) < 1e-6:
        print("%d reducers and %d reducers give the SAME speedup, to"
              % (REDUCER_SWEEP[0], REDUCER_SWEEP[-1]))
        print("four decimals, under an optimal schedule.  Every")
        print("machine after the first few has nothing to do that")
        print("would shorten the job.")
    else:
        print("The optimal schedule still improves with more")
        print("machines here, so the bound is not yet binding.")
    print()
    print("Range partitioning is the one to avoid: contiguous key")
    print("ranges balance the NUMBER of keys, and it is their")
    print("frequencies that matter.")
    return rows, bound


def measure_combiner_cost():
    banner("MEASUREMENT 5: what the combiner costs in correctness")
    print("A combiner is only safe when folding partial results")
    print("agrees with folding everything at once.  Sums do.")
    print("Averages do not: average the averages of unequal groups")
    print("and the answer is wrong.")
    print()
    docs = make_corpus(N_DOCS, DOC_LEN, 1.0, seed=0)
    vals = make_values(docs, seed=1)
    truth = true_means(docs, vals)
    plain, sh_plain = run_mean(docs, vals, 8, 16, False)
    p = compare(plain, truth)
    print("  no combiner        wrong %4d of %d   records %6d"
          % (p["wrong"], p["n"], sh_plain))
    naive, sh_naive = run_mean(docs, vals, 8, 16, True)
    nv = compare(naive, truth)
    print("  mean-of-means      wrong %4d of %d   records %6d"
          % (nv["wrong"], nv["n"], sh_naive))
    fixed, sh_fixed = run_mean_fixed(docs, vals, 8, 16)
    fx = compare(fixed, truth)
    print("  emit (sum, count)  wrong %4d of %d   records %6d"
          % (fx["wrong"], fx["n"], sh_fixed))
    assert p["wrong"] == 0 and fx["wrong"] == 0
    print()
    print("The naive combiner is wrong on %.4f of keys, by up to"
          % (nv["wrong"] / nv["n"]))
    print("%.4f in relative terms, and %.4f on average."
          % (nv["rel"], nv["relmean"]))
    print("The repair emits (sum, count) rather than a mean, which")
    print("makes the fold associative again.  It is exact, and it")
    print("moves EXACTLY the same %d records: the bandwidth saving"
          % sh_fixed)
    print("never depended on being wrong.")
    print()
    print("  splits   keys wrong   worst relative error")
    for ns in SPLIT_SWEEP:
        g, _ = run_mean(docs, vals, ns, 16, True)
        c = compare(g, truth)
        print("  %6d   %10d   %.4f" % (ns, c["wrong"], c["rel"]))
    print()
    print("At one split there is one group, so a mean of means is")
    print("trivially right.  Past that the error does not go away")
    print("with scale -- and nothing in the job reports it.")
    return nv, fx, sh_plain, sh_fixed


# =======================================================================
# Configuration, frozen.
# =======================================================================

ZIPF_SWEEP = (0.0, 0.5, 1.0, 1.25, 1.5)
REDUCER_SWEEP = (8, 16, 32, 64, 128, 256)
SPLIT_SWEEP = (1, 2, 4, 8, 16, 32)
SKEW_HOT = 1.25


def main():
    t0 = time.time()
    banner("MAPREDUCE: THE COST THE PROGRAMMING MODEL HIDES")
    print("corpus %d documents x %d words, vocabulary %d"
          % (N_DOCS, DOC_LEN, VOCAB))
    print("cost model: a reducer's load is the records it receives;")
    print("            makespan is the largest load; speedup is")
    print("            total work over makespan.")

    selftest_framework()
    selftest_stage()
    selftest_schedulers()

    measure_shuffle()
    measure_straggler()
    measure_combiner_rescue()
    measure_bound()
    measure_combiner_cost()

    banner("DONE")
    print("total runtime %.1f minutes" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
