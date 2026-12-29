# MapReduce — The Cost the Programming Model Hides

### You write two functions and the framework parallelises them. Neither function mentions a network, and the network is where the time goes.

![[HEADER]]

The last section asked what a model computes. This one asks what it costs to run one, and MapReduce is where that question starts — because it is the clearest case of an abstraction that makes parallelism trivial to *write* and makes its price invisible.

The model is genuinely elegant. You supply `map()`, which turns a record into key-value pairs, and `reduce()`, which turns all the values for one key into an answer. That is the whole interface. Nothing in either function mentions a machine, a disk, or a network, and the framework takes care of running them on a thousand computers.

What the framework takes care of is the **shuffle**: moving every intermediate record to whichever machine owns its key. That is the part you did not write, cannot see in your code, and will spend most of your runtime on.

This article implements MapReduce honestly, checks it against a plain sequential pass, and then measures the three things the interface does not show you. Everything comes from one ~550-line NumPy script. It runs in a few seconds.

A word on the cost model first, because everything rests on it. A reducer's **load** is the number of records it receives; the job's **makespan** is the largest load; **speedup** is total work over makespan. That ignores startup, disk, and bandwidth, and it assumes perfect overlap and free communication — it is deliberately generous to the framework. The ceilings below hold anyway, which is the point of picking a model that flatters the system.

---

## First, is it right?

None of the measurements mean anything if the implementation is wrong, so the script checks itself against an oracle: the same word count computed by a single sequential pass with no parallelism at all.

Five configurations — one split and one reducer, up to 2,000 splits and 64 reducers, with and without pre-aggregation — all return the sequential answer **exactly**. Not approximately, not up to floating point: the same dictionary.

That matters more than it sounds. Every surprising number below is a property of the data and the schedule, not a bug.

---

## The stage: skew as a dial

The corpus is synthetic, with word frequencies following a Zipf law whose exponent `s` is an input. At `s=0` every word is equally likely. Around `s=1` the distribution looks roughly like natural language. Higher, and almost everything is one word.

That makes skew an independent variable rather than a property of whichever dataset came to hand.

![[STAGE TABLE]]

At the top of that range a single key carries nearly two fifths of all the work. Real key distributions look like this. Users, URLs, product IDs, error codes — all of them have a head.

---

## The shuffle is the input, not a summary of it

Here is the first hidden cost. Without pre-aggregation, every single word occurrence crosses the network: 120,000 records in, 120,000 records shuffled. The mapper emits `(word, 1)` and the framework dutifully ships all of it.

A **combiner** — the reducer run locally on each split before anything moves — folds each key once per split first.

![[SKEW TABLE]]

At `s=1.5` the combiner cuts the shuffle to **0.0466** of its original size. And the more skewed the data, the more it saves, for a reason worth stating: a hot key is exactly the one that collapses hardest. Ten thousand copies of `(word_0, 1)` become a single `(word_0, 10000)`.

---

## The job ends when the slowest reducer does

Now the cost that actually bites. Look at the speedup columns in that table, or at the three panels in the header.

Same code. Same cluster of 16. Same 120,000 records. The only thing that changes is how evenly the keys are spread — and the parallelism falls from **15.72** to **2.50**.

![[SKEW]]

Nothing went wrong. No machine failed, no code changed. One reducer simply got the hot key and everyone else finished early and waited.

And then the combiner hands it all back: above **15.10** at every skew. That is worth being precise about, because it is not the obvious reading. Pre-aggregation does not reduce the skew *in the data* — word 0 is still 38% of occurrences. It collapses each key to one record per split, so a reducer's load stops tracking how **often** keys occur and starts tracking how **many** there are. The skew stays in the data and leaves the shuffle.

So a combiner is not a bandwidth optimisation that also helps with stragglers. On skewed data, dealing with the straggler is the larger half of what it does.

---

## The ceiling a cluster cannot raise

Which raises the obvious question: what if you cannot use one?

Plenty of reduces are not associative. A median needs every value at once. So does an exact distinct count, or a top-k by some global criterion. For those, pre-aggregation is unavailable and a key cannot be split across machines.

So let us be as generous as possible to the alternative. Give the scheduler the exact size of every key *before the job starts* — which is the thing you ran the job to find out — and let it assign keys by longest-processing-time first, which is provably within 4/3 of optimal.

![[CEILING TABLE]]

![[CEILING]]

Eight reducers: **4.12**. Two hundred and fifty-six reducers: **4.12**. The same number, to four decimals, with thirty-two times the hardware.

The reason is arithmetic rather than engineering. At this skew the hottest key is **0.2429** of all records. One key cannot be split, so some machine must process all of it, so the job cannot finish faster than that machine does — and 1/0.2429 is 4.1176. No partitioner beats it. No cluster beats it. It is a property of the data.

The practical lesson is sharper than "skew is bad". It is that **the hottest key tells you how many machines are worth buying**, and the answer is often far fewer than you have. Past about eight, every additional reducer in that figure is idle by the time the job ends.

One partitioner deserves singling out. Range partitioning — contiguous key ranges, what a sorted partitioner produces — manages **1.58** at 256 reducers. It balances the *number* of keys per worker, and it is their *frequencies* that matter.

---

## What a combiner costs in correctness

So the combiner is the hero of this article. Here is the bill.

A combiner is only safe when folding partial results gives the same answer as folding everything at once. Sums are. Averages are not: average the averages of unequal groups, and you weight each group equally regardless of size.

![[COMBINER TABLE]]

The naive version is wrong on **3,386 of 4,912 keys** — 69% of them — by up to **0.4504** in relative terms. Nothing in the job reports this. The code runs, the output is a plausible-looking number per key, and roughly seven in ten of them are wrong.

The repair is to change what the mapper emits. Instead of a mean, emit `(sum, count)`; combine by adding both; divide at the very end. That fold *is* associative, and it is exact to machine precision — while moving **exactly the same 22,096 records**.

That last detail is the one I would keep. The bandwidth saving never depended on being wrong. Both versions compress identically; one of them just happens to compute the wrong thing, and the framework has no way to tell you.

I should be honest that my first attempt at this measurement reported zero errors and I nearly believed it. The value being averaged depended only on the key, so every occurrence of a key carried the same number — and a mean of means is trivially correct in that case. The bug only appears when values vary *within* a key, which is the only situation where grouping matters at all.

---

## What it costs

![[BIG-O TABLE]]

---

## What this does and does not show

The cost model counts records and nothing else. Real jobs care about bytes, serialisation, disk spills, network topology, stragglers caused by slow machines rather than large keys, speculative execution, and failure recovery — none of which appear here. A real MapReduce has had twenty years of engineering poured into exactly those.

The corpus is synthetic, and Zipf is a convenient idealisation of real frequency distributions rather than a description of any particular one.

But the model's generosity cuts the right way. It assumes free communication and perfect overlap, and the ceiling appears anyway — because it is a statement about one key being indivisible, which no amount of engineering changes. A real system can only do worse than this bound, never better.

---

## What comes next

Part 2, **Distributed Training**, takes the same question to gradient descent. MapReduce's shuffle moves intermediate records once per job; distributed training moves the entire model, every step, between machines that must then agree on what the parameters are. The hot key becomes the synchronisation barrier, and "how many machines are worth buying" becomes a question you can answer with arithmetic again.

---

## The complete code

The full script is on GitHub — grab it and run it:

[**mapreduce.py**](https://github.com/grahamroy/algorithms-in-python/blob/main/15-large-scale-and-production/01-mapreduce/mapreduce.py)

Run it with:

```bash
pip install numpy
python mapreduce.py
```

It needs only `numpy` and runs in a few seconds.
Everything is from scratch: map, combine, partition, shuffle and
reduce; three partitioners including a longest-processing-time
scheduler that is given information no real system has; an exact
sequential oracle that every configuration is checked against; and
an associativity test that shows a combiner silently corrupting an
average. The headline insight worth pinning to the wall: **skew
alone takes sixteen machines from 15.72x speedup down to 2.50x
without a line of code changing, a combiner hands all of it back by
removing the data's skew from the shuffle rather than from the
data — and where no combiner exists, the commonest key is
0.2429 of the records and therefore bounds the job at 4.12x, which
an optimal schedule reaches with eight reducers and does not beat
with two hundred and fifty-six**.

---

*This is Part 1 of the Large-Scale & Production track in the Algorithms in Python series. The companion script `mapreduce.py` is in the [series repository](https://github.com/grahamroy/algorithms-in-python). It follows the Computer Vision track, which ran from [image classification](https://medium.com/@grahamjroy/image-classification-what-a-prior-is-worth-a00de66cfa5e) through to [spiking neural networks](https://medium.com/@grahamjroy/spiking-neural-networks-training-with-a-gradient-that-does-not-exist-16a6df68c0af). Part 2 will look at Distributed Training.*
