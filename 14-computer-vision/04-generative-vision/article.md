# Generative Vision — Storing a Distribution Is Not Reaching It

### A decoder that reproduces every image it was trained on, exactly, produces almost none of them when you ask it to invent one. Here is that gap as a number.

![[HEADER]]

Every article in this section so far handed a model an image and asked it to describe one. Part 1 asked *what is this*, Part 2 asked *what is in it and where*, Part 3 asked *what is each pixel*. Different questions, but all three share a property that made them tractable: there was a right answer, and you could check against it.

A generator has no right answer. Its output is not supposed to **match** a target — it is supposed to **belong** to a distribution. Nothing in the data says what the model should have drawn, because it was not asked to redraw anything.

So the first problem is not the model. It is the yardstick.

The standard yardsticks — FID and its relatives — compare summary statistics of two piles of images. They are useful and they are proxies. They can tell you a model is bad. They cannot tell you *which* images it never produces, and they cannot tell you whether a failure is one of capacity or of reach.

Section 13 faced the same question about language and answered it by making the language small enough to write down. The same move works here, and it is the whole reason this article has anything exact to say.

Everything below comes from one ~900-line NumPy script. No autograd, no frameworks; convolution is `im2col`, the gradients are hand-derived, and it runs in about seventeen minutes.

---

## Make the distribution finite

Shrink the canvas and the factor ranges until the set of real images is a list you can hold in memory.

![[STAGE]]

Four shapes, one radius, every legal centre: 256 images, and that is not a sample of the distribution, it **is** the distribution. Nothing else exists. Make it one shape and it is 64 images; add a second radius and it is 656.

The point is not that the distribution is small. The point is that it is finite, which turns three vague questions into exact ones:

- *Is this generated image real?* A dictionary lookup on its binarisation.
- *How close did it get?* The distance to the nearest real image.
- *What did it miss?* A set difference.

A self-test checks the one property this depends on: within each distribution every image is distinct, and the closest two sit **4.2426** apart in L2 for the smallest and **2.0000** for the largest. Any tolerance below that cannot mistake one real image for another, so "within one pixel" is unambiguous rather than approximately unambiguous.

The metric is calibrated too. Scored against itself the distribution gives exact 1.0000 and coverage 656/656; random pixels at the right density give **0.0000**. One number looks alarming until you see why: real images shifted one pixel sideways still score 0.8950 exact — because this distribution contains *every* legal centre, so a shifted shape is usually another real image. The 0.1050 that miss were shifted off the legal range entirely.

---

## The gap

Train a VAE on each distribution, then ask the same decoder two different questions.

**Reconstruction** — encode a real image, decode its posterior mean. *Can the decoder express this image at all?*

**Sampling** — draw a latent from the prior and decode. *Can it reach that image without being shown the answer?*

![[GAP TABLE]]

On the smallest distribution the decoder reproduces **0.9219** of the images exactly — all 256 pixels, no tolerance — and produces **0.0060** of them when asked to sample. A factor of **154** between being able to represent a distribution and being able to generate it.

Say that plainly: the images are in there. The model has the capacity, it has demonstrably stored them, and handed the right latent it returns them pixel for pixel. It simply cannot find them from a random one.

![[COVERAGE]]

Same sixty-four cells, same trained model, two questions. On the left, 56 of 64 come back exactly. On the right, 12 are ever produced across a thousand samples — and the holes are not a tidy pattern you could have guessed at. Not "it misses the edges", not "it misses one class". Just holes.

This is the part a proxy metric cannot reach. FID would have returned one number for the right-hand panel. It would not have told you that 52 specific images are missing, nor that the same model can reproduce all but eight of them on demand.

---

## Is the prior to blame?

There is an obvious suspect. A VAE's loss pulls its posterior toward N(0,I) and never quite gets there, so the prior may simply be looking where the decoder was never trained — the "prior hole". That is testable: fit a full-covariance Gaussian to the *encoded* training set and sample from that instead.

![[PRIOR TABLE]]

It helps. Every distance falls, and on the smallest distribution the hit rate more than doubles, from 0.0210 to 0.0500. So the aim genuinely was slightly wrong, and I would have been wrong to say otherwise.

But it reaches exactly 5% and goes no further. Correct the aim completely — sample from the true shape of the encoded data — and the samples are still almost never valid images. The prior was a real problem and not the binding one. What binds is the decoder's reach: its inability to turn a latent it has never seen into a member of the distribution.

---

## What makes a picture bigger

One thing in a generator has no counterpart in any of the previous three articles. A classifier, a detector and a segmenter all *consume* spatial resolution. A generator has to manufacture it — turn a 4×4 feature map into a 16×16 image — and there is more than one way.

**Transposed convolution** scatters each pixel into the corner of a 2×2 block and convolves. A 3×3 kernel does not tile a stride of 2 evenly, so some output pixels collect more non-zero inputs than their neighbours.

**Resize-then-convolve** repeats each pixel into a 2×2 block and convolves. Every output sees the same amount of input.

![[UPSAMPLE]]

Both decoders hold **7,089** parameters. Both have seen no data at all. The only difference is the expansion, and the transposed route puts **1058×** more energy at the checkerboard frequency — 0.086534 against 0.000082, where the real data sits at 0.002467 and a flat spectrum would give 0.003906.

The artefact is in the operator, not in anything learned. You can see it in the untrained samples above as the period-2 texture the resize decoder simply does not have.

And then it goes away. After training, both decoders produce samples whose checkerboard scores are indistinguishable and *below* the real data's, because a blurry output has little high-frequency energy of any kind. I spent a while trying to show that the artefact costs trained accuracy, got a difference on one seed, and watched it reverse under a change of width. It is not there — or at least, this stage at this budget cannot find it. What is solidly true is the narrower claim: the operator injects the artefact, and the network then has to spend capacity undoing it.

---

## What it costs

![[BIG-O TABLE]]

---

## Verification

Three self-tests, each guarding something the article leans on:

- **The distribution is enumerable.** Every image distinct; closest pair 4.2426 and 2.0000; so the "within one pixel" tolerance is unambiguous.
- **The yardsticks are calibrated.** The distribution against itself gives exact 1.0000, coverage 656/656; random pixels 0.0000. A literal checkerboard scores 1.000000, white noise 0.002044, the real data 0.002467, and a flat spectrum 0.003906 — so ~0.0039 is the floor, and the transposed decoder's 0.086534 is twenty-two times above it.
- **The gradients are right**: worst relative error **1.976e-07** for the resize decoder, **7.947e-07** for the transposed one, and **2.213e-05** for the encoder through the full objective.

That last line took four attempts and every failure was the same family of mistake. The first audit reported 5.4e-04 while the surrounding prose claimed the ReLU margin was "asserted, not hoped for" — which it was not; the code never measured it. Measuring it fixed the resize decoder but left the transposed one at only eleven times eps, because zero-stuffing fills the feature map with exact zeros and drives pre-activations toward the kink. Searching harder for margin made things *worse* — 1.96e-01 — because a bigger latent saturates the output sigmoid and both gradients collapse toward zero, so their relative difference stops meaning anything. The audit point has to satisfy two conditions at once: clear of the kink, and inside the network's working range. The script now searches for one and asserts both.

---

## What this does and does not show

The budget is doing a lot of work here and it would be dishonest not to say so. A GAN was the first thing I tried; after 4,000 steps its samples sat further from the data than the data sits from itself, which is a statement about a pure-NumPy step budget and not about GANs. The VAE results are real but they are small-model, small-data, short-training results, and a serious generative model would not produce a coverage map with 52 holes in it.

The enumerable distribution is also a deliberate retreat from everything that makes real generative vision hard. There is one object, four shapes, one or two radii, no texture, no colour, no composition, no ambiguity about what counts as a member of the distribution. Those are exactly the questions a StyleGAN or a diffusion model exists to answer.

What survives the simplification is the shape of the problem, and one measurement that larger settings cannot make. Representation and generation are different capabilities; the distance between them here is a factor of 154; the failure is one of reach rather than aim; and the specific images a model never produces are knowable only if you can write the distribution down. Every proxy metric in this field exists because usually you cannot.

---

## What comes next

Part 5, **Spiking Neural Networks**, closes the section by changing what a neuron is. Everything in Parts 1 to 4 passed real numbers forward and differentiated them backward. A spiking neuron emits a discrete event at a point in time, which breaks differentiation outright — and the interesting question is what has to be given up, or faked, to train one at all.

---

## The complete code

The full script is on GitHub — grab it and run it:

[**genvis.py**](https://github.com/grahamroy/algorithms-in-python/blob/main/14-computer-vision/04-generative-vision/genvis.py)

Run it with:

```bash
pip install numpy
python genvis.py
```

It needs only `numpy` and runs in about seventeen minutes.
Everything is from scratch: an enumerable image distribution with an
exact membership oracle, im2col convolution, max-pooling, both
upsampling operators and their adjoints, a reparameterised VAE with
hand-derived gradients, and a full-covariance Gaussian fitted to the
aggregate posterior — audited at startup against central differences
at a point proved clear of the ReLU kink and inside the sigmoid's
working range. The headline insight worth pinning to the wall: **a
decoder that returns 56 of its 64 training images exactly, pixel for
pixel, produces only 12 of them across a thousand samples and lands
on a valid image 0.0060 of the time — so it has stored the
distribution and cannot reach it, a factor of 154 between capacity
and generation; and you can only know that, or name the 52 images it
never draws, because the distribution was small enough to write
down**.

---

*This is Part 4 of the Computer Vision track in the Algorithms in Python series. The companion script `genvis.py` is in the [series repository](https://github.com/grahamroy/algorithms-in-python). It inverts the question asked by [image classification](https://medium.com/@grahamjroy/image-classification-what-a-prior-is-worth-a00de66cfa5e), [object detection](https://medium.com/@grahamjroy/object-detection-where-the-targets-come-from-78b28605ffcb) and [semantic segmentation](https://medium.com/@grahamjroy/semantic-segmentation-the-bill-for-throwing-away-position-fb558b620fee), which all described an image they were given. Part 5 will look at Spiking Neural Networks.*
