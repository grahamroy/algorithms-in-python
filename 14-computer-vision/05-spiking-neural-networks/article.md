# Spiking Neural Networks — Training With a Gradient That Does Not Exist

### The derivative of a spike is zero everywhere. So the field computes one function forward, differentiates a different one backward, and it works. Here is how well, and in what sense.

![[HEADER]]

The four previous articles in this section changed what we asked of a network. Part 1 asked what an image contains, Part 2 what is in it and where, Part 3 what every pixel is, Part 4 to invent one. Through all of it one thing never moved: a neuron took real numbers in, put a real number out, and that number could be differentiated.

A spiking neuron does not do that. It accumulates charge, and when its membrane potential crosses a threshold it emits an event — a spike — and resets. The output is not a magnitude. It is a yes or a no, at a moment in time.

That single change breaks backpropagation outright, and not in the way things usually break. A spike is a step function of the potential. The derivative of a step function is **zero** everywhere it exists, and undefined at the one point where anything interesting happens. So the gradient is not noisy, or badly scaled, or vanishing in the usual sense. It is zero, and a network trained on it cannot move.

Everything below comes from one ~600-line NumPy script. No autograd, no frameworks; the leaky integrate-and-fire dynamics and the backpropagation through time are hand-derived, and it runs in about ninety seconds.

---

## The gradient really is zero

This is worth demonstrating rather than asserting, because "the gradient vanishes" usually means something softer than it does here.

Two identical networks. Same initialisation, same data, same Adam, same 1,500 steps. One is handed the surrogate gradient; the other is handed the true derivative of its own spike function.

![[TRUEGRAD TABLE]]

The true-gradient network's accuracy is **identical before and after, to four decimals**, because the largest change to any weight in the entire network over 1,500 optimiser steps was **0.000e+00**. Not small. Zero. Adam with a zero gradient has a zero numerator, and the network ends exactly where it was initialised.

That is the problem the whole field is built around, and it is not a subtle one.

---

## So the field fabricates one

The answer, universally, is the **surrogate gradient**: run the step function forward exactly as before, and in the backward pass substitute the derivative of some other, smooth function. The one used here is the fast sigmoid,

```python
def surrogate_grad(v, k=5.0):
    return 1.0 / (1.0 + k * np.abs(v)) ** 2
```

with `v` the distance from threshold and `k` controlling how far from threshold a neuron still passes gradient. The right-hand panel of the header shows the situation: a black step that the network computes, a flat red line at zero that is its actual derivative, and green curves that are the derivative of something else entirely.

Nothing in the forward pass corresponds to those green curves. This is not an approximation in the usual sense, because there is no quantity being approximated. It is a substitution, chosen because it works.

Which raises the only question worth asking: **in what sense does it work?**

That question is answerable here, and the reason is worth stating plainly. The true loss cannot be *differentiated*, but it can perfectly well be *evaluated* — run the network with hard spikes and read the number off. Everything below exploits that asymmetry.

---

## Does the fabrication point downhill?

Take a surrogate step. Evaluate the real, discrete loss before and after. Count.

![[WIDTH TABLE]]

A direction that cannot be a descent direction, because the function has no derivative to descend, nevertheless reduces the true loss on **86% to 95%** of steps. The lie is a good lie.

But look at the two middle columns together, because they disagree.

![[WIDTH]]

The width that descends most reliably is the width that learns **worst**. At k=20 the surrogate reduces the true loss on 0.9480 of steps and finishes at 0.6033. At k=5 it descends on only 0.8610 — nearly nine points fewer — and finishes at **0.6480**, a gap of +0.0447 against a seed spread of 0.0233.

The mechanism is visible in the header's right-hand panel. A large k is a narrow spike of gradient: only neurons sitting almost exactly at threshold receive anything at all. That is a cautious step, and it reliably helps, and it is small. A smaller k reaches neurons further from threshold, which is a bolder claim about what would happen if they flipped — wrong more often, and worth more when right.

Reliably going downhill on a piecewise-constant loss is not the same thing as learning.

---

## Is it a derivative at all?

Here is the measurement I think is the most interesting thing in this article, and it falls straight out of being able to evaluate a function you cannot differentiate.

A derivative makes a specific promise: it predicts how much a function changes when you move a little. So test that promise directly. Pick a random direction in parameter space, ask the surrogate what it predicts the loss will do, then go and measure what the loss actually does.

![[LOCALITY TABLE]]

![[LOCALITY]]

At a coarse probe the surrogate is genuinely informative: correlation **+0.5396**, and it gets the sign right about two times in three. Shrink the probe and that evaporates. By ε=0.010 the correlation is **+0.0810** — indistinguishable from nothing — and sign agreement has fallen to 0.5175 against a chance value of 0.5000.

The obvious objection is that the loss is simply flat at small scales, so there is nothing to predict. It is not. The last column says every probe at every scale moved the loss. The landscape is changing; the surrogate just has nothing to say about how.

So the honest description is this. **A surrogate gradient is not an approximation to a derivative that does not exist.** It is a direction that happens to be useful at the distance an optimiser actually travels, and it stops meaning anything as you zoom in. It behaves less like a derivative and more like a secant — a statement about a finite step, dressed in the notation of an infinitesimal one.

That also explains the width result. Tuning k is not tuning an approximation toward some true value. It is choosing the scale at which the direction is informative, and matching it to the scale at which you intend to move.

---

## What the spike buys

None of this would be worth the trouble if spiking networks were merely a harder way to do what a dense layer already does. The argument for them is physical: a neuron that does not fire sends nothing, and nothing is free to transmit.

![[COST TABLE]]

Roughly **73%** of all (neuron, timestep) slots stay silent. On conventional hardware those zeros still cost a multiply; on event-driven hardware they are messages never sent, which is the entire case for building such a machine.

The other column is a flat negative. Running for forty timesteps instead of five costs eight times the compute and yields **0.6647** against **0.6800** — slightly *worse*. The rate code saturates almost immediately; the extra timesteps add spikes without adding information. Whatever this network is doing, it is not integrating evidence over time, and a longer window gives it nothing to integrate.

---

## What it costs

![[BIG-O TABLE]]

---

## Verification

There is an obvious problem with auditing this script: the usual gradient check compares the backward pass against central differences of the forward pass, and here that comparison is meaningless by construction. The true gradient is zero, so a correct implementation and a broken one would agree perfectly.

So the audit tests the part that *can* be tested. Run the same backpropagation-through-time code with a genuinely smooth spike in the forward pass and its exact derivative in the backward pass, and central differences apply normally. That checks the membrane recursion, the subtractive reset, and the gradient flowing backward across timesteps — everything except the substitution itself. Worst relative error over 36 sampled gradients: **8.315e-07**.

The remaining self-tests confirm the task is Part 1's unchanged, and assert the zero gradient directly rather than taking it on faith.

This is the third time in this section the same trick has been needed. Part 3 audited its skip connections with linear activations because the ReLU kink corrupted the difference; Part 4 audited its decoder with a smooth forward because the sampling question was the unknown; here a smooth spike isolates the chain rule from the fabrication. When the obvious check is unavailable, replace the awkward component with a well-behaved one and verify everything around it.

---

## What this does and does not show

The network is small and dense, the task is Part 1's six shapes, and the input is injected as a constant current rather than encoded as spike trains. Real neuromorphic work cares enormously about input coding, about temporal structure in the data, and about hardware that this script's measurements say nothing about.

The timestep result in particular should be read narrowly. Extra timesteps buy nothing **here** because the input is constant and there is no temporal structure to accumulate — which is a property of this stage, not a finding about spiking networks. A task with information spread over time would be the fair test, and this is not one.

What does survive is the thing the stage was built to expose. The gradient is exactly zero; the substitute carries no local information; it nevertheless works, at one scale, for reasons that are about the size of your steps rather than the shape of the function.

---

## What comes next

That closes the Computer Vision track. Across five articles the same stage — six shapes on a small grid — had one assumption removed at a time: that there is one object, that the target exists, that a label is one per image, that there is a right answer at all, and finally that a neuron is differentiable. Each removal broke something specific, and in each case what broke was more interesting than what worked.

Section 15 moves from what a model computes to what it costs to run one: **MapReduce** first, and then distributed training, where the constraint stops being the mathematics and starts being the machines.

---

## The complete code

The full script is on GitHub — grab it and run it:

[**spiking.py**](https://github.com/grahamroy/algorithms-in-python/blob/main/14-computer-vision/05-spiking-neural-networks/spiking.py)

Run it with:

```bash
pip install numpy
python spiking.py
```

It needs only `numpy` and runs in about ninety seconds.
Everything is from scratch: leaky integrate-and-fire neurons with a
subtractive reset, backpropagation through time by hand, four
surrogate widths, and a direct probe of the true discrete loss that
the network's own gradient cannot see — audited at startup
against a smooth stand-in, because the usual gradient check is
vacuous when the true gradient is zero. The headline insight worth
pinning to the wall: **a network trained on the true derivative of
its own spikes does not move a single weight in 1,500 steps, while
the same network trained on a fabricated derivative reaches 0.6847;
and that fabrication is not an approximation to anything, because
its agreement with the real change in the loss falls from +0.5396 to
+0.0810 as the probe shrinks — it is a statement about a finite
step wearing the notation of an infinitesimal one**.

---

*This is Part 5 of the Computer Vision track in the Algorithms in Python series, and the last of it. The companion script `spiking.py` is in the [series repository](https://github.com/grahamroy/algorithms-in-python). It runs the task from [image classification](https://medium.com/@grahamjroy/image-classification-what-a-prior-is-worth-a00de66cfa5e) on a different kind of neuron, and completes a section that also covered [object detection](https://medium.com/@grahamjroy/object-detection-where-the-targets-come-from-78b28605ffcb), [semantic segmentation](https://medium.com/@grahamjroy/semantic-segmentation-the-bill-for-throwing-away-position-fb558b620fee) and [generative vision](https://medium.com/@grahamjroy/generative-vision-storing-a-distribution-is-not-reaching-it-d7e542c1b2fd). Section 15 begins with MapReduce.*
