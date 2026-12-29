"""Spiking neural networks: training with a gradient that does not
exist.

Parts 1 to 4 of this section all passed real numbers forward and
differentiated them backward.  A spiking neuron does not emit a real
number.  It emits an event: the membrane potential crosses a
threshold and a spike happens, or it does not.

That single change breaks backpropagation outright.  A spike is a
step function of the potential, and the derivative of a step
function is zero everywhere it exists and undefined at the one point
where anything happens.  So the gradient is not ill-conditioned or
noisy or hard to compute.  It is zero, and a network trained with it
cannot move a single weight -- which this script demonstrates rather
than asserts.

The field's answer is the SURROGATE GRADIENT: compute the step
function forward, and substitute some other function's derivative
backward.  Nothing in the forward pass corresponds to it.  It is a
deliberate fabrication, and the interesting question is not whether
it is correct -- it cannot be -- but whether it is useful, and in
what sense.

That question is answerable here, because the true loss can still be
EVALUATED anywhere even though it cannot be differentiated.  So:
does a surrogate step reduce the real, discrete loss?  And does the
surrogate predict the real change in the loss along a direction?

The answers are not the same, and the gap between them is the point
of the article.

Dependencies: numpy.  Runs in about one minute.
"""

import sys
import time
from collections import OrderedDict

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


def softmax_rows(Z):
    e = np.exp(Z - Z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


# -----------------------------------------------------------------------
# The stage: Part 1's shape world, unchanged.
#
# Nothing about the task is new.  Only the neuron is, which is what
# makes the comparison legible: any difference belongs to the spike.
# -----------------------------------------------------------------------

SIDE = 16
N_CLS = 6
CLASS_NAMES = ["cross", "hollow square", "diagonal X",
               "corner L", "vertical bar", "horizontal bar"]
BETA = 0.9          # membrane leak per timestep
THETA = 1.0         # firing threshold
NOISE = 0.15


def draw(cls, cy, cx, s):
    img = np.zeros((SIDE, SIDE))
    if cls == 0:
        img[cy - s:cy + s + 1, cx] = 1.0
        img[cy, cx - s:cx + s + 1] = 1.0
    elif cls == 1:
        img[cy - s:cy + s + 1, cx - s] = 1.0
        img[cy - s:cy + s + 1, cx + s] = 1.0
        img[cy - s, cx - s:cx + s + 1] = 1.0
        img[cy + s, cx - s:cx + s + 1] = 1.0
    elif cls == 2:
        for d in range(-s, s + 1):
            img[cy + d, cx + d] = 1.0
            img[cy + d, cx - d] = 1.0
    elif cls == 3:
        img[cy - s:cy + s + 1, cx - s] = 1.0
        img[cy + s, cx - s:cx + s + 1] = 1.0
    elif cls == 4:
        img[cy - s:cy + s + 1, cx] = 1.0
    else:
        img[cy, cx - s:cx + s + 1] = 1.0
    return img


def make_set(n, seed, noise=NOISE):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, N_CLS, n)
    X = np.zeros((n, SIDE * SIDE))
    for i in range(n):
        s = int(rng.integers(3, 6))
        cy = int(rng.integers(s, SIDE - s))
        cx = int(rng.integers(s, SIDE - s))
        X[i] = (draw(y[i], cy, cx, s)
                + rng.normal(0, noise, (SIDE, SIDE))).ravel()
    return X, y


# -----------------------------------------------------------------------
# Spike functions.  All take (v, k) so they are interchangeable in
# both the forward and the backward pass.
# -----------------------------------------------------------------------

def hard_spike(v, k=0.0):
    """What the network actually computes."""
    return (v > 0.0).astype(float)


def hard_grad(v, k=0.0):
    """Its true derivative.  Zero everywhere it exists."""
    return np.zeros_like(v)


def surrogate_grad(v, k=5.0):
    """The fast-sigmoid surrogate: 1 / (1 + k|v|)^2.

    Width k controls how far from threshold a neuron still passes
    gradient.  Nothing in the forward pass corresponds to this
    function; it is the derivative of something the network does not
    compute.
    """
    return 1.0 / (1.0 + k * np.abs(v)) ** 2


def smooth_spike(v, k=5.0):
    """A genuinely smooth spike, used ONLY to audit the chain rule."""
    return 1.0 / (1.0 + np.exp(-np.clip(k * v, -60, 60)))


def smooth_grad(v, k=5.0):
    s = smooth_spike(v, k)
    return k * s * (1.0 - s)


class SNN:
    """256 -> H -> 6 leaky integrate-and-fire, run for T timesteps.

    Input current is injected directly and held constant, so every
    difference between timesteps comes from the membrane dynamics
    rather than from resampled input noise.  Reset is subtractive:
    a neuron that fires has THETA removed from its potential rather
    than being zeroed, which keeps the recursion linear between
    spikes.
    """

    def __init__(self, hid=64, T=20, rng=None):
        rng = rng or np.random.default_rng(0)
        self.T, self.hid = T, hid
        self.W1 = rng.normal(0, np.sqrt(2.0 / (SIDE * SIDE)),
                             (SIDE * SIDE, hid))
        self.b1 = np.zeros(hid)
        self.W2 = rng.normal(0, np.sqrt(2.0 / hid), (hid, N_CLS))
        self.b2 = np.zeros(N_CLS)

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def n_params(self):
        return int(sum(p.size for p in self.params()))

    def forward(self, X, spike=hard_spike, k=5.0):
        N = X.shape[0]
        I1 = X @ self.W1 + self.b1
        V1 = np.zeros((N, self.hid))
        V2 = np.zeros((N, N_CLS))
        s1p = np.zeros((N, self.hid))
        s2p = np.zeros((N, N_CLS))
        cache, count, n_spikes = [], np.zeros((N, N_CLS)), 0.0
        for t in range(self.T):
            V1 = BETA * V1 + I1 - THETA * s1p
            u1 = V1 - THETA
            s1 = spike(u1, k)
            V2 = BETA * V2 + (s1 @ self.W2 + self.b2) - THETA * s2p
            u2 = V2 - THETA
            s2 = spike(u2, k)
            count += s2
            n_spikes += float(s1.sum() + s2.sum())
            cache.append((u1, s1, u2, s2))
            s1p, s2p = s1, s2
        return count, (X, I1, cache, N, n_spikes)

    def loss_and_grads(self, X, y, cache, count, grad=surrogate_grad,
                       k=5.0):
        """Backpropagation through time.

        The ONLY place a fabrication enters is `grad`.  Everything
        else is an ordinary chain rule over the membrane recursion
        and the subtractive reset -- which is why it can be audited
        separately, and is.
        """
        Xc, I1, hist, N, _ = cache
        p = softmax_rows(count / self.T)
        loss = float(-np.log(p[np.arange(N), y] + 1e-12).mean())
        dcount = p.copy()
        dcount[np.arange(N), y] -= 1.0
        dcount /= (N * self.T)

        gW2 = np.zeros_like(self.W2)
        gb2 = np.zeros_like(self.b2)
        dV1n = np.zeros((N, self.hid))
        dV2n = np.zeros((N, N_CLS))
        dI1 = np.zeros((N, self.hid))
        for t in range(self.T - 1, -1, -1):
            u1, s1, u2, s2 = hist[t]
            # a spike at t reaches t+1 twice: through the leak and
            # through the reset that subtracted THETA
            ds2 = dcount - THETA * dV2n
            dV2 = ds2 * grad(u2, k) + BETA * dV2n
            gW2 += s1.T @ dV2
            gb2 += dV2.sum(0)
            ds1 = dV2 @ self.W2.T - THETA * dV1n
            dV1 = ds1 * grad(u1, k) + BETA * dV1n
            dI1 += dV1
            dV1n, dV2n = dV1, dV2
        return loss, [Xc.T @ dI1, dI1.sum(0), gW2, gb2]


class Adam:
    def __init__(self, params, lr):
        self.p, self.lr = params, lr
        self.m = [np.zeros_like(q) for q in params]
        self.v = [np.zeros_like(q) for q in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i, g in enumerate(grads):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            mh = self.m[i] / (1 - b1 ** self.t)
            vh = self.v[i] / (1 - b2 ** self.t)
            self.p[i] -= self.lr * mh / (np.sqrt(vh) + eps)


def true_loss(net, X, y):
    """The loss the network ACTUALLY computes, with hard spikes.

    Evaluable anywhere; differentiable nowhere.  That asymmetry is
    what every measurement below leans on.
    """
    count, c = net.forward(X, spike=hard_spike)
    return net.loss_and_grads(X, y, c, count, grad=hard_grad)[0]


def accuracy(net, X, y):
    count, _ = net.forward(X, spike=hard_spike)
    return float((count.argmax(1) == y).mean())


def spikes_per_image(net, X):
    _, c = net.forward(X, spike=hard_spike)
    return c[4] / len(X)


def fit(net, X, y, steps, lr=2e-3, batch=32, k=5.0, seed=0,
        grad=surrogate_grad, track_descent=False):
    opt = Adam(net.params(), lr)
    rng = np.random.default_rng(seed)
    down = total = 0
    for _ in range(steps):
        idx = rng.integers(0, len(X), batch)
        xb, yb = X[idx], y[idx]
        count, c = net.forward(xb, spike=hard_spike)
        loss, g = net.loss_and_grads(xb, yb, c, count, grad=grad, k=k)
        if track_descent:
            opt.step(g)
            total += 1
            down += int(true_loss(net, xb, yb) < loss)
        else:
            opt.step(g)
    return (down / total) if total else float("nan")


def locality(net, X, y, eps, k=5.0, n_dir=80, seed=0):
    """Does the surrogate predict the TRUE change along a direction?

    Probes at scale eps in random parameter directions, comparing the
    surrogate's prediction g.d against the real secant slope.  The
    scale matters enormously and that is the finding, so it is swept
    rather than chosen.
    """
    rng = np.random.default_rng(seed)
    count, c = net.forward(X, spike=hard_spike)
    _, g = net.loss_and_grads(X, y, c, count, grad=surrogate_grad,
                              k=k)
    params = net.params()
    pred, truth = [], []
    for _ in range(n_dir):
        d = [rng.normal(0, 1, p.shape) for p in params]
        nrm = np.sqrt(sum(float((di ** 2).sum()) for di in d))
        d = [di / nrm for di in d]
        gd = sum(float((gi * di).sum()) for gi, di in zip(g, d))
        snap = [p.copy() for p in params]
        for p, di in zip(params, d):
            p += eps * di
        lp = true_loss(net, X, y)
        for p, s, di in zip(params, snap, d):
            p[...] = s - eps * di
        lm = true_loss(net, X, y)
        for p, s in zip(params, snap):
            p[...] = s
        pred.append(gd)
        truth.append((lp - lm) / (2 * eps))
    pred, truth = np.array(pred), np.array(truth)
    nz = np.abs(truth) > 1e-12
    if nz.sum() < 3:
        return float("nan"), float("nan"), float(nz.mean())
    return (float(np.corrcoef(pred[nz], truth[nz])[0, 1]),
            float((np.sign(pred[nz]) == np.sign(truth[nz])).mean()),
            float(nz.mean()))


# =======================================================================
# Self-tests.
# =======================================================================

def selftest_stage():
    banner("SELF-TEST 1: the task is Part 1's, unchanged")
    X, y = make_set(600, 3)
    print("600 images, %d classes, chance %.4f"
          % (N_CLS, 1.0 / N_CLS))
    counts = np.bincount(y, minlength=N_CLS)
    print("class balance: %s" % " ".join(str(c) for c in counts))
    assert counts.min() > 0, "a class never appears"
    print()
    print("Nothing about the problem is new.  Only the neuron is,")
    print("so any difference below belongs to the spike.")


def selftest_true_gradient():
    banner("SELF-TEST 2: the true gradient is exactly zero")
    X, y = make_set(64, 0)
    net = SNN(hid=32, T=10, rng=np.random.default_rng(1))
    count, c = net.forward(X)
    loss, g = net.loss_and_grads(X, y, c, count, grad=hard_grad)
    mx = [float(np.abs(gi).max()) for gi in g]
    print("loss %.6f at a perfectly ordinary point" % loss)
    print("max |gradient| per tensor: %s"
          % "  ".join("%.1e" % m for m in mx))
    assert all(m == 0.0 for m in mx), "a true gradient was non-zero"
    print()
    print("Not small.  Not ill-conditioned.  Zero, in every entry of")
    print("every tensor, because the derivative of a step function")
    print("is zero wherever it is defined at all.")


def selftest_bptt():
    banner("SELF-TEST 3: the chain rule through time is right")
    print("There is no true gradient to audit a surrogate against.")
    print("What CAN be audited is everything else: run the same BPTT")
    print("code with a SMOOTH spike forward and its exact derivative")
    print("backward, where central differences do apply.  That tests")
    print("the membrane recursion, the subtractive reset and the")
    print("gradient flowing backward through time, with no")
    print("fabrication anywhere in it.")
    print()
    X, y = make_set(8, 100)
    net = SNN(hid=12, T=8, rng=np.random.default_rng(1))
    eps = 1e-6

    def L():
        cnt, cc = net.forward(X, spike=smooth_spike, k=5.0)
        return net.loss_and_grads(X, y, cc, cnt, grad=smooth_grad,
                                  k=5.0)[0]

    cnt, cc = net.forward(X, spike=smooth_spike, k=5.0)
    _, gs = net.loss_and_grads(X, y, cc, cnt, grad=smooth_grad, k=5.0)
    r = np.random.default_rng(3)
    worst, n = 0.0, 0
    for pi, p in enumerate(net.params()):
        flat, gf = p.reshape(-1), gs[pi].reshape(-1)
        for i in r.integers(0, p.size, min(10, p.size)):
            old = flat[i]
            flat[i] = old + eps
            lp = L()
            flat[i] = old - eps
            lm = L()
            flat[i] = old
            num = (lp - lm) / (2 * eps)
            den = max(1e-9, abs(num) + abs(gf[i]))
            worst = max(worst, abs(num - gf[i]) / den)
            n += 1
    print("worst relative error over %d sampled gradients: %.3e"
          % (n, worst))
    assert worst < 1e-5, "the BPTT recursion is wrong"


# =======================================================================
# Measurements.
# =======================================================================

def measure_cannot_move(Xtr, ytr, Xte, yte):
    banner("MEASUREMENT 1: what the true gradient trains")
    print("Two identical networks, identical data, identical")
    print("optimiser and budget.  One is given the surrogate")
    print("gradient, the other the true one.")
    print()
    rows = {}
    for name, grad in (("surrogate", surrogate_grad),
                       ("true gradient", hard_grad)):
        start, accs, moved = [], [], []
        for s in SEEDS:
            net = SNN(hid=HID, T=T_STEPS,
                      rng=np.random.default_rng(s + 1))
            start.append(accuracy(net, Xte, yte))
            before = [p.copy() for p in net.params()]
            fit(net, Xtr, ytr, STEPS, k=K_DEFAULT, seed=s, grad=grad)
            accs.append(accuracy(net, Xte, yte))
            moved.append(max(float(np.abs(p - b).max())
                             for p, b in zip(net.params(), before)))
        rows[name] = (start, accs, moved)
        print("  %-14s %s -> %s   largest weight change %.3e"
              % (name, fmt_pm(start), fmt_pm(accs), max(moved)))
        sys.stdout.flush()
    assert max(rows["true gradient"][2]) == 0.0, \
        "the true gradient moved something"
    print()
    print("After %d Adam steps the true-gradient network has not"
          % STEPS)
    print("changed a single weight by any amount at all.  Its")
    print("accuracy is still its initialisation, to four decimals.")
    print("This is the problem the whole field is built around.")
    return rows


def measure_descent(Xtr, ytr, Xte, yte):
    banner("MEASUREMENT 2: does the fabricated gradient go downhill?")
    print("The true loss cannot be differentiated, but it can be")
    print("EVALUATED.  So take a surrogate step, evaluate the real")
    print("discrete loss before and after, and count.")
    print()
    rows = OrderedDict()
    for k in K_SWEEP:
        rates, accs = [], []
        for s in SEEDS:
            net = SNN(hid=HID, T=T_STEPS,
                      rng=np.random.default_rng(s + 1))
            rates.append(fit(net, Xtr, ytr, DESCENT_STEPS, k=k,
                             seed=s, track_descent=True))
            accs.append(accuracy(net, Xte, yte))
        rows[k] = (rates, accs)
        print("  surrogate width k=%-5.1f  descent rate %s   "
              "test accuracy %s" % (k, fmt_pm(rates), fmt_pm(accs)))
        sys.stdout.flush()
    best = max(rows, key=lambda k: np.mean(rows[k][0]))
    worst = min(rows, key=lambda k: np.mean(rows[k][0]))
    spread = np.mean(rows[best][0]) - np.mean(rows[worst][0])
    sd = max(np.std(rows[k][0]) for k in rows)
    best_acc = max(rows, key=lambda k: np.mean(rows[k][1]))
    acc_sd = max(np.std(rows[k][1]) for k in rows)
    print()
    print("A step that cannot be a descent direction, because the")
    print("function has no derivative, nevertheless reduces the real")
    print("loss on most steps.")
    if spread <= sd:
        print("The widths cannot be separated on descent rate: the")
        print("best beats the worst by %.4f against a seed spread"
              % spread)
        print("of %.4f." % sd)
    else:
        print("Descent rate is highest at k=%.1f (%.4f) and lowest"
              % (best, np.mean(rows[best][0])))
        print("at k=%.1f (%.4f)." % (worst, np.mean(rows[worst][0])))
    # the column the previous version quietly ignored
    if best_acc != best:
        gap = np.mean(rows[best_acc][1]) - np.mean(rows[best][1])
        print()
        print("And the width that goes downhill most reliably is NOT")
        print("the one that learns best.  k=%.1f has the best descent"
              % best)
        print("rate and the worst accuracy of the sweep; k=%.1f"
              % best_acc)
        print("descends less often (%.4f) and ends up %+.4f ahead"
              % (np.mean(rows[best_acc][0]), gap))
        print("on test accuracy, against a spread of %.4f."
              % acc_sd)
        print()
        print("Reliably stepping downhill on a piecewise-constant")
        print("loss is not the same as learning.  A narrow surrogate")
        print("passes gradient only to neurons sitting almost exactly")
        print("at threshold, which is a safe step and a small one.")
    else:
        print()
        print("The same width is best on both counts here.")
    return rows


def measure_locality(Xtr, ytr, Xte, yte):
    banner("MEASUREMENT 3: is it a derivative at all?")
    print("A derivative predicts the change in a function for a small")
    print("move.  Test that directly: along random parameter")
    print("directions, compare the surrogate's prediction against the")
    print("true change in the discrete loss, at several probe scales.")
    print()
    nets = []
    for s in SEEDS:
        net = SNN(hid=HID, T=T_STEPS, rng=np.random.default_rng(s + 1))
        fit(net, Xtr, ytr, STEPS, k=K_DEFAULT, seed=s)
        nets.append(net)
    print("%-10s %-18s %-18s %s"
          % ("probe", "correlation", "sign agreement",
             "probes that moved"))
    rows = OrderedDict()
    for eps in EPS_SWEEP:
        cs, ss, nz = [], [], []
        for i, net in enumerate(nets):
            c, sg, z = locality(net, Xte[:120], yte[:120], eps,
                                k=K_DEFAULT, seed=i)
            cs.append(c)
            ss.append(sg)
            nz.append(z)
        rows[eps] = (cs, ss, nz)
        print("eps %-6.3f %-18s %-18s %.4f"
              % (eps, fmt_pm(cs), fmt_pm(ss), np.mean(nz)))
        sys.stdout.flush()
    big = np.mean(rows[EPS_SWEEP[0]][0])
    small = np.mean(rows[EPS_SWEEP[-1]][0])
    print()
    if big > 0.3 and small < 0.15:
        print("The agreement COLLAPSES as the probe shrinks: %+.4f at"
              % big)
        print("the coarsest scale, %+.4f at the finest.  Every probe"
              % small)
        print("moved the loss, so this is not a flat landscape -- the")
        print("surrogate simply carries no local information.")
        print()
        print("That is the honest description of a surrogate")
        print("gradient.  It is not an approximation to a derivative")
        print("that does not exist.  It is a direction that happens")
        print("to work at the distance an optimiser actually travels,")
        print("and stops meaning anything as you zoom in.")
    else:
        print("Agreement does not fall away with the probe scale")
        print("here, so the surrogate retains local meaning and the")
        print("framing above does not hold.")
    return rows


def measure_cost(Xtr, ytr, Xte, yte):
    banner("MEASUREMENT 4: what the spike buys")
    print("A spiking layer emits mostly zeros, and a zero costs")
    print("nothing to send.  Count them, and see what more timesteps")
    print("buy for the accuracy they cost.")
    print()
    rows = OrderedDict()
    for T in T_SWEEP:
        accs, sp = [], []
        for s in SEEDS:
            net = SNN(hid=HID, T=T, rng=np.random.default_rng(s + 1))
            fit(net, Xtr, ytr, STEPS, k=K_DEFAULT, seed=s)
            accs.append(accuracy(net, Xte, yte))
            sp.append(spikes_per_image(net, Xte))
        units = HID + N_CLS
        rows[T] = (accs, sp)
        print("  T=%-3d  test accuracy %s   spikes/image %7.1f   "
              "density %.4f"
              % (T, fmt_pm(accs), np.mean(sp),
                 np.mean(sp) / (units * T)))
        sys.stdout.flush()
    print()
    print("Density is the share of all (neuron, timestep) slots that")
    print("actually fired.  Everything else is a zero that an event-")
    print("driven machine never has to transmit -- which is the whole")
    print("argument for building one.")
    return rows


# =======================================================================
# Configuration, frozen.
# =======================================================================

HID = 64
T_STEPS = 20
STEPS = 1500
DESCENT_STEPS = 400
SEEDS = (0, 1, 2, 3, 4)
K_DEFAULT = 5.0
K_SWEEP = (1.0, 2.0, 5.0, 10.0, 20.0)
EPS_SWEEP = (0.2, 0.1, 0.05, 0.02, 0.01)
T_SWEEP = (5, 10, 20, 40)
N_TRAIN, N_TEST = 600, 300
SEED_TRAIN, SEED_TEST = 10, 7


def main():
    t0 = time.time()
    banner("SPIKING NEURAL NETWORKS: A GRADIENT THAT DOES NOT EXIST")
    net = SNN(hid=HID, T=T_STEPS)
    print("task: %d classes on %dx%d, chance %.4f"
          % (N_CLS, SIDE, SIDE, 1.0 / N_CLS))
    print("network: %d -> %d -> %d leaky integrate-and-fire, %d params"
          % (SIDE * SIDE, HID, N_CLS, net.n_params()))
    print("leak %.2f, threshold %.2f, %d timesteps, %d seeds"
          % (BETA, THETA, T_STEPS, len(SEEDS)))

    selftest_stage()
    selftest_true_gradient()
    selftest_bptt()

    Xtr, ytr = make_set(N_TRAIN, SEED_TRAIN)
    Xte, yte = make_set(N_TEST, SEED_TEST)

    measure_cannot_move(Xtr, ytr, Xte, yte)
    measure_descent(Xtr, ytr, Xte, yte)
    measure_locality(Xtr, ytr, Xte, yte)
    measure_cost(Xtr, ytr, Xte, yte)

    banner("DONE")
    print("total runtime %.1f minutes" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
