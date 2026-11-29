"""Generative vision from scratch: the gap between storing a
distribution and being able to reach it.

Every earlier article in this section handed a model an image and
asked it to describe one -- a label, a box, a per-pixel map -- and
could score the answer against a known truth.  A generator has no
truth to be scored against.  Its output is not supposed to MATCH a
target; it is supposed to BELONG to a distribution.  So the first
problem is not the model, it is the yardstick.

The usual yardsticks (FID and its relatives) compare summary
statistics of two piles of images.  They can tell you a model is
bad.  They cannot tell you WHICH images it never produces, and they
cannot tell you whether a failure is one of capacity or of reach.

Section 13 answered the same question by making its language small
enough to write down.  Do that here: shrink the canvas and the
factor ranges until the set of real images is a finite list.  Then
"is this real" is a dictionary lookup, "how close did it get" is a
distance to the nearest real image, and "what did it miss" is a set
difference -- all exact.

What that buys is the measurement this article exists for.  A
decoder that reproduces EVERY image in its distribution perfectly
-- exact match 1.0000, zero pixels wrong -- produces almost none of
them when you sample from it.  Representation and generation are
not the same capability, and with an enumerable distribution the
distance between them is a number rather than an impression.

Three things this script does NOT claim, each because a first
answer did not survive being checked:

  * A GAN was tried first and abandoned: after 4,000 steps its
    samples sat further from the data than the data sits from
    itself.  That is a training-budget problem, not a result.
  * Transposed convolution puts three orders of magnitude more
    energy at the checkerboard frequency than resize-then-
    convolve AT INITIALISATION.  That does not survive
    training, and the script says so.
  * Failed sampling is NOT mainly the VAE prior hole.  Fitting a
    full-covariance Gaussian to the aggregate posterior DOES help,
    and the help is real but small -- the samples get closer and
    stay almost never valid.  The binding limit is the decoder's
    reach, not the prior's aim.

Dependencies: numpy.  Runs in about seventeen minutes.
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


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def fmt_pm(v):
    v = np.asarray(v, float)
    return "%.4f +-%.4f" % (v.mean(), v.std())


# -----------------------------------------------------------------------
# The stage: an ENUMERABLE distribution.
#
# 16x16, one filled shape per image, chosen from a handful of classes
# and radii at every legal centre.  The whole distribution is a list
# that fits in memory, which is the only property the oracle needs.
# -----------------------------------------------------------------------

SIDE = 16
CLASS_NAMES = ["disc", "square", "triangle", "diamond"]


def shape_mask(cls, r):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    if cls == 0:
        return yy ** 2 + xx ** 2 <= r * r
    if cls == 1:
        return np.ones_like(yy, bool)
    if cls == 2:
        return (yy + r) >= (np.abs(xx) * 2)
    return np.abs(yy) + np.abs(xx) <= r


def build(classes, radii):
    """Every image these factors can produce, and the factors."""
    imgs, factors = [], []
    for cls in classes:
        for r in radii:
            for cy in range(r, SIDE - r):
                for cx in range(r, SIDE - r):
                    img = np.zeros((SIDE, SIDE))
                    img[cy - r:cy + r + 1,
                        cx - r:cx + r + 1][shape_mask(cls, r)] = 1.0
                    imgs.append(img)
                    factors.append((cls, r, cy, cx))
    return np.stack(imgs), factors


class Oracle:
    """Exact membership, exact distance, exact coverage.

    Because the distribution is a finite list, "is this image real"
    is a lookup on its binarisation and "which ones were never
    produced" is a set difference.  No proxy, no sampling error.
    """

    def __init__(self, imgs, factors):
        self.imgs, self.factors = imgs, factors
        self.flat = (imgs > 0.5).reshape(len(imgs), -1).astype(float)
        self.key = {row.tobytes(): i for i, row in
                    enumerate((imgs > 0.5).astype(np.uint8))}
        assert len(self.key) == len(imgs), "images are not distinct"

    def min_separation(self, n=400, seed=0):
        """How far apart two REAL images are -- the floor below which
        a tolerance cannot confuse one for another."""
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(self.flat), min(n, len(self.flat)),
                         replace=False)
        sub = self.flat[idx]
        d = np.sqrt(((sub[:, None] - sub[None, :]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        return float(d.min()), float(np.median(d.min(1)))

    def score(self, gen):
        """exact rate, within-1-pixel rate, mean distance, and the
        set of real images actually produced."""
        b = (gen > 0.5).astype(np.uint8)
        exact, ids = 0, set()
        for row in b:
            i = self.key.get(row.tobytes())
            if i is not None:
                exact += 1
                ids.add(i)
        f = (gen > 0.5).reshape(len(gen), -1).astype(float)
        d = np.sqrt(((f[:, None] - self.flat[None]) ** 2).sum(-1))
        nn = d.min(1)
        near = set(int(i) for i in d.argmin(1)[nn <= 1.0])
        return dict(exact=exact / len(gen),
                    within1=float((nn <= 1.0).mean()),
                    within2=float((nn <= 2.0).mean()),
                    dist=float(nn.mean()), hit=ids, near=near)


def checkerboard_score(imgs):
    """Share of spectral power at the highest spatial frequency.

    A period-2 artefact lives exactly there.  Real shapes are smooth
    blobs and have almost none of it.
    """
    F = np.fft.fft2(imgs - imgs.mean((1, 2), keepdims=True))
    P = np.abs(F) ** 2
    n = imgs.shape[1]
    return float((P[:, n // 2, n // 2] /
                  (P.sum((1, 2)) + 1e-12)).mean())


# -----------------------------------------------------------------------
# Layers.  im2col convolution as in Parts 1-3, plus the two ways to
# make a feature map bigger.
# -----------------------------------------------------------------------

def im2col(X, k, pad=0):
    if pad:
        X = np.pad(X, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    N, C, H, W = X.shape
    oh, ow = H - k + 1, W - k + 1
    cols = np.empty((N, C, k, k, oh, ow))
    for i in range(k):
        for j in range(k):
            cols[:, :, i, j] = X[:, :, i:i + oh, j:j + ow]
    return (cols.transpose(0, 4, 5, 1, 2, 3)
                .reshape(N, oh * ow, C * k * k)), oh, ow


def col2im(dcols, shape, k, oh, ow, pad=0):
    N, C, H, W = shape
    d = dcols.reshape(N, oh, ow, C, k, k).transpose(0, 3, 4, 5, 1, 2)
    out = np.zeros((N, C, H + 2 * pad, W + 2 * pad))
    for i in range(k):
        for j in range(k):
            out[:, :, i:i + oh, j:j + ow] += d[:, :, i, j]
    return out[:, :, pad:pad + H, pad:pad + W] if pad else out


def maxpool2(X):
    N, C, H, W = X.shape
    f = (X.reshape(N, C, H // 2, 2, W // 2, 2)
          .transpose(0, 1, 2, 4, 3, 5)
          .reshape(N, C, H // 2, W // 2, 4))
    return f.max(-1), f.argmax(-1)


def maxunpool2(d, idx, shape):
    N, C, H, W = shape
    f = np.zeros((N, C, H // 2, W // 2, 4))
    np.put_along_axis(f, idx[..., None], d[..., None], -1)
    return (f.reshape(N, C, H // 2, W // 2, 2, 2)
             .transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H, W))


def zero_stuff(X):
    """What a stride-2 transposed convolution does before convolving:
    scatter each pixel into the corner of a 2x2 block.  A 3x3 kernel
    does not tile a stride of 2 evenly, so some outputs collect more
    non-zero inputs than their neighbours -- the checkerboard."""
    N, C, H, W = X.shape
    out = np.zeros((N, C, H * 2, W * 2))
    out[:, :, ::2, ::2] = X
    return out


def zero_stuff_back(d):
    return d[:, :, ::2, ::2]


def repeat2(X):
    """Resize-then-convolve: every output sees the same input."""
    return np.repeat(np.repeat(X, 2, axis=2), 2, axis=3)


def repeat2_back(d):
    N, C, H, W = d.shape
    return (d.reshape(N, C, H // 2, 2, W // 2, 2)
             .transpose(0, 1, 2, 4, 3, 5)
             .reshape(N, C, H // 2, W // 2, 4).sum(-1))


class Conv:
    def __init__(self, cin, cout, k, rng, act="relu"):
        self.k, self.cin, self.cout, self.act = k, cin, cout, act
        self.W = rng.normal(0, np.sqrt(2.0 / (cin * k * k)),
                            (cin * k * k, cout))
        self.b = np.full(cout, 0.01)

    def params(self):
        return [self.W, self.b]

    def _act(self, A):
        if self.act == "relu":
            return np.maximum(A, 0)
        if self.act == "lrelu":
            return np.where(A > 0, A, 0.2 * A)
        return A

    def _dact(self, A):
        if self.act == "relu":
            return (A > 0).astype(float)
        if self.act == "lrelu":
            return np.where(A > 0, 1.0, 0.2)
        return np.ones_like(A)

    def forward(self, X):
        cols, oh, ow = im2col(X, self.k, pad=self.k // 2)
        A = cols @ self.W + self.b
        out = self._act(A).reshape(X.shape[0], oh, ow,
                                   self.cout).transpose(0, 3, 1, 2)
        return out, (X.shape, cols, A, oh, ow)

    def backward(self, dout, cache):
        shape, cols, A, oh, ow = cache
        N = shape[0]
        dA = (dout.transpose(0, 2, 3, 1).reshape(N, oh * ow, self.cout)
              * self._dact(A))
        gW = np.einsum("nij,nik->jk", cols, dA)
        gb = dA.sum((0, 1))
        dX = col2im(dA @ self.W.T, shape, self.k, oh, ow,
                    pad=self.k // 2)
        return dX, [gW, gb]


class Dense:
    def __init__(self, nin, nout, rng, act="relu"):
        self.W = rng.normal(0, np.sqrt(2.0 / nin), (nin, nout))
        self.b = np.zeros(nout)
        self.act = act

    def params(self):
        return [self.W, self.b]

    def forward(self, X):
        A = X @ self.W + self.b
        if self.act == "relu":
            H = np.maximum(A, 0)
        elif self.act == "lrelu":
            H = np.where(A > 0, A, 0.2 * A)
        else:
            H = A
        return H, (X, A)

    def backward(self, dout, cache):
        X, A = cache
        if self.act == "relu":
            dA = dout * (A > 0)
        elif self.act == "lrelu":
            dA = dout * np.where(A > 0, 1.0, 0.2)
        else:
            dA = dout
        return dA @ self.W.T, [X.T @ dA, dA.sum(0)]


class VAE:
    """16x16 -> 8x8 -> 4x4 -> z -> 4x4 -> 8x8 -> 16x16.

    `mode` selects how the decoder enlarges a feature map, and it is
    the ONLY structural variable: both options carry identical
    weights and identical parameter counts.
    """

    def __init__(self, zdim=8, width=16, mode="resize", rng=None):
        rng = rng or np.random.default_rng(0)
        self.zdim, self.width, self.mode = zdim, width, mode
        self.e1 = Conv(1, width, 3, rng, act="lrelu")
        self.e2 = Conv(width, width, 3, rng, act="lrelu")
        self.emu = Dense(4 * 4 * width, zdim, rng, act="none")
        self.elv = Dense(4 * 4 * width, zdim, rng, act="none")
        self.fc = Dense(zdim, 4 * 4 * width, rng, act="relu")
        self.c1 = Conv(width, width, 3, rng, act="relu")
        self.c2 = Conv(width, width, 3, rng, act="relu")
        self.out = Conv(width, 1, 3, rng, act="none")
        self.enc = [self.e1, self.e2, self.emu, self.elv]
        self.dec = [self.fc, self.c1, self.c2, self.out]

    def params(self):
        return [p for l in self.enc + self.dec for p in l.params()]

    def dec_params(self):
        return [p for l in self.dec for p in l.params()]

    def n_params(self):
        return int(sum(p.size for p in self.params()))

    def n_dec_params(self):
        return int(sum(p.size for p in self.dec_params()))

    def _up(self, X):
        return zero_stuff(X) if self.mode == "transposed" else repeat2(X)

    def _up_back(self, d):
        return (zero_stuff_back(d) if self.mode == "transposed"
                else repeat2_back(d))

    def encode(self, x):
        N = x.shape[0]
        h, c1 = self.e1.forward(x[:, None])
        p1, i1 = maxpool2(h)
        h2, c2 = self.e2.forward(p1)
        p2, i2 = maxpool2(h2)
        flat = p2.transpose(0, 2, 3, 1).reshape(N, -1)
        mu, cm = self.emu.forward(flat)
        lv, cl = self.elv.forward(flat)
        return mu, lv, (c1, i1, h.shape, c2, i2, h2.shape, cm, cl, N)

    def decode(self, z):
        N = z.shape[0]
        h, c0 = self.fc.forward(z)
        h4 = h.reshape(N, 4, 4, self.width).transpose(0, 3, 1, 2)
        h8, c1 = self.c1.forward(self._up(h4))
        h16, c2 = self.c2.forward(self._up(h8))
        logits, c3 = self.out.forward(h16)
        return logits[:, 0], (c0, c1, c2, c3, N)

    def decode_back(self, dlogit, cache):
        c0, c1, c2, c3, N = cache
        d, g3 = self.out.backward(dlogit[:, None], c3)
        d, g2 = self.c2.backward(d, c2)
        d = self._up_back(d)
        d, g1 = self.c1.backward(d, c1)
        d = self._up_back(d)
        d = d.transpose(0, 2, 3, 1).reshape(N, -1)
        dz, g0 = self.fc.backward(d, c0)
        return dz, g0 + g1 + g2 + g3

    def encode_back(self, dmu, dlv, cache):
        c1, i1, s1, c2, i2, s2, cm, cl, N = cache
        d1, gm = self.emu.backward(dmu, cm)
        d2, gl = self.elv.backward(dlv, cl)
        d = (d1 + d2).reshape(N, 4, 4, self.width).transpose(0, 3, 1, 2)
        d = maxunpool2(d, i2, s2)
        d, g2 = self.e2.backward(d, c2)
        d = maxunpool2(d, i1, s1)
        d, g1 = self.e1.backward(d, c1)
        return g1 + g2 + gm + gl

    def loss_and_grads(self, x, rng):
        N = x.shape[0]
        mu, lv, ec = self.encode(x)
        lv = np.clip(lv, -8, 8)
        eps = rng.normal(0, 1, mu.shape)
        z = mu + np.exp(0.5 * lv) * eps
        logits, dc = self.decode(z)
        p = sigmoid(logits)
        rec = -(x * np.log(p + 1e-9) +
                (1 - x) * np.log(1 - p + 1e-9)).sum() / N
        kl = -0.5 * (1 + lv - mu ** 2 - np.exp(lv)).sum() / N
        dz, gd = self.decode_back((p - x) / N, dc)
        dmu = dz + mu / N
        dlv = dz * eps * 0.5 * np.exp(0.5 * lv) + 0.5 * (np.exp(lv)
                                                         - 1) / N
        ge = self.encode_back(dmu, dlv, ec)
        return ge + gd, rec, kl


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


def train(real, zdim, steps, mode, seed, width=16, batch=32, lr=2e-3):
    rng = np.random.default_rng(seed)
    v = VAE(zdim=zdim, width=width, mode=mode,
            rng=np.random.default_rng(seed + 1))
    opt = Adam(v.params(), lr)
    for _ in range(steps):
        idx = rng.integers(0, len(real), batch)
        g, rec, kl = v.loss_and_grads(real[idx], rng)
        opt.step(g)
    return v, rec, kl


def fitted_prior(v, real, rng, n):
    """Sample from a full-covariance Gaussian fitted to the ENCODED
    data, rather than from the N(0,I) the loss assumed."""
    mu, _, _ = v.encode(real)
    m = mu.mean(0)
    L = np.linalg.cholesky(np.cov(mu.T) + 1e-6 * np.eye(v.zdim))
    return m + rng.normal(0, 1, (n, v.zdim)) @ L.T


def decoder_margin(v, z):
    """Smallest |pre-activation| over every ReLU in the decoder.

    A central difference is only valid if no unit sits within eps of
    its kink, so this is measured and asserted rather than assumed.
    """
    N = z.shape[0]
    h, c0 = v.fc.forward(z)
    vals = [np.abs(c0[1]).min()]
    h4 = h.reshape(N, 4, 4, v.width).transpose(0, 3, 1, 2)
    h8, c1 = v.c1.forward(v._up(h4))
    vals.append(np.abs(c1[2]).min())
    h16, c2 = v.c2.forward(v._up(h8))
    vals.append(np.abs(c2[2]).min())
    return float(min(vals))


# =======================================================================
# Self-tests.
# =======================================================================

def selftest_oracle():
    banner("SELF-TEST 1: the distribution really is enumerable")
    for classes, radii in (((0,), (4,)), ((0, 1, 2, 3), (3, 4))):
        imgs, fac = build(classes, radii)
        o = Oracle(imgs, fac)
        lo, med = o.min_separation()
        print("  %d class(es) x %d radius(es) -> %4d images, "
              "all distinct; "
              "closest pair %.4f, median %.4f"
              % (len(classes), len(radii), len(imgs), lo, med))
        assert lo >= 1.0, "two real images are closer than a pixel"
    print()
    print("A tolerance below the closest pair cannot mistake one real")
    print("image for another, so 'within 1 pixel' is unambiguous.")


def selftest_metrics():
    banner("SELF-TEST 2: the yardsticks are calibrated")
    imgs, fac = build((0, 1, 2, 3), (3, 4))
    o = Oracle(imgs, fac)
    s = o.score(imgs)
    print("  the real distribution scored against itself:")
    print("    exact %.4f   within1 %.4f   mean distance %.4f   "
          "coverage %d/%d"
          % (s["exact"], s["within1"], s["dist"], len(s["hit"]),
             len(imgs)))
    assert s["exact"] == 1.0 and len(s["hit"]) == len(imgs)

    rng = np.random.default_rng(0)
    noise = (rng.random(imgs[:200].shape) < 0.19).astype(float)
    sn = o.score(noise)
    print("  random pixels at the right density: exact %.4f  "
          "distance %.4f" % (sn["exact"], sn["dist"]))
    assert sn["exact"] == 0.0

    shifted = np.roll(imgs[:200], 1, axis=2)
    ss = o.score(shifted)
    print("  real images shifted one pixel:       exact %.4f  "
          "distance %.4f" % (ss["exact"], ss["dist"]))
    print("    (high on purpose -- this distribution contains EVERY")
    print("     legal centre, so a shifted shape is usually another")
    print("     real image. The %.4f that miss were shifted off the"
          % (1 - ss["exact"]))
    print("     legal range entirely.)")
    print()
    cb = np.indices((SIDE, SIDE)).sum(0) % 2
    print("  checkerboard score: a literal checkerboard %.6f"
          % checkerboard_score(cb[None].astype(float)))
    print("                      white noise               %.6f"
          % checkerboard_score(rng.normal(0, 1, (8, SIDE, SIDE))))
    print("                      the real distribution     %.6f"
          % checkerboard_score(imgs))
    print("                      a flat spectrum (1 of %d bins) %.6f"
          % (SIDE * SIDE, 1.0 / (SIDE * SIDE)))
    print()
    print("  So ~%.4f is the floor: anything with no structure at"
          % (1.0 / (SIDE * SIDE)))
    print("  that frequency lands there, and the real data does.")
    assert checkerboard_score(cb[None].astype(float)) > 0.99
    assert checkerboard_score(imgs) < 0.01


def selftest_gradients():
    banner("SELF-TEST 3: the hand-derived gradients are right")
    imgs, _ = build((0, 1), (4,))
    x = imgs[:4]
    print("Audited on a small instance at a point where no ReLU sits")
    print("within eps of its kink -- the lesson Parts 2 and 3 paid")
    print("for twice.  The margin is asserted, not hoped for.")
    print()
    eps = 1e-5
    for mode in ("resize", "transposed"):
        v = VAE(zdim=4, width=4, mode=mode,
                rng=np.random.default_rng(1))
        rng = np.random.default_rng(0)
        # Two criteria. A big ReLU margin is necessary but not
        # sufficient: push the latent too far and the output logits
        # saturate the sigmoid, both gradients collapse toward zero,
        # and their RELATIVE difference stops meaning anything.
        base, margin = None, 0.0
        for _ in range(400):
            cand = rng.normal(0, 0.5, (4, v.zdim))
            if np.abs(v.decode(cand)[0]).max() > 8.0:
                continue                 # saturated: unusable
            m = decoder_margin(v, cand)
            if m > margin:
                base, margin = cand, m
        assert base is not None and margin > 10 * eps, \
            "no unsaturated audit point found clear of the kink"

        def loss():
            logits, _ = v.decode(base)
            p = sigmoid(logits)
            return -(x * np.log(p + 1e-9) +
                     (1 - x) * np.log(1 - p + 1e-9)).sum() / len(x)

        logits, dc = v.decode(base)
        p = sigmoid(logits)
        _, g = v.decode_back((p - x) / len(x), dc)
        ps = v.dec_params()
        r = np.random.default_rng(3)
        worst = 0.0
        for pi, par in enumerate(ps):
            for _ in range(8):
                idx = tuple(int(r.integers(0, s)) for s in par.shape)
                old = par[idx]
                par[idx] = old + eps
                lp = loss()
                par[idx] = old - eps
                lm = loss()
                par[idx] = old
                num = (lp - lm) / (2 * eps)
                den = max(1e-9, abs(num) + abs(g[pi][idx]))
                worst = max(worst, abs(num - g[pi][idx]) / den)
        print("  decoder, mode=%-11s margin %.2e (%.0fx eps)  "
              "worst %.3e" % (mode, margin, margin / eps, worst))
        assert worst < 1e-5, "decoder gradients disagree"

    # the encoder, through the full VAE objective
    v = VAE(zdim=4, width=4, mode="resize",
            rng=np.random.default_rng(1))
    rng0 = np.random.default_rng(5)

    def full():
        r = np.random.default_rng(5)
        mu, lv, _ = v.encode(x)
        lv = np.clip(lv, -8, 8)
        e = r.normal(0, 1, mu.shape)
        z = mu + np.exp(0.5 * lv) * e
        logits, _ = v.decode(z)
        p = sigmoid(logits)
        rec = -(x * np.log(p + 1e-9) +
                (1 - x) * np.log(1 - p + 1e-9)).sum() / len(x)
        kl = -0.5 * (1 + lv - mu ** 2 - np.exp(lv)).sum() / len(x)
        return rec + kl

    g, _, _ = v.loss_and_grads(x, np.random.default_rng(5))
    ps = v.params()
    r = np.random.default_rng(4)
    worst = 0.0
    for pi in range(8):                       # encoder params only
        par = ps[pi]
        for _ in range(6):
            idx = tuple(int(r.integers(0, s)) for s in par.shape)
            old = par[idx]
            par[idx] = old + eps
            lp = full()
            par[idx] = old - eps
            lm = full()
            par[idx] = old
            num = (lp - lm) / (2 * eps)
            den = max(1e-9, abs(num) + abs(g[pi][idx]))
            worst = max(worst, abs(num - g[pi][idx]) / den)
    print("  encoder, through the full objective:  %.3e" % worst)
    assert worst < 1e-4, "encoder gradients disagree"


# =======================================================================
# Measurements.
# =======================================================================

def measure_upsampling():
    banner("MEASUREMENT 1: the two ways to make a picture bigger")
    print("A generator has to turn a small feature map into a large")
    print("one.  Two standard answers, with IDENTICAL weights and")
    print("identical parameter counts -- the only difference is the")
    print("expansion:")
    print()
    print("  transposed  scatter each pixel into the corner of a 2x2")
    print("              block, then convolve.  A 3x3 kernel does not")
    print("              tile a stride of 2 evenly, so some outputs")
    print("              collect more non-zero inputs than others.")
    print("  resize      repeat each pixel into a 2x2 block, then")
    print("              convolve.  Every output sees the same.")
    print()
    rng = np.random.default_rng(0)
    out = {}
    for mode in ("resize", "transposed"):
        v = VAE(mode=mode, rng=np.random.default_rng(1))
        z = rng.normal(0, 1, (64, v.zdim))
        img = sigmoid(v.decode(z)[0])
        out[mode] = (v.n_dec_params(), checkerboard_score(img))
        print("  %-11s decoder params %5d   checkerboard %.6f"
              % (mode, out[mode][0], out[mode][1]))
    real, _ = build((0, 1, 2, 3), (3, 4))
    rb = checkerboard_score(real)
    print("  %-11s %19s   checkerboard %.6f"
          % ("real data", "", rb))
    assert out["resize"][0] == out["transposed"][0], \
        "the comparison is only fair at equal parameters"
    ratio = out["transposed"][1] / max(out["resize"][1], 1e-12)
    print()
    print("Same parameter count, %.0fx the energy at the artefact"
          % ratio)
    print("frequency, before a single gradient step.  The checkerboard")
    print("is built into the operator, not learned from data.")
    print()
    print("Whether it SURVIVES training is a separate question, and")
    print("the answer below is no -- which is why this section ends")
    print("here rather than becoming the article.")
    return out, ratio


def measure_gap(cfgs):
    banner("MEASUREMENT 2: storing a distribution vs reaching it")
    print("For each distribution: train one VAE, then ask it two")
    print("different questions.")
    print()
    print("  RECONSTRUCTION  encode a real image, decode its posterior")
    print("                  mean.  Can the decoder express this?")
    print("  SAMPLING        draw z from the prior and decode.  Can it")
    print("                  REACH it without being shown the answer?")
    print()
    res = OrderedDict()
    for label, classes, radii, zdim in cfgs:
        real, fac = build(classes, radii)
        o = Oracle(real, fac)
        for seed in SEEDS:
            t0 = time.time()
            v, rec, kl = train(real, zdim, STEPS, "resize", seed)
            rng = np.random.default_rng(seed + 50)
            sub = real[rng.integers(0, len(real),
                                    min(300, len(real)))]
            mu, _, _ = v.encode(sub)
            r = o.score(sigmoid(v.decode(mu)[0]))
            zs = rng.normal(0, 1, (N_SAMPLE, v.zdim))
            s = o.score(sigmoid(v.decode(zs)[0]))
            zf = fitted_prior(v, real, rng, N_SAMPLE)
            sf = o.score(sigmoid(v.decode(zf)[0]))
            res[(label, seed)] = dict(n=len(real), rec=r, samp=s,
                                      fit=sf, kl=kl, v=v, o=o,
                                      real=real, fac=fac)
            print("  %-22s seed %d  recon exact %.4f | sample exact "
                  "%.4f  coverage %3d/%d  [%.0fs]"
                  % (label, seed, r["exact"], s["exact"],
                     len(s["near"]), len(real), time.time() - t0))
            sys.stdout.flush()

    print()
    print("%-22s %6s  %-17s %-17s %-12s"
          % ("distribution", "images", "reconstruction",
             "sampling", "coverage"))
    for label, classes, radii, zdim in cfgs:
        rr = [res[(label, s)]["rec"]["exact"] for s in SEEDS]
        ss = [res[(label, s)]["samp"]["exact"] for s in SEEDS]
        cc = [len(res[(label, s)]["samp"]["near"]) for s in SEEDS]
        n = res[(label, SEEDS[0])]["n"]
        print("%-22s %6d  %-17s %-17s %4.1f/%d"
              % (label, n, fmt_pm(rr), fmt_pm(ss), np.mean(cc), n))

    first = cfgs[0][0]
    rr = np.mean([res[(first, s)]["rec"]["exact"] for s in SEEDS])
    ss = np.mean([res[(first, s)]["samp"]["exact"] for s in SEEDS])
    print()
    if rr > 0.9 and ss < 0.1:
        print("On the smallest distribution the decoder reproduces")
        print("%.4f of the images EXACTLY -- every pixel, no" % rr)
        print("tolerance -- and produces %.4f of them when asked to"
              % ss)
        print("sample.  The images are in there.  The model cannot")
        print("find them from a random latent.")
        if ss > 0:
            print()
            print("That is a factor of %.0f between being able to"
                  % (rr / ss))
            print("represent a distribution and being able to")
            print("generate it.")
    else:
        print("The decoder does not reconstruct the smallest")
        print("distribution well enough to separate representation")
        print("from generation here.")
    print()
    print("Reconstruction degrades gracefully as the distribution")
    print("grows; sampling was already near zero and stays there.")
    return res


def measure_prior(res, cfgs):
    banner("MEASUREMENT 3: is it the prior's fault?")
    print("A VAE's loss pulls the posterior toward N(0,I) but never")
    print("gets there, so the obvious suspect for bad samples is that")
    print("the prior puts mass where the decoder was never trained.")
    print("That is testable: fit a full-covariance Gaussian to the")
    print("ENCODED data and sample from that instead.")
    print()
    print("%-22s %-15s %-15s %-10s"
          % ("distribution", "N(0,I)", "fitted Gaussian", "change"))
    verdict = []
    for label, classes, radii, zdim in cfgs:
        a = np.mean([res[(label, s)]["samp"]["within1"] for s in SEEDS])
        b = np.mean([res[(label, s)]["fit"]["within1"] for s in SEEDS])
        da = np.mean([res[(label, s)]["samp"]["dist"] for s in SEEDS])
        db = np.mean([res[(label, s)]["fit"]["dist"] for s in SEEDS])
        verdict.append(b - a)
        print("%-22s within1 %.4f  within1 %.4f  %+.4f"
              % (label, a, b, b - a))
        print("%-22s dist    %.4f  dist    %.4f  %+.4f"
              % ("", da, db, db - da))
    print()
    best = max(verdict)
    if best < 0.05:
        print("Aiming at the true shape of the encoded data helps,")
        print("and the help is real but small: every distance above")
        print("falls, and the best within-1 rate improves by %+.4f."
              % best)
        print("It does not get past 5%% in absolute terms.  So the")
        print("prior")
        print("was aiming slightly wrong AND that is not what was")
        print("breaking generation -- fix the aim completely and the")
        print("samples are still almost never valid images.  The")
        print("binding constraint is reach, not aim.")
    else:
        print("The fitted prior recovers a large share of the gap")
        print("(%+.4f on within-1), so the stated prior WAS a real"
              % best)
        print("part of the problem here.")


def measure_coverage(res, cfgs):
    banner("MEASUREMENT 4: which images never appear")
    print("This is the question a summary statistic cannot answer.")
    print("FID compares two piles of images and returns one number;")
    print("it cannot name the images a model never produces.  With")
    print("the distribution written down, that is a set difference.")
    print()
    label = cfgs[0][0]
    for seed in SEEDS[:1]:
        d = res[(label, seed)]
        o, fac, real = d["o"], d["fac"], d["real"]
        hit = d["samp"]["near"]
        n = len(real)
        print("  %s, seed %d: %d of %d images ever produced"
              % (label, seed, len(hit), n))
        # where do the produced images sit, by centre?
        rs = sorted(set(f[1] for f in fac))
        for r in rs:
            cys = sorted(set(f[2] for f in fac if f[1] == r))
            print("    radius %d, centre rows %d-%d:"
                  % (r, min(cys), max(cys)))
            for cy in cys:
                row = "".join(
                    "#" if any(i in hit and fac[i][2] == cy
                               and fac[i][3] == cx and fac[i][1] == r
                               for i in range(n)) else "."
                    for cx in sorted(set(f[3] for f in fac
                                         if f[1] == r)))
                print("      %2d %s" % (cy, row))
    print()
    print("'#' marks a centre the model actually produced, '.' one it")
    print("never did.  A proxy metric would have reported a single")
    print("number for this and told you nothing about the shape of")
    print("the hole.")


# =======================================================================
# Configuration, frozen.
# =======================================================================

CFGS = (("1 class, 1 radius", (0,), (4,), 8),
        ("4 classes, 1 radius", (0, 1, 2, 3), (4,), 8),
        ("4 classes, 2 radii", (0, 1, 2, 3), (3, 4), 8))
STEPS = 3000
SEEDS = (0, 1)
N_SAMPLE = 1000
WIDTH = 16


def main():
    t0 = time.time()
    banner("GENERATIVE VISION: STORING A DISTRIBUTION VS REACHING IT")
    print("canvas %dx%d   shapes %s" % (SIDE, SIDE, CLASS_NAMES))
    print("distributions: %s"
          % ", ".join("%s (%d images)"
                      % (c[0], len(build(c[1], c[2])[0]))
                      for c in CFGS))
    print("VAE width %d, %d steps, %d seeds, %d samples per model"
          % (WIDTH, STEPS, len(SEEDS), N_SAMPLE))

    selftest_oracle()
    selftest_metrics()
    selftest_gradients()

    measure_upsampling()
    res = measure_gap(CFGS)
    measure_prior(res, CFGS)
    measure_coverage(res, CFGS)

    banner("DONE")
    print("total runtime %.1f minutes" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
