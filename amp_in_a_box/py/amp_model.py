"""
Compact differentiable guitar-amp model ("AmpBox"), JAX reference implementation.

Structure (Wiener-Hammerstein cascade, every block MCU-cheap):

  x -> [PRE eq] -> NL1 -> [INTER1 eq] -> NL2 -> [INTER2 eq] -> NL3(+sag) -> [TONE eq]
    -> NL4 power(+sag) -> [CAB eq] -> out_gain

  * eq banks are cascades of RBJ biquads (hp / lp / peak / low-shelf / high-shelf) that run as
    plain Direct-Form-I/transposed IIR on the MCU.  Here they are applied through the *exact*
    frequency response (FFT) so the whole model is parallel and differentiable; steady-state output is
    identical to the sample-by-sample IIR (only start-up transient differs; handled by a warm-up).
  * NL = asymmetric algebraic soft clipper  y = c*u/sqrt(c^2+u^2),  u = g*x + b,  with separate
    positive/negative rails (c_p, c_n).  Closed-form antiderivative  F(u) = c*sqrt(c^2+u^2) exists, so
    first-order ADAA anti-aliasing costs 1 sqrt + 1 div per sample.
  * sag: g_eff = g / (1 + k * LP(|x|))  with a 1-pole LP -> models B+ sag / compression.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

SR = 48000.0
F_MIN, F_MAX = 15.0, 21000.0
FIR_SCALE = 0.03  # h = FIR_SCALE * theta (keeps Adam steps sensible for taps)


# --------------------------------------------------------------------------------------------------
# structure
# --------------------------------------------------------------------------------------------------
@dataclass
class Struct:
    """eq: ordered dict name -> tuple of biquad kinds; chain: processing order (eq names and 'nl')."""
    eq: dict = field(default_factory=lambda: dict(
        pre=("hp", "peak", "peak"),
        inter1=("hp", "lp", "peak"),
        inter2=("hp", "lp", "peak"),
        tone=("hp", "peak", "peak", "hs"),
        cab=("hp", "peak", "peak", "peak", "peak", "peak", "peak", "peak", "lp", "lp"),
    ))
    chain: tuple = ("pre", "nl", "inter1", "nl", "inter2", "nl", "tone", "nl", "cab")
    sag: tuple = (2, 3)  # NL stage indices that get sag compression
    fir_taps: int = 0    # if >0 the chain item "fir" is a free FIR of this length
    nl_kind: str = "alg"  # "alg" (single asymmetric algebraic clipper) | "mix2" (2-knee mixture)

    @property
    def n_stage(self):
        return sum(1 for c in self.chain if c == "nl")

    def n_biquads(self):
        return sum(len(v) for v in self.eq.values())


def lite_struct():
    """4 clipping stages, 13 biquads, single-knee clipper: for RP2350 @ low clock / ESP32 / STM32F4."""
    return Struct(eq=dict(pre=("hp", "peak", "peak"), inter1=("hp", "lp"), inter2=("hp", "lp"), inter3=("lp",),
                          cab=("hp", "peak", "peak", "peak", "lp")),
                  chain=("pre", "nl", "inter1", "nl", "inter2", "nl", "inter3", "nl", "cab"), sag=())


def full_fir_struct(taps=256):
    st = Struct()
    st.eq = dict(st.eq); st.eq["cab"] = ("hp", "peak", "lp")
    st.chain = ("pre", "nl", "inter1", "nl", "inter2", "nl", "tone", "nl", "cab", "fir")
    st.fir_taps = taps
    return st


def five_mix2_fir_struct(taps=256):
    """five_mix2_nosag with a short cab biquad bank + a free FIR (captures mic/cab detail biquads cannot)."""
    st = five_mix2_nosag_struct()
    st.eq = dict(st.eq); st.eq["cab"] = ("hp", "peak", "lp")
    st.chain = tuple(st.chain) + ("fir",)
    st.fir_taps = taps
    return st


def five_struct():
    st = Struct()
    st.eq = dict(pre=("hp", "peak", "peak"), inter1=("hp", "lp", "peak"), inter2=("hp", "lp", "peak"),
                 inter3=("hp", "lp"), tone=("hp", "peak", "peak", "hs"),
                 cab=("hp", "peak", "peak", "peak", "peak", "peak", "peak", "peak", "lp", "lp"))
    st.chain = ("pre", "nl", "inter1", "nl", "inter2", "nl", "inter3", "nl", "tone", "nl", "cab")
    st.sag = (3, 4)
    return st


def nosag_struct():
    st = Struct(); st.sag = (); return st


def mix2_struct():
    st = Struct(); st.nl_kind = "mix2"; return st


def five_mix2_struct():
    st = five_struct(); st.nl_kind = "mix2"; return st


def five_nosag_struct():
    st = five_struct(); st.sag = (); return st


def five_mix2_nosag_struct():
    st = five_struct(); st.sag = (); st.nl_kind = "mix2"; return st


def tiny_struct():
    """3 clipping stages, 8 biquads: for RP2040-class (fixed-point port) or very tight budgets."""
    return Struct(eq=dict(pre=("hp", "peak"), inter1=("hp", "lp"), inter2=("lp",), cab=("peak", "peak", "lp")),
                  chain=("pre", "nl", "inter1", "nl", "inter2", "nl", "cab"), sag=())


# --------------------------------------------------------------------------------------------------
# biquads
# --------------------------------------------------------------------------------------------------
def rbj(kind: str, f, q, gdb):
    """RBJ cookbook coefficients -> (b0,b1,b2,a1,a2) normalised by a0. jnp- and np-compatible."""
    w0 = 2.0 * jnp.pi * f / SR
    cw, sw = jnp.cos(w0), jnp.sin(w0)
    al = sw / (2.0 * q)
    A = 10.0 ** (gdb / 40.0)
    if kind == "hp":
        b0, b1, b2 = (1 + cw) / 2, -(1 + cw), (1 + cw) / 2
        a0, a1, a2 = 1 + al, -2 * cw, 1 - al
    elif kind == "lp":
        b0, b1, b2 = (1 - cw) / 2, 1 - cw, (1 - cw) / 2
        a0, a1, a2 = 1 + al, -2 * cw, 1 - al
    elif kind == "peak":
        b0, b1, b2 = 1 + al * A, -2 * cw, 1 - al * A
        a0, a1, a2 = 1 + al / A, -2 * cw, 1 - al / A
    elif kind == "ls":
        s = 2 * jnp.sqrt(A) * al
        b0 = A * ((A + 1) - (A - 1) * cw + s)
        b1 = 2 * A * ((A - 1) - (A + 1) * cw)
        b2 = A * ((A + 1) - (A - 1) * cw - s)
        a0 = (A + 1) + (A - 1) * cw + s
        a1 = -2 * ((A - 1) + (A + 1) * cw)
        a2 = (A + 1) + (A - 1) * cw - s
    elif kind == "hs":
        s = 2 * jnp.sqrt(A) * al
        b0 = A * ((A + 1) + (A - 1) * cw + s)
        b1 = -2 * A * ((A - 1) + (A + 1) * cw)
        b2 = A * ((A + 1) + (A - 1) * cw - s)
        a0 = (A + 1) - (A - 1) * cw + s
        a1 = 2 * ((A - 1) - (A + 1) * cw)
        a2 = (A + 1) - (A - 1) * cw - s
    else:
        raise ValueError(kind)
    return b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0


def _bq_f(u):  # log-freq param -> Hz
    return jnp.exp(jnp.clip(u, math.log(F_MIN), math.log(F_MAX)))


def _bq_q(u):
    return jnp.exp(jnp.clip(u, math.log(0.25), math.log(14.0)))


def _bq_g(u):
    return 24.0 * jnp.tanh(u / 24.0)


def block_coeffs(kinds, bp):
    """bp: dict with arrays lf, lq, g of shape (len(kinds),). Returns list of coeff tuples."""
    out = []
    for i, k in enumerate(kinds):
        out.append(rbj(k, _bq_f(bp["lf"][i]), _bq_q(bp["lq"][i]), _bq_g(bp["g"][i])))
    return out


def freq_resp(coefs, w):
    """Product of biquad responses on rad/sample grid w (rfft grid)."""
    z1 = jnp.exp(-1j * w)
    z2 = z1 * z1
    H = jnp.ones_like(z1)
    for (b0, b1, b2, a1, a2) in coefs:
        H = H * (b0 + b1 * z1 + b2 * z2) / (1.0 + a1 * z1 + a2 * z2)
    return H


# --------------------------------------------------------------------------------------------------
# nonlinear stage
# --------------------------------------------------------------------------------------------------
def nl_apply(u, cp, cn):
    pos = cp * u / jnp.sqrt(cp * cp + u * u)
    neg = cn * u / jnp.sqrt(cn * cn + u * u)
    return jnp.where(u >= 0, pos, neg)


def onepole_H(w, tau_s):
    a = jnp.exp(-1.0 / (tau_s * SR))
    z1 = jnp.exp(-1j * w)
    return (1.0 - a) / (1.0 - a * z1)


# --------------------------------------------------------------------------------------------------
# params
# --------------------------------------------------------------------------------------------------
def _init_block(kinds, rng, spec=None):
    lf, lq, g = [], [], []
    for i, k in enumerate(kinds):
        if k == "hp":
            f, q, gg = 90.0, 0.7, 0.0
        elif k == "lp":
            f, q, gg = 7000.0, 0.7, 0.0
        elif k == "hs":
            f, q, gg = 3000.0, 0.7, 0.0
        elif k == "ls":
            f, q, gg = 150.0, 0.7, 0.0
        else:
            f, q, gg = 250.0 * (14.0 ** (rng.random())), 1.0, rng.normal(0, 0.5)
        lf.append(math.log(f)); lq.append(math.log(q)); g.append(gg)
    return dict(lf=np.array(lf, np.float32), lq=np.array(lq, np.float32), g=np.array(g, np.float32))


def window_gain(x, y):
    """Median RMS-out/RMS-in over the low-but-above-noise windows (compression included)."""
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    W = 2400
    nw = len(x) // W
    xr = np.sqrt(np.mean(x[:nw * W].reshape(nw, W) ** 2, axis=1))
    yr = np.sqrt(np.mean(y[:nw * W].reshape(nw, W) ** 2, axis=1))
    m = xr > 3e-4
    order = np.argsort(xr[m]); xs, ys = xr[m][order], yr[m][order]
    lo = slice(int(0.10 * len(xs)), int(0.35 * len(xs)))
    return float(np.median(ys[lo] / xs[lo]))


def gain_hints(G, n_stage):
    """High-gain captures: front-loaded drive (what worked for all Friedman fits). Clean captures: ~unity, near-linear."""
    if G > 3.0:
        return (5.0, 3.0, 2.0, 1.0, 1.0, 1.0)[:n_stage], 0.0
    g = float(np.clip(G, 0.2, 3.0)) ** (1.0 / n_stage)
    return (g,) * n_stage, 0.25   # clean: unit-ish gains; rails jittered per start


def init_params(struct: Struct, seed: int = 0, gain_hint=None, spread: float = 0.0, tau0=None):
    """gain_hint: scalar per-stage gain (or sequence). spread: log-normal std applied per stage gain / rail."""
    rng = np.random.default_rng(seed)
    n = struct.n_stage
    if gain_hint is None:
        gain_hint = (5.0, 3.0, 2.0, 1.0, 1.0, 1.0)[:n]
    elif np.isscalar(gain_hint):
        gain_hint = (float(gain_hint),) * n
    p = {"eq": {nm: _init_block(k, rng) for nm, k in struct.eq.items()}}
    st = []
    for i in range(n):
        gi = gain_hint[min(i, len(gain_hint) - 1)] * (1 + 0.1 * rng.normal())
        st.append(dict(lg=np.float32(math.log(gi) + spread * rng.normal()),
                       b=np.float32(0.05 * rng.normal()),
                       lcp=np.float32(spread * 1.2 * rng.normal()), lcn=np.float32(spread * 1.2 * rng.normal()),
                       lcp2=np.float32(-1.0 + spread * rng.normal()), lcn2=np.float32(-1.0 + spread * rng.normal()), lw=np.float32(0.0),
                       lk=np.float32(math.log(0.5)), ltau=np.float32(math.log(0.04))))
    p["st"] = st
    p["lout"] = np.float32(0.0)
    if tau0 is not None:
        p["tau"] = np.float32(tau0)
    if struct.fir_taps:
        h = np.zeros(struct.fir_taps, np.float32)
        h[0] = 1.0 / FIR_SCALE
        h += 0.02 * rng.normal(size=h.shape).astype(np.float32) / FIR_SCALE * 0.1
        p["fir"] = h
    return jax.tree_util.tree_map(lambda a: jnp.asarray(a), p)


def measure_target_logmag(x, y, n_pts=256, n=8192):
    """Smoothed long-term |Y|/|X| spectrum ratio on log-spaced freqs (Hz, log-magnitude), zero-mean."""
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    w = np.hanning(n); hop = n // 2
    nfr = min((len(x) - n) // hop, 400)
    Sxx = np.zeros(n // 2 + 1); Syy = np.zeros(n // 2 + 1)
    for i in range(nfr):
        Sxx += np.abs(np.fft.rfft(x[i * hop:i * hop + n] * w)) ** 2
        Syy += np.abs(np.fft.rfft(y[i * hop:i * hop + n] * w)) ** 2
    f = np.fft.rfftfreq(n, 1 / SR)
    fk = np.geomspace(30.0, 18000.0, n_pts)
    out = np.empty(n_pts)
    for i, fc in enumerate(fk):
        m = (f >= fc * 2 ** (-1 / 12)) & (f <= fc * 2 ** (1 / 12))
        out[i] = 0.5 * np.log((Syy[m].sum() + 1e-20) / (Sxx[m].sum() + 1e-20))
    return fk, out - out.mean()


def init_block_from_target(struct, params, block, fk, logm, steps=1500, lr=0.05):
    """Gradient-fit one EQ biquad bank (default: the last one) to a target log-magnitude curve."""
    import optax
    kinds = struct.eq[block]
    w = jnp.asarray(2 * np.pi * fk / SR)
    tgt = jnp.asarray(logm)
    bp0 = params["eq"][block]

    def loss(bp):
        H = freq_resp(block_coeffs(kinds, bp), w)
        lm = jnp.log(jnp.abs(H) + 1e-9)
        lm = lm - jnp.mean(lm)
        # weight low/high freq less (cab roll-off region is noisy)
        return jnp.mean((lm - tgt) ** 2)

    opt = optax.adam(lr)
    st = opt.init(bp0)
    bp = bp0
    g = jax.jit(jax.value_and_grad(loss))
    for _ in range(steps):
        l, gr = g(bp)
        up, st = opt.update(gr, st, bp)
        bp = optax.apply_updates(bp, up)
    params = dict(params); eq = dict(params["eq"]); eq[block] = bp; params["eq"] = eq
    return params, float(jnp.sqrt(loss(bp)))


def neutralize(struct, p, keep="cab", rail=4.0, rng=None, jitter=0.0):
    """Clean-capture init: every EQ block except `keep` becomes ~flat, every clipper ~linear (large rails),
    so the initial model is a pure LTI chain whose only colouring is the data-fitted `keep` block."""
    p = jax.tree_util.tree_map(lambda a: np.array(a), p)
    for nm, kinds in struct.eq.items():
        if nm == keep:
            continue
        for i, k in enumerate(kinds):
            if k == "hp":
                p["eq"][nm]["lf"][i] = math.log(25.0)
            elif k == "lp":
                p["eq"][nm]["lf"][i] = math.log(18000.0)
            p["eq"][nm]["g"][i] = 0.0
    for sp in p["st"]:
        j = jitter * (rng.normal() if rng is not None else 0.0)
        sp["lcp"] = np.float32(math.log(rail) + j); sp["lcn"] = np.float32(math.log(rail) + j)
        sp["b"] = np.float32(0.0)
    return jax.tree_util.tree_map(jnp.asarray, p)


def count_params(p):
    return sum(int(np.prod(a.shape)) for a in jax.tree_util.tree_leaves(p))


# --------------------------------------------------------------------------------------------------
# forward (batched, FFT-parallel)
# --------------------------------------------------------------------------------------------------
def make_forward(struct: Struct, nfft: int):
    w = 2.0 * jnp.pi * jnp.arange(nfft // 2 + 1) / nfft

    def lti(x, kinds, bp):
        n = x.shape[-1]
        H = freq_resp(block_coeffs(kinds, bp), w)
        return jnp.fft.irfft(jnp.fft.rfft(x, nfft) * H, nfft)[..., :n]

    def forward(params, x):
        y = x
        i_nl = 0
        for c in struct.chain:
            if c == "fir":
                n = y.shape[-1]
                H = jnp.fft.rfft(params["fir"] * FIR_SCALE, nfft)
                y = jnp.fft.irfft(jnp.fft.rfft(y, nfft) * H, nfft)[..., :n]
                continue
            if c != "nl":
                y = lti(y, struct.eq[c], params["eq"][c])
                continue
            sp = params["st"][i_nl]
            g = jnp.exp(sp["lg"])
            if i_nl in struct.sag:
                n = y.shape[-1]
                env = jnp.fft.irfft(jnp.fft.rfft(jnp.abs(y), nfft) * onepole_H(w, jnp.exp(sp["ltau"])), nfft)[..., :n]
                geff = g / (1.0 + jnp.exp(sp["lk"]) * env)
            else:
                geff = g
            u = geff * y + sp["b"]
            y1 = nl_apply(u, jnp.exp(sp["lcp"]), jnp.exp(sp["lcn"]))
            if struct.nl_kind == "mix2":
                wm = jax.nn.sigmoid(sp["lw"])
                y = wm * y1 + (1.0 - wm) * nl_apply(u, jnp.exp(sp["lcp2"]), jnp.exp(sp["lcn2"]))
            else:
                y = y1
            i_nl += 1
        if "tau" in params:  # pure delay (samples), differentiable via phase ramp; NOT exported to the MCU engine
            n = y.shape[-1]
            y = jnp.fft.irfft(jnp.fft.rfft(y, nfft) * jnp.exp(-1j * w * params["tau"]), nfft)[..., :n]
        return y * jnp.exp(params["lout"])

    return forward


# --------------------------------------------------------------------------------------------------
# losses / metrics
# --------------------------------------------------------------------------------------------------
def esr_loss(y, t, preemph=0.85, eps=1e-8):
    def pe(a):
        return a[..., 1:] - preemph * a[..., :-1]
    ye, te = pe(y), pe(t)
    num = jnp.sum((ye - te) ** 2, axis=-1)
    den = jnp.sum(te ** 2, axis=-1) + eps
    return jnp.mean(num / den)


def stft_mag(x, n_fft, hop):
    win = jnp.hanning(n_fft)
    n = x.shape[-1]
    nfr = (n - n_fft) // hop + 1
    idx = jnp.arange(nfr)[:, None] * hop + jnp.arange(n_fft)[None, :]
    fr = x[..., idx] * win
    return jnp.abs(jnp.fft.rfft(fr, axis=-1)) + 1e-7


def mrstft_loss(y, t, sizes=(512, 1024, 2048)):
    tot = 0.0
    for n_fft in sizes:
        Y, T = stft_mag(y, n_fft, n_fft // 4), stft_mag(t, n_fft, n_fft // 4)
        sc = jnp.linalg.norm(Y - T, axis=(-2, -1)) / (jnp.linalg.norm(T, axis=(-2, -1)) + 1e-8)
        lm = jnp.mean(jnp.abs(jnp.log(Y) - jnp.log(T)), axis=(-2, -1))
        tot = tot + jnp.mean(sc) + 0.3 * jnp.mean(lm)
    return tot / len(sizes)


# numpy metrics for reporting ------------------------------------------------------------------------
def np_metrics(y, t, sr=48000, skip=4096):
    y = np.asarray(y, np.float64)[skip:]
    t = np.asarray(t, np.float64)[skip:]
    esr = float(np.sum((y - t) ** 2) / np.sum(t ** 2))
    corr = float(np.dot(y, t) / (np.linalg.norm(y) * np.linalg.norm(t) + 1e-12))
    rms_db = 20 * math.log10((np.std(y) + 1e-12) / (np.std(t) + 1e-12))
    # spectral: long-term average spectrum deviation 80Hz-8k (1/6 oct) and mean abs log-STFT error
    n = 2048
    def ltas(a):
        nfr = (len(a) - n) // (n // 2)
        w = np.hanning(n)
        acc = np.zeros(n // 2 + 1)
        for i in range(nfr):
            acc += np.abs(np.fft.rfft(a[i * n // 2:i * n // 2 + n] * w)) ** 2
        return acc / nfr
    Ly, Lt = ltas(y), ltas(t)
    f = np.fft.rfftfreq(n, 1 / sr)
    m = (f >= 80) & (f <= 8000)
    ltas_err = float(np.mean(np.abs(10 * np.log10(Ly[m] + 1e-12) - 10 * np.log10(Lt[m] + 1e-12))))
    # frame-wise log-spectral distance on loud frames
    from numpy.lib.stride_tricks import sliding_window_view
    hop = n // 2
    Yf = np.abs(np.fft.rfft(sliding_window_view(y, n)[::hop] * np.hanning(n), axis=-1)) + 1e-9
    Tf = np.abs(np.fft.rfft(sliding_window_view(t, n)[::hop] * np.hanning(n), axis=-1)) + 1e-9
    act = np.sqrt(np.mean(sliding_window_view(t, n)[::hop] ** 2, axis=-1)) > 0.01
    lsd = float(np.mean(np.abs(20 * np.log10(Yf[act][:, m] / Tf[act][:, m])))) if act.any() else float("nan")
    # perceptual-ish: per-frame 1/3-octave band level error (100 Hz..8 kHz), loud frames only, bands within 50 dB of peak
    edges = 100.0 * 2 ** (np.arange(0, 21) / 3.0)
    edges = edges[edges <= 8000]
    bidx = [(f >= lo) & (f < hi) for lo, hi in zip(edges[:-1], edges[1:])]
    Py, Pt = np.abs(Yf[act]) ** 2, np.abs(Tf[act]) ** 2
    Ly_b = np.stack([10 * np.log10(Py[:, m_].sum(-1) + 1e-12) for m_ in bidx], -1)
    Lt_b = np.stack([10 * np.log10(Pt[:, m_].sum(-1) + 1e-12) for m_ in bidx], -1)
    valid = Lt_b > (Lt_b.max(-1, keepdims=True) - 50)
    third_oct_db = float(np.mean(np.abs(Ly_b - Lt_b)[valid])) if act.any() else float("nan")
    return dict(esr_db=10 * math.log10(esr + 1e-12), corr=corr, rms_delta_db=rms_db, ltas_err_db=ltas_err,
                lsd_db=lsd, band3_db=third_oct_db)
