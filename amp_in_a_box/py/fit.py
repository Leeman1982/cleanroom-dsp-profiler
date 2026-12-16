"""
Fit the compact AmpBox model to one rendered capture (x -> y pairs from `make_data.py`).

  python -I fit.py --data data/Up_Mode_Rock.npz --out runs/up_rock --steps 6000 [--struct full|lite|tiny]

Train = first (len - 30 s) of the train set, validation = last 30 s of train set; the separate *test* set
is only touched by eval at the very end (`--final-eval`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax
import jax.numpy as jnp
import numpy as np
import optax

from align import estimate_delay, advance
from amp_model import (Struct, lite_struct, tiny_struct, full_fir_struct, five_struct, nosag_struct, mix2_struct, five_mix2_struct, five_nosag_struct, five_mix2_nosag_struct, five_mix2_fir_struct, init_params, make_forward, esr_loss, mrstft_loss,
                       np_metrics, count_params, window_gain, gain_hints,
                       measure_target_logmag, init_block_from_target, neutralize)

SR = 48000
WARM = 8192
LEN = 32768
NFFT = 1 << 16


def get_struct(name):
    return dict(full=Struct, lite=lite_struct, tiny=tiny_struct, full_fir=full_fir_struct, five=five_struct, nosag=nosag_struct, mix2=mix2_struct,
                five_mix2=five_mix2_struct, five_nosag=five_nosag_struct,
                five_mix2_nosag=five_mix2_nosag_struct, five_mix2_fir=five_mix2_fir_struct)[name]()


def run_long(forward_jit, params, x, chunk=1 << 18, warm=1 << 14):
    """Run an arbitrarily long signal through the FFT model in overlapped chunks (discarding warm-up)."""
    x = np.asarray(x, np.float32)
    out = np.zeros_like(x)
    pos = 0
    n = len(x)
    while pos < n:
        s0 = max(0, pos - warm)
        seg = x[s0:min(n, pos + chunk)]
        pad = (chunk + warm) - len(seg)
        segp = np.pad(seg, (0, pad))
        y = np.asarray(forward_jit(params, jnp.asarray(segp)[None, :])[0])
        y = y[: len(seg)]
        out[pos:min(n, pos + chunk)] = y[pos - s0:]
        pos += chunk
    return out


def scan_tau(fwd_jit, p, x, y, lo=-20.0, hi=60.0):
    """Pick the pure delay that best aligns the *initialised* model (whose biquads carry their own phase) with y."""
    xb = jnp.asarray(np.asarray(x, np.float32))[None, :]
    yt = np.asarray(y, np.float64)[8192:-8192]
    def score(t):
        q = dict(p); q["tau"] = jnp.float32(t)
        yh = np.asarray(fwd_jit(q, xb)[0], np.float64)[8192:-8192]
        return float(np.dot(yh, yt) / (np.linalg.norm(yh) * np.linalg.norm(yt) + 1e-12))
    ts = np.arange(lo, hi + 1e-9, 1.0)
    sc = [score(t) for t in ts]
    t0 = ts[int(np.argmax(sc))]
    ts2 = np.arange(t0 - 1.0, t0 + 1.0001, 0.1)
    sc2 = [score(t) for t in ts2]
    q = dict(p); q["tau"] = jnp.float32(ts2[int(np.argmax(sc2))])
    return q


def calibrate_out_gain(forward, params, x, y, rng, n=6):
    idx = rng.integers(0, len(x) - WARM - LEN, n)
    xb = np.stack([x[i:i + WARM + LEN] for i in idx])
    yb = np.stack([y[i:i + WARM + LEN] for i in idx])
    ym = np.asarray(forward(params, jnp.asarray(xb)))[:, WARM:]
    g = np.sqrt(np.sum(yb[:, WARM:] ** 2) / (np.sum(ym ** 2) + 1e-12))
    params = dict(params)
    params["lout"] = params["lout"] + jnp.float32(np.log(g + 1e-9))
    return params


def make_batch_sampler(x, y, rng, B):
    n = len(x) - (WARM + LEN) - 1
    act = np.convolve(np.abs(y) ** 2, np.ones(4800) / 4800, mode="same")
    def sample():
        # favour active regions (>= -60 dB rms) but keep some quiet/decay tails
        out = []
        while len(out) < B:
            i = int(rng.integers(0, n))
            if act[i + WARM + LEN // 2] > 1e-6 or rng.random() < 0.05:
                out.append(i)
        xb = np.stack([x[i:i + WARM + LEN] for i in out])
        yb = np.stack([y[i:i + WARM + LEN] for i in out])
        return jnp.asarray(xb), jnp.asarray(yb)
    return sample


def fit(data_path, out_dir, steps=6000, struct_name="full", starts=3, start_steps=500, B=8, lr=0.03, seed=0,
        verbose=True, final_eval=False, init_params_from=None, preemph=0.85, auto_init=True, align=True, stft_first=0.0):
    os.makedirs(out_dir, exist_ok=True)
    d = np.load(data_path)
    xtr, ytr = d["xtr"], d["ytr"]
    yte_all = d["yte"]
    tau0 = None
    if align:
        tau0, sc = estimate_delay(xtr[-60 * SR:], ytr[-60 * SR:])
        print(f"initial pure-delay estimate: {tau0:.2f} samples (score {sc:.2f}) - trainable", flush=True)
    nval = 30 * SR
    x_fit, y_fit = xtr[:-nval], ytr[:-nval]
    x_val, y_val = xtr[-nval:], ytr[-nval:]
    struct = get_struct(struct_name)
    forward = make_forward(struct, NFFT)
    fwd_jit = jax.jit(make_forward(struct, 1 << 19))  # long-signal evaluation
    rng = np.random.default_rng(seed)
    sampler = make_batch_sampler(x_fit, y_fit, rng, B)

    def loss_fn(p, xb, yb, w_stft, w_esr):
        yh = forward(p, xb)[:, WARM:]
        yt = yb[:, WARM:]
        return w_esr * esr_loss(yh, yt, preemph) + w_stft * mrstft_loss(yh, yt)

    @jax.jit
    def val_and_grad(p, xb, yb, w_stft, w_esr):
        return jax.value_and_grad(loss_fn)(p, xb, yb, w_stft, w_esr)

    def make_opt(total):
        sched = optax.warmup_cosine_decay_schedule(0.0, lr, min(100, total // 10), total, lr * 0.02)
        return optax.chain(optax.clip_by_global_norm(3.0), optax.adam(sched))

    def train(p, n_steps, tag, w_sched):
        opt = make_opt(n_steps)
        st = opt.init(p)
        t0 = time.time()
        for it in range(n_steps):
            w_stft, w_esr = w_sched(it / max(1, n_steps - 1))
            xb, yb = sampler()
            l, g = val_and_grad(p, xb, yb, w_stft, w_esr)
            upd, st = opt.update(g, st, p)
            p = optax.apply_updates(p, upd)
            if verbose and (it % 250 == 0 or it == n_steps - 1):
                print(f"  [{tag}] step {it:5d}/{n_steps} loss {float(l):.4f}  ({time.time() - t0:.0f}s)", flush=True)
        return p

    def val_esr(p):
        yh = run_long(fwd_jit, p, x_val)
        return np_metrics(yh, y_val)

    sf = stft_first
    sched_main = lambda f: (1.0 if f < max(0.15, sf) else 0.35, (0.0 if f < sf else 0.3) if f < max(0.15, sf) else (1.0 + 2.0 * f))

    G_win = window_gain(x_fit, y_fit)
    fk, logm = measure_target_logmag(x_fit, y_fit)
    print(f"window gain {20*np.log10(G_win):.1f} dB", flush=True)
    # -------- multi-start --------
    best, best_score = None, 1e9
    if init_params_from is not None:
        loaded = json.load(open(init_params_from))
        def _conv(o):
            if isinstance(o, dict): return {k: _conv(v) for k, v in o.items()}
            if isinstance(o, list) and o and isinstance(o[0], dict): return [_conv(v) for v in o]
            return jnp.asarray(np.asarray(o, np.float32))
        best = _conv(loaded["params"])
        best_score = -1
    else:
        for s in range(starts):
            hint, spread = (None, 0.0)
            if auto_init:
                hint, spread = gain_hints(G_win, struct.n_stage)
                if s > 0:
                    spread = max(spread, 0.3)
            p = init_params(struct, seed=seed * 100 + s, gain_hint=hint, spread=spread, tau0=tau0)
            if auto_init and G_win <= 3.0:
                p = neutralize(struct, p, rng=rng, jitter=0.0 if s == 0 else 0.4)
            if auto_init:
                blk = "cab" if "cab" in struct.eq else list(struct.eq)[-1]
                p, rms = init_block_from_target(struct, p, blk, fk, logm)
                if verbose and s == 0:
                    print(f"EQ init from measured response: residual {rms:.2f} nepers rms in '{blk}'", flush=True)
            if "tau" in p:
                p = scan_tau(fwd_jit, p, x_fit[-(1 << 18):], y_fit[-(1 << 18):])
                if verbose and s == 0:
                    print(f"tau after scan on initialised model: {float(p['tau']):.2f}", flush=True)
            p = calibrate_out_gain(forward, p, x_fit, y_fit, rng)
            p = train(p, start_steps, f"start{s}", sched_main)
            m = val_esr(p)
            print(f"start {s}: val ESR {m['esr_db']:.2f} dB corr {m['corr']:.4f}", flush=True)
            if m["esr_db"] < best_score:
                best, best_score = p, m["esr_db"]
    p = best
    p = calibrate_out_gain(forward, p, x_fit, y_fit, rng)
    p = train(p, steps, "main", sched_main)
    mv = val_esr(p)
    print("VAL:", {k: round(v, 3) for k, v in mv.items()}, flush=True)
    res = dict(val=mv, n_params=count_params(p), n_biquads=struct.n_biquads(), struct=struct_name, delay_samples=float(p["tau"]) if "tau" in p else 0.0)
    if final_eval:
        yte = run_long(fwd_jit, p, d["xte"])
        res["test"] = np_metrics(yte, yte_all)
        print("TEST:", {k: round(v, 3) for k, v in res["test"].items()}, flush=True)
        np.save(os.path.join(out_dir, "test_pred.npy"), yte)
    with open(os.path.join(out_dir, "params.json"), "w") as f:
        json.dump(dict(struct=struct_name, params=jax.tree_util.tree_map(lambda a: np.asarray(a).tolist(), p), result=res), f)
    return p, res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--struct", default="full")
    ap.add_argument("--starts", type=int, default=3)
    ap.add_argument("--start-steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--final-eval", action="store_true")
    ap.add_argument("--init", default=None)
    ap.add_argument("--preemph", type=float, default=0.85)
    ap.add_argument("--no-auto-init", action="store_true")
    ap.add_argument("--no-align", action="store_true")
    ap.add_argument("--stft-first", type=float, default=0.0)
    a = ap.parse_args()
    fit(a.data, a.out, a.steps, a.struct, a.starts, a.start_steps, lr=a.lr, seed=a.seed, final_eval=a.final_eval,
        init_params_from=a.init, preemph=a.preemph, auto_init=not a.no_auto_init, align=not a.no_align, stft_first=a.stft_first)
