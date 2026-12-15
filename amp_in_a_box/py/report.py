"""Plots + metrics for a fitted capture: LTAS overlay, transfer/level curves, waveform overlay, error by band."""
import sys, os, argparse, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SR = 48000

def ltas(a, n=4096):
    w = np.hanning(n); hop = n // 2
    nfr = (len(a) - n) // hop
    acc = np.zeros(n // 2 + 1)
    for i in range(nfr):
        acc += np.abs(np.fft.rfft(a[i * hop:i * hop + n] * w)) ** 2
    return np.fft.rfftfreq(n, 1 / SR), 10 * np.log10(acc / nfr + 1e-20)

def smooth_oct(f, L, frac=6):
    out = np.empty_like(L)
    for i, fc in enumerate(f):
        if fc < 20: out[i] = L[i]; continue
        m = (f >= fc * 2 ** (-1 / (2 * frac))) & (f <= fc * 2 ** (1 / (2 * frac)))
        out[i] = 10 * np.log10(np.mean(10 ** (L[m] / 10)))
    return out

def make_report(data_npz, pred_npy, title, out_png):
    d = np.load(data_npz); x, t = d["xte"], d["yte"]; y = np.load(pred_npy)
    n = min(len(y), len(t)); x, t, y = x[:n], t[:n], y[:n]
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
    f, Lt = ltas(t); _, Ly = ltas(y)
    ax[0, 0].semilogx(f[1:], smooth_oct(f, Lt)[1:], label="NAM reference", lw=2)
    ax[0, 0].semilogx(f[1:], smooth_oct(f, Ly)[1:], label="compact model", lw=1.2, ls="--")
    ax[0, 0].set_xlim(40, 20000); ax[0, 0].set_title("Long-term average spectrum (1/6 oct), held-out guitar DI"); ax[0, 0].legend(); ax[0, 0].grid(alpha=.3)
    ax[0, 0].set_xlabel("Hz"); ax[0, 0].set_ylabel("dB")
    # waveform overlay on a loud 40 ms window
    W = 1920
    env = np.convolve(np.abs(t), np.ones(W) / W, mode="same")
    i0 = int(np.argmax(env[SR:-SR])) + SR - W // 2
    tt = np.arange(W) / SR * 1000
    ax[0, 1].plot(tt, t[i0:i0 + W], label="NAM reference", lw=1.6); ax[0, 1].plot(tt, y[i0:i0 + W], label="compact model", lw=1, ls="--")
    ax[0, 1].set_title("Waveform, loudest 40 ms of held-out set"); ax[0, 1].set_xlabel("ms"); ax[0, 1].legend(); ax[0, 1].grid(alpha=.3)
    # input-output level curve: short-window rms in vs rms out (scatter)
    Wn = 2400; nw = n // Wn
    xi = np.array([np.sqrt(np.mean(x[i * Wn:(i + 1) * Wn] ** 2)) for i in range(nw)])
    to = np.array([np.sqrt(np.mean(t[i * Wn:(i + 1) * Wn] ** 2)) for i in range(nw)])
    yo = np.array([np.sqrt(np.mean(y[i * Wn:(i + 1) * Wn] ** 2)) for i in range(nw)])
    m = xi > 1e-4
    ax[1, 0].loglog(xi[m], to[m], ".", ms=3, alpha=.4, label="NAM reference"); ax[1, 0].loglog(xi[m], yo[m], ".", ms=3, alpha=.4, label="compact model")
    ax[1, 0].set_title("Level transfer (50 ms RMS windows)"); ax[1, 0].set_xlabel("input RMS"); ax[1, 0].set_ylabel("output RMS"); ax[1, 0].legend(); ax[1, 0].grid(alpha=.3, which="both")
    # error spectrum
    e = y - t
    fe, Le = ltas(e)
    ax[1, 1].semilogx(f[1:], smooth_oct(f, Lt)[1:], label="reference", lw=2); ax[1, 1].semilogx(f[1:], smooth_oct(fe, Le)[1:], label="error (model - reference)", lw=1.2, color="C3")
    ax[1, 1].set_xlim(40, 20000); ax[1, 1].set_title("Residual spectrum vs. signal"); ax[1, 1].legend(); ax[1, 1].grid(alpha=.3); ax[1, 1].set_xlabel("Hz")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out_png, dpi=110); plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--pred"); ap.add_argument("--title"); ap.add_argument("--out")
    a = ap.parse_args(); make_report(a.data, a.pred, a.title, a.out)
