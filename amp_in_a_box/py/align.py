"""
Pure-delay estimation + removal.

A mic'd cab / audio-interface chain adds a few samples of true time-of-flight that a cascade of
minimum-phase biquads cannot represent (it shows up as a near-zero waveform correlation on clean
captures).  We estimate it from the excess phase (measured response vs the minimum-phase response implied by
its own magnitude), then *advance the target* by that amount (fractional, FFT phase ramp) so the fitted
model needs no delay at all (and the pedal adds no latency).
"""
import numpy as np

SR = 48000


def _welch_H(x, y, n=8192):
    w = np.hanning(n); hop = n // 2
    nfr = (len(x) - n) // hop
    Sxx = np.zeros(n // 2 + 1); Syy = np.zeros(n // 2 + 1); Sxy = np.zeros(n // 2 + 1, complex)
    for i in range(nfr):
        X = np.fft.rfft(x[i * hop:i * hop + n] * w); Y = np.fft.rfft(y[i * hop:i * hop + n] * w)
        Sxx += np.abs(X) ** 2; Syy += np.abs(Y) ** 2; Sxy += np.conj(X) * Y
    H = Sxy / (Sxx + 1e-20)
    coh = np.abs(Sxy) ** 2 / (Sxx * Syy + 1e-30)
    return H, coh


def estimate_delay(x, y, fmin=120.0, fmax=4000.0, max_delay=80.0):
    """Returns pure delay in samples (fractional). y(n) ~ (h_minphase * x)(n - tau)."""
    n = 8192
    H, coh = _welch_H(np.asarray(x, np.float64), np.asarray(y, np.float64), n)
    mag = np.abs(H) + 1e-12
    # minimum phase from magnitude (cepstral folding)
    full = np.concatenate([np.log(mag), np.log(mag[-2:0:-1])])
    c = np.fft.ifft(full).real
    fold = np.zeros_like(c); fold[0] = c[0]; fold[1:n // 2] = 2 * c[1:n // 2]; fold[n // 2] = c[n // 2]
    Hmin = np.exp(np.fft.fft(fold)[: n // 2 + 1])
    excess = H * np.conj(Hmin) / (np.abs(Hmin) ** 2 + 1e-20)     # ~ e^{-j w tau}
    f = np.fft.rfftfreq(n, 1 / SR)
    m = (f >= fmin) & (f <= fmax)
    wgt = (coh[m] ** 2) * mag[m]
    wgt = wgt / (wgt.sum() + 1e-20)
    ph = excess[m] / (np.abs(excess[m]) + 1e-20)
    om = 2 * np.pi * f[m] / SR
    taus = np.arange(0.0, max_delay, 0.05)
    score = np.abs((wgt[None, :] * ph[None, :] * np.exp(1j * om[None, :] * taus[:, None])).sum(1))
    k = int(np.argmax(score))
    fine = np.arange(max(0, taus[k] - 0.1), taus[k] + 0.1, 0.005)
    sc = np.abs((wgt[None, :] * ph[None, :] * np.exp(1j * om[None, :] * fine[:, None])).sum(1))
    return float(fine[int(np.argmax(sc))]), float(score[k])


def advance(y, tau):
    """Advance signal by tau (fractional) samples: out(n) = y(n + tau)."""
    n = len(y); nf = 1 << int(np.ceil(np.log2(n + 4096)))
    Y = np.fft.rfft(np.asarray(y, np.float64), nf) * np.exp(2j * np.pi * np.fft.rfftfreq(nf) * tau)
    return np.fft.irfft(Y, nf)[:n].astype(np.float32)
