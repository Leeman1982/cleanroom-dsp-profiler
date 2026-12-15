"""
Copyright-free procedural electric-guitar DI generator + system-ID excitation signals.

Richer than the repo's demo DI: random chords/strums/single notes/palm mutes/bends/vibrato,
per-note velocity and decay (so every note sweeps through many input levels as it rings out),
pluck-position comb filtering, pick-noise transient and a resonant pickup low-pass.
Everything is seeded -> train/test splits are reproducible and disjoint by seed.
"""
from __future__ import annotations

import numpy as np

SR = 48000


def _biquad_lp_res(x, fc, q, sr=SR):
    """RBJ resonant low-pass (pickup L-C resonance model), direct form, vectorised via loop-free FFT."""
    w0 = 2 * np.pi * fc / sr
    al = np.sin(w0) / (2 * q)
    cw = np.cos(w0)
    b = np.array([(1 - cw) / 2, 1 - cw, (1 - cw) / 2])
    a = np.array([1 + al, -2 * cw, 1 - al])
    n = len(x)
    nf = 1 << int(np.ceil(np.log2(n + 4096)))
    w = np.exp(-1j * 2 * np.pi * np.arange(nf // 2 + 1) / nf)
    H = (b[0] + b[1] * w + b[2] * w**2) / (a[0] + a[1] * w + a[2] * w**2)
    return np.fft.irfft(np.fft.rfft(x, nf) * H, nf)[:n]


def guitar_di(duration_s: float, seed: int, peak: float = 0.3, style: str = "mixed") -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_total = int(duration_s * SR)
    out = np.zeros(n_total + SR)
    # scale degrees (minor pentatonic / natural minor / major) over E2..E5 range
    roots = 82.41 * 2 ** (rng.integers(0, 12, 1)[0] / 12.0)
    scale = np.array([0, 3, 5, 7, 10, 12, 15, 17, 19, 22, 24, 27], dtype=float)
    if rng.random() < 0.3:
        scale = np.array([0, 2, 4, 5, 7, 9, 11, 12, 14, 16, 17, 19], dtype=float)
    t_cursor = 0.05
    while t_cursor < duration_s - 0.4:
        kind = rng.choice(["note", "power", "chord", "dstop", "mute", "run"],
                          p=[0.25, 0.22, 0.2, 0.08, 0.15, 0.10] if style == "mixed" else
                          {"lead": [0.7, 0.0, 0.0, 0.1, 0.0, 0.2], "rhythm": [0.05, 0.4, 0.3, 0.05, 0.2, 0.0]}[style])
        vel = float(np.clip(rng.lognormal(-0.25, 0.45), 0.12, 1.4))
        deg = int(rng.integers(0, 8))
        f_root = roots * 2 ** (scale[deg] / 12.0)
        while f_root > 700:
            f_root /= 2
        dur = float(rng.uniform(0.15, 1.6)) if kind != "mute" else float(rng.uniform(0.08, 0.22))
        decay = float(rng.uniform(0.12, 0.7)) * (0.25 if kind == "mute" else 1.0) * (1.8 if rng.random() < 0.15 else 1)
        if kind == "note":
            notes = [f_root * (2 if rng.random() < 0.3 else 1)]
        elif kind in ("power", "mute"):
            notes = [f_root, f_root * 2 ** (7 / 12), f_root * 2]
        elif kind == "chord":
            third = 3 if rng.random() < 0.5 else 4
            notes = [f_root, f_root * 2 ** (7 / 12), f_root * 2, f_root * 2 ** ((12 + third) / 12), f_root * 2 ** (19 / 12)]
        elif kind == "dstop":
            notes = [f_root * 2, f_root * 2 ** (rng.choice([3, 4, 5, 7]) / 12) * 2]
        else:  # run of fast notes
            n_run = int(rng.integers(3, 8))
            for i in range(n_run):
                f = roots * 2 ** (scale[int(rng.integers(0, 12))] / 12.0)
                while f > 1000:
                    f /= 2
                _add_note(out, [f], t_cursor + i * 0.11, 0.18, float(vel * rng.uniform(0.6, 1.0)), 0.1, rng, 0.0)
            t_cursor += n_run * 0.11 + float(rng.uniform(0.05, 0.3))
            continue
        strum = 0.0 if len(notes) == 1 else float(rng.uniform(0.004, 0.02))
        order = notes if rng.random() < 0.7 else notes[::-1]
        for j, f in enumerate(order):
            _add_note(out, [f], t_cursor + j * strum, dur, vel * float(rng.uniform(0.85, 1.0)), decay, rng,
                      bend=float(rng.choice([0.0, 0.0, 0.0, 0.5, 1.0, 2.0])) if kind == "note" else 0.0,
                      vib=float(rng.uniform(0, 1)) if kind == "note" and dur > 0.6 else 0.0,
                      mute=(kind == "mute"))
        t_cursor += float(rng.uniform(0.18, 1.2)) * (0.6 if kind == "mute" else 1.0)
    x = out[:n_total]
    # pickup: resonant low-pass + a little low cut
    fc = rng.uniform(3200, 5200)
    x = _biquad_lp_res(x, fc, rng.uniform(0.9, 2.0))
    pk = np.max(np.abs(x)) + 1e-12
    return (x * (peak / pk)).astype(np.float32)


def _add_note(out, freqs, t0, dur, vel, decay, rng, bend=0.0, vib=0.0, mute=False):
    i0 = int(t0 * SR)
    n = int(min(dur + 2.5 * decay, 3.0) * SR)
    n = min(n, len(out) - i0)
    if n <= 64:
        return
    t = np.arange(n) / SR
    pos = rng.uniform(0.1, 0.28)  # pluck position (fraction of string) -> harmonic comb
    f0 = freqs[0]
    f_inst = f0 * np.ones(n)
    if bend:
        f_inst *= 2 ** ((bend / 12.0) * np.clip(t / 0.18, 0, 1))
    if vib:
        f_inst *= 2 ** ((0.25 * vib / 12.0) * np.sin(2 * np.pi * 5.5 * t) * np.clip((t - 0.2) / 0.3, 0, 1))
    ph = 2 * np.pi * np.cumsum(f_inst) / SR
    sig = np.zeros(n)
    nh = int(min(24, 0.45 * SR / f0))
    for h in range(1, nh + 1):
        B = 1.2e-4
        inh = np.sqrt(1 + B * h * h)
        amp = abs(np.sin(np.pi * h * pos)) / h ** (0.9 if not mute else 1.4)
        tau = decay / (1 + 0.45 * (h - 1)) * (0.5 if mute else 1.0)
        sig += amp * np.exp(-t / max(tau, 1e-3)) * np.sin(h * inh * ph + rng.uniform(0, 6.28))
    # note-off (hand mute) and attack
    rel = np.where(t < dur, 1.0, np.exp(-(t - dur) / 0.03))
    att = np.minimum(t / 0.0012, 1.0)
    sig *= rel * att
    # pick noise
    nz = rng.normal(0, 1, n) * np.exp(-t / 0.0025) * 0.35
    sig += nz
    out[i0:i0 + n] += vel * sig * 0.3


def pink_noise(n, seed):
    rng = np.random.default_rng(seed)
    X = np.fft.rfft(rng.normal(size=n))
    f = np.maximum(np.arange(len(X)), 1)
    X /= np.sqrt(f)
    y = np.fft.irfft(X, n)
    return y / (np.std(y) + 1e-12)


def log_sweep(f1, f2, dur, amp):
    t = np.arange(int(dur * SR)) / SR
    L = dur / np.log(f2 / f1)
    ph = 2 * np.pi * f1 * L * (np.exp(t / L) - 1)
    w = np.ones_like(t)
    k = int(0.01 * SR)
    w[:k] = 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    w[-k:] = w[:k][::-1]
    return (amp * np.sin(ph) * w).astype(np.float32)


def excitation_set(seed: int = 0) -> np.ndarray:
    """System-ID excitation: swept sines + amplitude-stepped pink-noise bursts + stepped tone bursts."""
    rng = np.random.default_rng(seed)
    parts = []
    for adb in (-40, -28, -18, -9):
        parts.append(log_sweep(30, 12000, 2.0, 10 ** (adb / 20)))
        parts.append(np.zeros(2400, np.float32))
    for adb in (-42, -34, -26, -18, -10, -4):
        nz = pink_noise(int(1.0 * SR), seed + int(-adb))
        g = np.sin(np.pi * np.arange(len(nz)) / len(nz)) ** 0.5
        parts.append((nz * g * 10 ** (adb / 20) * 0.5).astype(np.float32))
        parts.append(np.zeros(2400, np.float32))
    for f0 in (82, 110, 196, 330, 660, 1320):
        for adb in (-34, -20, -8):
            n = int(0.18 * SR)
            t = np.arange(n) / SR
            parts.append((10 ** (adb / 20) * np.sin(2 * np.pi * f0 * t) * np.clip(np.sin(np.pi * t / t[-1]), 0, 1) ** 0.5).astype(np.float32))
            parts.append(np.zeros(1200, np.float32))
    return np.concatenate(parts)


def build_dataset(seed_base: int, minutes: float, with_excitation: bool) -> np.ndarray:
    """Concatenate guitar DI clips at random peak levels (-24 .. -1.5 dBFS) with varied styles."""
    rng = np.random.default_rng(seed_base)
    clips = []
    total = 0.0
    k = 0
    while total < minutes * 60:
        dur = float(rng.uniform(6, 12))
        peak_db = float(rng.uniform(-24, -1.5))
        style = str(rng.choice(["mixed", "lead", "rhythm"]))
        clips.append(guitar_di(dur, seed_base * 1000 + k, 10 ** (peak_db / 20), style))
        clips.append(np.zeros(4800, np.float32))
        total += dur + 0.1
        k += 1
    x = np.concatenate(clips)
    if with_excitation:
        x = np.concatenate([excitation_set(seed_base), x])
    return x.astype(np.float32)
