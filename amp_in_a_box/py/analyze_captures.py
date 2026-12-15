"""Black-box analysis of NAM captures: freq response vs level, harmonic structure, dynamics."""
import sys, glob, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from nam_ref import load_nam, render

SR = 48000

def log_sweep(f1, f2, dur, amp):
    t = np.arange(int(dur * SR)) / SR
    L = dur / np.log(f2 / f1)
    ph = 2 * np.pi * f1 * L * (np.exp(t / L) - 1)
    return amp * np.sin(ph)

def freq_resp(sub, amp, dur=4.0, f1=20, f2=20000):
    x = log_sweep(f1, f2, dur, amp)
    pad = np.zeros(8192)
    xp = np.concatenate([pad, x, pad])
    y = render(xp, sub)
    n = len(xp)
    X = np.fft.rfft(xp, n); Y = np.fft.rfft(y, n)
    H = Y / (X + 1e-9 * np.max(np.abs(X)))
    f = np.fft.rfftfreq(n, 1 / SR)
    return f, H

def tone_stats(sub, f0, amp, dur=0.6):
    n = int(dur * SR)
    t = np.arange(n + 8192) / SR
    x = amp * np.sin(2 * np.pi * f0 * t)
    y = render(x, sub)[8192:]
    per = int(round(SR / f0)); m = (len(y) // per) * per
    y = y[:m]
    Y = np.fft.rfft(y * np.hanning(m)) / (m / 4)
    f = np.fft.rfftfreq(m, 1 / SR)
    def mag(fh):
        k = np.argmin(np.abs(f - fh)); return np.max(np.abs(Y[max(k - 2, 0):k + 3]))
    harm = [mag(f0 * h) for h in range(1, 9)]
    thd = np.sqrt(sum(h**2 for h in harm[1:])) / harm[0]
    even = np.sqrt(sum(harm[i]**2 for i in (1, 3, 5, 7))); odd = np.sqrt(sum(harm[i]**2 for i in (2, 4, 6)))
    return dict(gain_db=20 * np.log10(harm[0] / amp), thd=thd, even_over_odd_db=20 * np.log10(even / (odd + 1e-12)),
                dc=float(np.mean(y)), rms=float(np.std(y)), h=[20 * np.log10(h / harm[0] + 1e-12) for h in harm])

if __name__ == "__main__":
    up = sys.argv[1]
    for fpath in sorted(glob.glob(os.path.join(up, "*.nam"))):
        meta, subs = load_nam(fpath)
        sub = subs[-1]
        name = meta["name"].replace("Friedman Dirty Shirley ", "")
        print("\n==", name)
        for adb in (-60, -45, -30, -20, -12):
            amp = 10 ** (adb / 20)
            f, H = freq_resp(sub, amp)
            def g(fq):
                k = np.argmin(np.abs(f - fq)); return 20 * np.log10(np.abs(H[k - 3:k + 4]).mean())
            pts = [g(q) for q in (50, 100, 200, 400, 800, 1600, 3200, 5000, 8000, 12000)]
            print("  sweep %4d dBFS  gain@[50,100,200,400,800,1.6k,3.2k,5k,8k,12k] =" % adb, " ".join("%6.1f" % p for p in pts))
        for f0 in (110, 440):
            for adb in (-50, -35, -25, -15, -8):
                s = tone_stats(sub, f0, 10 ** (adb / 20))
                print("  tone %4d Hz @%4d dBFS: gain %6.1f dB THD %5.1f%% even/odd %6.1f dB dc %+.4f rms %.3f  H2..H5: %s" %
                      (f0, adb, s["gain_db"], 100 * s["thd"], s["even_over_odd_db"], s["dc"], s["rms"],
                       " ".join("%.0f" % v for v in s["h"][1:5])))
