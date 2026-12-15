"""Inharmonic (aliasing) energy: sine at f0 driven hard; energy away from k*f0 vs total. NAM ref vs engine (no AA / ADAA1)."""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from nam_ref import load_nam, render
from verify_cpp import run_cpp

SR = 48000

def inharm_db(y, f0):
    n = len(y); w = np.hanning(n)
    S = np.abs(np.fft.rfft(y * w)) ** 2
    f = np.fft.rfftfreq(n, 1 / SR)
    harm = np.zeros(len(f), bool)
    for k in range(1, int(24000 / f0) + 1):
        harm |= np.abs(f - k * f0) < 6 * SR / n * 2
    m = f > 40
    return 10 * np.log10(S[m & ~harm].sum() / S[m].sum())

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nam"); ap.add_argument("--header"); ap.add_argument("--name"); ap.add_argument("--work"); ap.add_argument("--mcu")
    a = ap.parse_args()
    meta, subs = load_nam(a.nam)
    print("%-30s %12s %12s %12s" % ("tone", "NAM 8ch", "engine noAA", "engine ADAA1"))
    for f0 in (331.0, 1117.0):
        for adb in (-30, -18, -8):
            n = SR * 2
            t = np.arange(n + 8192) / SR
            x = (10 ** (adb / 20) * np.sin(2 * np.pi * f0 * t)).astype(np.float32)
            yn = render(x.astype(np.float64), subs[-1])[8192:]
            r = [inharm_db(yn, f0)]
            for aa in (0, 1):
                y, _ = run_cpp(a.header, a.name, x, aa, a.work, a.mcu)
                r.append(inharm_db(y[8192:], f0))
            print("%-30s %9.1f dB %9.1f dB %9.1f dB" % ("%d Hz @ %d dBFS" % (f0, adb), *r))
