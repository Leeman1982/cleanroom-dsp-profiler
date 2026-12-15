"""Build + run the C++ engine on the held-out test input and compare with the JAX model and the NAM reference."""
import sys, os, json, subprocess, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from amp_model import np_metrics

def run_cpp(preset_h, name, x, aa, workdir, mcu_dir):
    exe = os.path.join(workdir, "test_engine_%s" % name)
    newest = max(os.path.getmtime(preset_h), os.path.getmtime(os.path.join(mcu_dir, "ampbox.hpp")), os.path.getmtime(os.path.join(mcu_dir, "test_engine.cpp")))
    if not os.path.exists(exe) or os.path.getmtime(exe) < newest:
        subprocess.check_call(["g++", "-O2", "-std=c++14", "-ffp-contract=off", '-DPRESET_HEADER="%s"' % preset_h,
                               "-DPRESET_NAME=%s" % name, "-I", mcu_dir, os.path.join(mcu_dir, "test_engine.cpp"), "-o", exe])
    fin, fout = os.path.join(workdir, "in.f32"), os.path.join(workdir, "out_%s_%d.f32" % (name, aa))
    x.astype("<f4").tofile(fin)
    r = subprocess.run([exe, fin, fout, str(aa)], capture_output=True, text=True)
    return np.fromfile(fout, dtype="<f4"), r.stderr.strip()

def advance(y, d):
    """Advance signal by d (fractional) samples using an FFT phase ramp (for scoring the ADAA latency out)."""
    n = len(y); nf = 1 << int(np.ceil(np.log2(n + 8192)))
    Y = np.fft.rfft(y, nf) * np.exp(2j * np.pi * np.fft.rfftfreq(nf) * d)
    return np.fft.irfft(Y, nf)[:n]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--header"); ap.add_argument("--name"); ap.add_argument("--jax-pred", default=None)
    ap.add_argument("--adaa-delay", type=float, default=0.0, help="0.5*n_stages"); ap.add_argument("--work", required=True); ap.add_argument("--mcu", required=True)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    d = np.load(a.data); x, t = d["xte"], d["yte"]
    for aa in (0, 1):
        y, msg = run_cpp(a.header, a.name, x, aa, a.work, a.mcu)
        if aa:
            y = advance(y, a.adaa_delay)
        n = min(len(y), len(t))
        m = np_metrics(y[:n], t[:n])
        print("C++ AA=%s vs NAM : ESR %.2f dB corr %.4f band3 %.2f dB rmsΔ %.2f dB | %s" % ("ADAA1" if aa else "none", m["esr_db"], m["corr"], m["band3_db"], m["rms_delta_db"], msg))
        if a.jax_pred and aa == 0:
            yj = np.load(a.jax_pred); n = min(len(y), len(yj))
            mj = np_metrics(y[:n], yj[:n])
            print("C++ (no AA) vs JAX FFT model: ESR %.1f dB (parity check; ~-60 dB or lower expected)" % mj["esr_db"])
