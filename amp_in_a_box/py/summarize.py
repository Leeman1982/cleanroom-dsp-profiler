"""Markdown results table: every preset, C++ engine (no AA and ADAA1) vs the NAM reference on the held-out test set."""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from amp_model import np_metrics
from verify_cpp import run_cpp, advance

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir"); ap.add_argument("--presets", help="comma list name=capture_tag e.g. up_rock=Up_Mode_Rock")
    ap.add_argument("--suffix", default="", help="preset name suffix, e.g. _lite")
    ap.add_argument("--mcu"); ap.add_argument("--work"); ap.add_argument("--n-stages", type=float, required=True)
    a = ap.parse_args()
    rows = []
    for pair in a.presets.split(","):
        name, tag = pair.split("=")
        d = np.load(os.path.join(a.data_dir, tag + ".npz")); x, t = d["xte"], d["yte"]
        hdr = os.path.join(a.mcu, "presets", name + a.suffix + ".h")
        r = [name + a.suffix]
        for aa in (0, 1):
            y, msg = run_cpp(hdr, name + a.suffix, x, aa, a.work, a.mcu)
            if aa: y = advance(y, 0.5 * a.n_stages)
            n = min(len(y), len(t)); m = np_metrics(y[:n], t[:n])
            r += [m["esr_db"], m["corr"], m["band3_db"], m["rms_delta_db"]]
        rows.append(r)
    print("| preset | ESR no-AA | corr | 1/3-oct err | ESR ADAA1 | corr | 1/3-oct err | RMS delta (ADAA1) |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print("| %s | %.1f dB | %.4f | %.2f dB | %.1f dB | %.4f | %.2f dB | %+.2f dB |" % (r[0], r[1], r[2], r[3], r[5], r[6], r[7], r[8]))
