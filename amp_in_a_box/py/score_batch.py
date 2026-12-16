"""Export + score batch-2 presets through the C++ engine.

For each job slug: render the NAM reference test signal (cached .npz, deleted afterwards), export the preset header,
run the C++ engine (no AA and ADAA1) and compare with the NAM target.  The fitted model contains a trainable pure
delay `tau` (NOT exported: the MCU engine has no such delay), so the reference is advanced by tau (and ADAA's
0.5 sample/stage latency is removed) before scoring.  Reports one JSON per slug + a markdown table.
Usage: python -I score_batch.py jobs.tsv --work W --mcu ../mcu --out ../results/batch2
"""
import argparse, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from amp_model import np_metrics
from verify_cpp import run_cpp, advance
import export_cpp

def name_of(slug): return slug.replace("_sm57", "")

def one(slug, nam, a):
    pj = os.path.join(a.work, "runs", slug, "params.json")
    if not os.path.exists(pj): return None
    outj = os.path.join(a.out, name_of(slug) + ".json")
    if os.path.exists(outj): return json.load(open(outj))
    name = name_of(slug)
    npz = os.path.join(a.work, "data", slug + ".npz")
    if not os.path.exists(npz):
        subprocess.check_call([sys.executable, "-I", os.path.join(HERE, "make_one.py"), nam, os.path.join(a.work, "data"), "--tag", slug],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    d = np.load(npz); x, t = d["xte"], d["yte"]
    P = json.load(open(pj)); tau = P["result"].get("delay_samples", 0.0)
    b = export_cpp.build(P)
    hdr = os.path.join(a.mcu, "presets", name + ".h")
    export_cpp.write_header(b, name, hdr); export_cpp.write_knobs(b, os.path.join(a.mcu, "presets", name + "_knobs.md"))
    tt = advance(t, tau)           # engine(n) ~ target(n + tau)
    res = dict(name=name, slug=slug, tau=tau, n_biquads=len(b["bq"]), n_stages=len(b["stages"]), n_fir=0 if b["fir"] is None else len(b["fir"]),
               jax_test=P["result"]["test"])
    for aa in (0, 1):
        y, msg = run_cpp(hdr, name, x, aa, a.cppwork, a.mcu)
        if aa: y = advance(y, 0.5 * len(b["stages"]))
        n = min(len(y), len(tt)); m = np_metrics(y[:n], tt[:n])
        res["adaa" if aa else "noaa"] = m
        res["ns_per_sample"] = msg
    json.dump(res, open(outj, "w"), indent=1)
    if not a.keep_data: os.remove(npz)
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs"); ap.add_argument("--work", required=True); ap.add_argument("--mcu", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--cppwork", required=True); ap.add_argument("--keep-data", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.cppwork, exist_ok=True); os.makedirs(os.path.join(a.work, "data"), exist_ok=True)
    rows = []
    for l in open(a.jobs):
        if not l.strip(): continue
        slug, nam = l.rstrip("\n").split("\t")
        r = one(slug, nam, a)
        if r: rows.append(r); print(r["name"], "noAA %.2f ADAA %.2f" % (r["noaa"]["esr_db"], r["adaa"]["esr_db"]), flush=True)
    print("\n| preset | biquads | NL | FIR | JAX test ESR | C++ ESR (no AA) | corr | C++ ESR (ADAA1) | corr | 1/3-oct err (ADAA) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: r["noaa"]["esr_db"]):
        print("| %s | %d | %d | %d | %.1f dB | %.1f dB | %.4f | %.1f dB | %.4f | %.2f dB |" % (r["name"], r["n_biquads"], r["n_stages"], r["n_fir"],
              r["jax_test"]["esr_db"], r["noaa"]["esr_db"], r["noaa"]["corr"], r["adaa"]["esr_db"], r["adaa"]["corr"], r["adaa"]["band3_db"]))
