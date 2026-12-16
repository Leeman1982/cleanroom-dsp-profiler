"""Render train/test DI sets through each NAM capture (8-ch 'full' submodel = reference)."""
import sys, os, glob, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
from nam_ref import load_nam, render
from synth_di import build_dataset

def job(args):
    path, outdir, xtr, xte = args[:4]
    tag_override = args[4] if len(args) > 4 else None
    meta, subs = load_nam(path)
    sub = subs[-1]
    tag = tag_override or meta["name"].replace("Friedman Dirty Shirley ", "").replace(" Les Paul", "").replace(" ", "_")
    t = time.time()
    ytr = render(xtr.astype(np.float64), sub).astype(np.float32)
    yte = render(xte.astype(np.float64), sub).astype(np.float32)
    np.savez(os.path.join(outdir, tag + ".npz"), xtr=xtr, ytr=ytr, xte=xte, yte=yte)
    return tag, time.time() - t, float(np.std(ytr)), float(np.max(np.abs(ytr)))

if __name__ == "__main__":
    up, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    xtr = build_dataset(1, 3.0, True)
    xte = build_dataset(777, 1.5, False)
    print("train %.1fs test %.1fs" % (len(xtr) / 48000, len(xte) / 48000), "peak in", np.abs(xtr).max(), np.abs(xte).max())
    jobs = [(p, outdir, xtr, xte) for p in sorted(glob.glob(os.path.join(up, "*.nam")))]
    with Pool(4) as pool:
        for r in pool.imap_unordered(job, jobs):
            print(r, flush=True)
