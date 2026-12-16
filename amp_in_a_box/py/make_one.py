"""
Render one capture into a train/test npz:  python make_one.py capture.nam outdir [--di-wav my_di_48k.wav]

Train set = excitation signals + synthetic guitar DI (+ your own DI clip if given, which is also what you
should do for the final fit: the model is only as good as the signal statistics it was trained on).
Test set  = separate synthetic DI (seed disjoint from train).  With --di-wav the last 40% of your clip is
put in the test set and the first 60% in the train set (no overlap).
"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "profiler"))
import numpy as np
from make_data import job
from synth_di import build_dataset

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("nam"); ap.add_argument("outdir"); ap.add_argument("--tag", default=None, help="output file stem (default derived from capture metadata)")
    ap.add_argument("--di-wav", default=None, help="48 kHz mono dry guitar DI (float/PCM wav); peak is kept as recorded")
    a = ap.parse_args()
    xtr = build_dataset(1, 3.0, True)
    xte = build_dataset(777, 1.5, False)
    if a.di_wav:
        from amp_profiler.stimulus import load_wav_mono
        di, sr = load_wav_mono(a.di_wav)
        assert sr == 48000, "resample your DI to 48 kHz first"
        cut = int(0.6 * len(di))
        xtr = np.concatenate([xtr, di[:cut].astype(np.float32)])
        xte = np.concatenate([xte, di[cut:].astype(np.float32)])
    os.makedirs(a.outdir, exist_ok=True)
    print(job((a.nam, a.outdir, xtr, xte, a.tag)), flush=True)
