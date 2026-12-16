"""
Batch pipeline: render -> multi-start fit -> export header for many captures, N parallel single-core workers.

  python -I batch.py jobs.tsv --work /path/work --workers 4 [--struct five_mix2_nosag] [--steps 1500]

jobs.tsv: slug <TAB> path/to/capture.nam      (slug becomes the preset name, e.g. bogner_cookie_lead_sm57)
Resumable: a job whose <work>/runs/<slug>/params.json exists is skipped.
"""
import argparse, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))

def run(job, a):
    slug, nam = job
    runs = os.path.join(a.work, "runs", slug); data = os.path.join(a.work, "data")
    if os.path.exists(os.path.join(runs, "params.json")):
        return slug, "skipped (done)"
    os.makedirs(runs, exist_ok=True); os.makedirs(data, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    t = time.time()
    log = open(os.path.join(a.work, "logs", slug + ".log"), "w")
    py = sys.executable
    npz = os.path.join(data, slug + ".npz")
    if not os.path.exists(npz):
        subprocess.check_call([py, "-I", os.path.join(HERE, "make_one.py"), nam, data, "--tag", slug], stdout=log, stderr=log, env=env)
    subprocess.check_call([py, "-I", os.path.join(HERE, "fit.py"), "--data", npz, "--out", runs, "--struct", a.struct,
                           "--starts", str(a.starts), "--start-steps", "250", "--steps", str(a.steps), "--seed", str(a.seed), "--final-eval"],
                          stdout=log, stderr=log, env=env)
    if a.delete_data:
        os.remove(npz)
    return slug, "done in %.0f s" % (time.time() - t)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs"); ap.add_argument("--work", required=True); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--struct", default="five_mix2_nosag"); ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--starts", type=int, default=8); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--delete-data", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.work, "logs"), exist_ok=True)
    jobs = [tuple(l.rstrip("\n").split("\t")) for l in open(a.jobs) if l.strip()]
    with ThreadPoolExecutor(a.workers) as ex:
        for slug, msg in ex.map(lambda j: run(j, a), jobs):
            print(time.strftime("%H:%M:%S"), slug, msg, flush=True)
