"""Run Corrado & Hanna's train.py for several experiments x seeds, in parallel, one CPU core each.

Usage:
  python external/corrado2024/launch.py --work corrado2024_work --runs external/corrado2024/runs.txt \
      --names no_da translate_goal --seeds 0 1 2 --parallel 4 --max-hours 11

Results: <work>/results/PandaPush-v3/<name>/ddpg/run_<seed>/evaluations.npz (written after every evaluation,
so a run stopped early still keeps its curve). Logs: <work>/logs/<name>_s<seed>.log
"""
import argparse, os, shlex, subprocess, sys, time
from pathlib import Path

COMMON = "--algo ddpg --env PandaPush-v3 -n 600000 --eval-episodes 80 --device cpu"

def read_runs(path):
    runs = {}
    for line in Path(path).read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            name, extra = line.split("|", 1)
            runs[name.strip()] = extra.strip()
    return runs

def latest(npz):
    try:
        import numpy as np
        d = np.load(npz)
        return int(d["timesteps"][-1]), float(d["successes"][-1].mean())
    except Exception:
        return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="corrado2024_work")
    ap.add_argument("--runs", default=str(Path(__file__).with_name("runs.txt")))
    ap.add_argument("--names", nargs="+", default=[])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--pairs", nargs="+", default=[], help="explicit runs as arm:seed (instead of names x seeds)")
    ap.add_argument("--parallel", type=int, default=os.cpu_count())
    ap.add_argument("--max-hours", type=float, default=11.0)
    ap.add_argument("--steps", type=int, default=None, help="override -n (e.g. 6000 for a smoke test)")
    ap.add_argument("--report-minutes", type=float, default=30)
    a = ap.parse_args()

    work = Path(a.work).resolve()
    py, rl = work / "venv/bin/python", work / "uda/augment/rl"
    runs = read_runs(a.runs)
    common = COMMON if a.steps is None else COMMON.replace("-n 600000", f"-n {a.steps}")
    (work / "logs").mkdir(parents=True, exist_ok=True)
    queue = [(n, s) for n in a.names for s in a.seeds] + [(p.split(":")[0], int(p.split(":")[1])) for p in a.pairs]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    running, t0, last_report = {}, time.time(), 0.0

    while queue or running:
        while queue and len(running) < a.parallel:
            name, seed = queue.pop(0)
            cmd = (f"{py} -u train.py {common} {runs[name]} --seed {seed} --run-id {seed} "
                   f"-exp {name} -f {work / 'results'}")
            log = open(work / "logs" / f"{name}_s{seed}.log", "w")
            print(f"[start] {name} seed {seed}: {cmd}", flush=True)
            running[(name, seed)] = (subprocess.Popen(shlex.split(cmd), cwd=rl, stdout=log, stderr=subprocess.STDOUT, env=env), log)
        for key, (p, log) in list(running.items()):
            if p.poll() is not None:
                log.close(); del running[key]
                print(f"[done] {key[0]} seed {key[1]} exit {p.returncode}", flush=True)
        hours = (time.time() - t0) / 3600
        if hours - last_report >= a.report_minutes / 60:
            last_report = hours
            for (name, seed) in running:
                hits = sorted(work.glob(f"results/Panda*-v3/{name}/ddpg/run_{seed}/evaluations.npz"))
                st = latest(hits[0]) if hits else None
                print(f"[{hours:.1f} h] {name} s{seed}: " + (f"{st[0]} steps, success {st[1]:.0%}" if st else "no eval yet"), flush=True)
        if hours > a.max_hours:
            print("[stop] time limit reached; stopping runs (their curves so far are kept)", flush=True)
            for p, log in running.values():
                p.terminate()
            break
        time.sleep(10)

if __name__ == "__main__":
    sys.exit(main())
