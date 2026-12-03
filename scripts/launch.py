"""Start several training runs in parallel, each with its own log file.

Usage:  python scripts/launch.py configs/baseline_her.yaml:0,1,2 configs/baseline_noher.yaml:0
        python scripts/launch.py --max-hours 11 configs/tqc_baseline_her.yaml:0,1,2   (stops cleanly in time, e.g. on Kaggle)
"""
import argparse, os, signal, subprocess, sys, time

p = argparse.ArgumentParser()
p.add_argument("specs", nargs="+", help="config.yaml:seed,seed,...")
p.add_argument("--max-hours", type=float, default=None)
p.add_argument("--report-minutes", type=float, default=30, help="print progress this often")
a = p.parse_args()

os.makedirs("results/logs", exist_ok=True)
procs = []
for spec in a.specs:
    cfg, seeds = spec.split(":")
    for s in seeds.split(","):
        name = os.path.splitext(os.path.basename(cfg))[0]
        log = open(f"results/logs/{name}_s{s}.log", "w")
        procs.append(subprocess.Popen([sys.executable, "-u", "src/train.py", "--config", cfg, "--seed", s],
                                      stdout=log, stderr=subprocess.STDOUT))
        print(f"started {name} seed {s} (pid {procs[-1].pid}) -> results/logs/{name}_s{s}.log", flush=True)
print("Leave this window open. Ctrl+C stops all runs (results and timing are kept).", flush=True)


def stop_all():
    for pr in procs:
        if pr.poll() is None:
            if os.name == "posix":
                pr.send_signal(signal.SIGINT)  # lets each run save timing.json before exiting
            else:
                pr.terminate()
    for pr in procs:
        pr.wait()


def report():
    """Print each run's latest evaluation, so progress shows up in Kaggle's log too."""
    print(f"--- {time.strftime('%H:%M')} ({(time.time() - t0) / 3600:.1f} h in) ---", flush=True)
    for f in sorted(os.listdir("results/logs")):
        lines = open(f"results/logs/{f}", errors="ignore").read().splitlines()
        steps = [l for l in lines if l.startswith("Eval num_timesteps")]
        succ = [l for l in lines if l.startswith("Success rate")]
        if steps:
            print(f"{f[:-4]}: {steps[-1].split(',')[0].split('=')[1]} steps, {succ[-1] if succ else ''}", flush=True)
        else:
            print(f"{f[:-4]}: no evaluation yet", flush=True)


t0 = time.time()
last_report = t0
try:
    while any(pr.poll() is None for pr in procs):
        if a.max_hours and time.time() - t0 > a.max_hours * 3600:
            print(f"Reached --max-hours {a.max_hours}; stopping runs.", flush=True)
            stop_all()
            break
        if time.time() - last_report > a.report_minutes * 60:
            report()
            last_report = time.time()
        time.sleep(30)
except KeyboardInterrupt:
    stop_all()
report()
print("All runs finished.", flush=True)
