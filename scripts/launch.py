"""Start several training runs in parallel, each with its own log file.

Usage:  python scripts/launch.py configs/baseline_her.yaml:0,1,2 configs/baseline_noher.yaml:0
        python scripts/launch.py --max-hours 11 configs/tqc_baseline_her.yaml:0,1,2   (stops cleanly in time, e.g. on Kaggle)
"""
import argparse, os, signal, subprocess, sys, time

p = argparse.ArgumentParser()
p.add_argument("specs", nargs="+", help="config.yaml:seed,seed,...")
p.add_argument("--max-hours", type=float, default=None)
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


t0 = time.time()
try:
    while any(pr.poll() is None for pr in procs):
        if a.max_hours and time.time() - t0 > a.max_hours * 3600:
            print(f"Reached --max-hours {a.max_hours}; stopping runs.", flush=True)
            stop_all()
            break
        time.sleep(30)
except KeyboardInterrupt:
    stop_all()
print("All runs finished.", flush=True)
