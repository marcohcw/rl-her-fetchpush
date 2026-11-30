"""Start several training runs in parallel, each with its own log file.

Usage:  python scripts/launch.py configs/baseline_her.yaml:0,1,2 configs/baseline_noher.yaml:0
"""
import os, subprocess, sys

os.makedirs("results/logs", exist_ok=True)
procs = []
for spec in sys.argv[1:]:
    cfg, seeds = spec.split(":")
    for s in seeds.split(","):
        name = os.path.splitext(os.path.basename(cfg))[0]
        log = open(f"results/logs/{name}_s{s}.log", "w")
        procs.append(subprocess.Popen([sys.executable, "src/train.py", "--config", cfg, "--seed", s],
                                      stdout=log, stderr=subprocess.STDOUT))
        print(f"started {name} seed {s} (pid {procs[-1].pid}) -> results/logs/{name}_s{s}.log")
print("Leave this window open. Ctrl+C stops all runs (timing is still saved).")
try:
    for pr in procs:
        pr.wait()
except KeyboardInterrupt:
    for pr in procs:
        pr.terminate()
