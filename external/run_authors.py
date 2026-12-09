# Runs the panda-gym authors' training code (qgallouedec/baselines, branch for-paper) on PandaPush-v1.
# Optional env var HER_BATCH overrides batch_size: with `mpirun -np 8` baselines averages 8 workers' gradients of
# batch 256 each, i.e. an effective batch of 2048; HER_BATCH=2048 emulates that in one process.
import os, sys
import panda_gym  # noqa: F401  registers Panda*-v1 envs (also re-imported by spawned env workers)
if __name__ == "__main__":
    from baselines.her.experiment import config
    if os.environ.get("HER_BATCH"):
        config.DEFAULT_PARAMS["batch_size"] = int(os.environ["HER_BATCH"])
        print("batch_size override:", config.DEFAULT_PARAMS["batch_size"])
    from baselines.run import main
    main(sys.argv)
