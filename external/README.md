# Running the panda-gym authors' own training code

The panda-gym paper (Gallouédec et al., 2021) trained DDPG+HER with **OpenAI Baselines' HER code**, from the
`for-paper` branch of `github.com/qgallouedec/baselines` (DDPG is unmodified Baselines `her`; the branch only adds
`her_td3` and `her_sac`). This folder holds what is needed to run that code today, so our Stable-Baselines3
results can be compared against the original implementation on the original environment (PandaPush-v1).

## What we found in that code

- `baselines/her/her.py`: `n_epochs = total_timesteps // n_cycles // T // rollout_batch_size`, and
  `rollout_batch_size = env.num_envs`. One epoch = 50 cycles x num_env episodes; each cycle does 40 gradient steps
  and **one** soft target update (`policy.update_target_net()`, polyak 0.95).
- With `--num_env=8` in one process: 1 epoch = 400 episodes = 20,000 env steps, and the test uses
  10 x 8 = **80 test episodes**, matching the paper's "80 test episodes".
- Under `mpirun -np 8`, `--num_timesteps` counts **per worker** (it is never divided by the number of MPI workers),
  each worker keeps its own replay buffer, and gradients are averaged (effective batch 8 x 256 = 2048).
  `HER_BATCH=2048` below emulates that averaging in one process.

## Setup (Linux; Python 3.7 is required for TensorFlow 1.15)

```bash
# Python 3.7 (python-build-standalone) -> venv
curl -L -o py37.tar.zst https://github.com/indygreg/python-build-standalone/releases/download/20200822/cpython-3.7.9-x86_64-unknown-linux-gnu-pgo-20200823T0036.tar.zst
mkdir py37 && zstd -dc py37.tar.zst | tar -x -C py37
py37/python/install/bin/python3 -m venv v37
v37/bin/pip install "pip<24"
v37/bin/pip install "tensorflow==1.15.5" "gym==0.15.7" "numpy<1.19" "protobuf<3.21" pybullet==3.1.7 \
    panda-gym==1.1.1 scipy tqdm joblib cloudpickle click "opencv-python-headless<4.7"
git clone -b for-paper https://github.com/qgallouedec/baselines.git fp
v37/bin/pip install --no-deps -e fp
```

`mpi4py` needs a system MPI. For single-process runs, `mpi4py_stub/` is a stand-in (size 1, rank 0, every
collective is the identity), which makes the code behave exactly as `mpirun -np 1`. Put its parent on PYTHONPATH
(copy the folder to `stub/mpi4py`).

## Run

```bash
OPENAI_LOGDIR=runs/ddpg_push_v1_s0 OPENAI_LOG_FORMAT=csv,stdout PYTHONPATH=stub \
  v37/bin/python -u run_authors.py --alg=her --env=PandaPush-v1 --num_timesteps=400000 --num_env=8 --seed=0
# effective batch of 8 MPI workers:
HER_BATCH=2048 OPENAI_LOGDIR=runs/ddpg_push_v1_b2048_s0 ... (same command)
```

`progress.csv` has one row per epoch; total env steps = (epoch + 1) x 20,000.
