# Validating the panda-gym baseline (Gallouédec et al., 2021) on PandaPush

![PandaPush reproduction](../figures/pandapush_reproduction.png)

## 1. What the paper claims

- Section 4: DDPG+HER reaches **100 % success on Push after 3×10⁴ timesteps** (Reach 10⁴; Slide and
  PickAndPlace ~50 % after 6×10⁵ and 1.6×10⁶; Stack ~0).
- "The learning has been distributed on 8 CPU cores", trajectories go to "a common replay buffer", and
  "the horizontal axis corresponds to the total number of interaction with the environment".
- 21 seeds, median and IQR, 80 test episodes. Hyperparameters (Table 1) are the OpenAI Baselines HER defaults.

## 2. Which code they used

- `github.com/qgallouedec/baselines`, branch **`for-paper`** (last commit 28 Jun 2021). DDPG is the
  **unchanged OpenAI Baselines `her` module**; the branch only adds `her_td3` and `her_sac`.
- Environment: panda-gym **v1** (PandaPush-v1: block mass 2 kg, friction 0.5, episodes always 50 steps).
- How to run it today: `external/README.md` (Python 3.7, TensorFlow 1.15, gym 0.15.7, panda-gym 1.1.1).

## 3. What the code actually does (read from `baselines/her/her.py`)

| Quantity | Value in the code |
|---|---|
| One epoch | 50 cycles × `num_env` episodes × 50 steps |
| Per cycle | 40 gradient steps (batch 256), then **one** soft target update (polyak 0.95) |
| Test | 10 rollouts × `num_env` envs = **80 test episodes** with 8 envs (matches the paper) |
| `--num_timesteps` | `n_epochs = total_timesteps // n_cycles // T // rollout_batch_size`: **never divided by the number of MPI workers**, so under `mpirun -np 8` it counts steps **per worker** |
| MPI workers | each keeps its **own** replay buffer; gradients averaged (effective batch 8 × 256 = 2048) |

## 4. Results (seed 0 unless stated; single seeds, so treat as indicative)

**Authors' code, PandaPush-v1** (panel a; 80 test episodes per point, one point per 20k steps):

| Setup | Success at 40k | at 240k | First ≥ 90 % |
|---|---|---|---|
| 1 process, 8 envs, batch 256 | 7.5 % | 19 % | not by 400k (61 % at 400k) |
| same, batch 2048 (stands in for 8 MPI workers' averaged gradients) | 7.5 % | 95 % | **220k**; 100 % at 320k |

**Our Stable-Baselines3 port, PandaPush-v3** (panel b; 20 eval episodes per point):

| Variant | Result |
|---|---|
| Plain SB3 DDPG/SAC + HER, and with Baselines' tricks (random actions, action L2, clipped targets, normaliser, 2 kg block) | flat at 5–20 % up to 60–110k (runs stopped by session limits) |
| **+ target networks updated once per 40-step cycle (as Baselines)**, seeds 0 and 1 | ≥ 90 % first at 280k and 210k |
| same but target updated every gradient step (SB3 default), seed 0 | 35–45 % at 300k |

## 5. Does the calculation match?

- **The paper's 3×10⁴ is not reproducible as "total steps".** With 8 envs the code tests only every 20k
  steps, and the authors' own code is at 7.5 % after 40k total steps in both setups.
- **It matches if the x-axis is steps per MPI worker.** 3×10⁴ per worker × 8 workers = 2.4×10⁵ total, where
  the authors' code (MPI-equivalent batch) is at 95 %, reaching 100 % by 3.2×10⁵. This fits the code: under
  `mpirun`, `--num_timesteps` is per worker. Likely the paper's axis is per worker, despite its caption (not
  confirmed by the authors).
- **Our SB3 port reproduces the authors' code** to the same order (≥ 90 % at 2–3×10⁵ total steps), once the
  target-network schedule matches Baselines. Plain SB3 moves the target by τ = 0.05 after *every* gradient
  step, i.e. ~40× faster than Baselines with the same τ; that alone roughly halves the learning speed here.

## 6. Differences that remain between their runs and ours

1. panda-gym v1 (2 kg block) vs v3 (1 kg block); our runs disable v3's terminate-on-success to match v1.
2. One process with 8 envs (`batch 2048` emulates MPI averaging; buffers are shared, not per worker).
3. SB3/PyTorch vs Baselines/TensorFlow 1.15; SB3's VecNormalize updates statistics from real goals only.
4. 1–2 seeds and 20 eval episodes (ours) vs 21 seeds and 80 test episodes (paper).
