# Round 13 pre-registration (written 2026-12-27, committed before any round-13 session was launched)

Round 9 uses deterministic ensembles (scikit-learn MLP regressors; each copy takes one member's mean prediction). A
reviewer pointed out that MBPO's members are probabilistic: each predicts a Gaussian and MBPO **samples** from it, which
adds noise to every prediction, including on resting blocks. Round 13 (sessions R124-R131, 30 runs) repeats round 9
with probabilistic ensembles.

## Models (fixed before any RL run): `offline/train_prob_dynamics_models.py`

Same 49,732 fork transitions and splits as round 9. Five members, each a 3 x 200 ReLU MLP with a Gaussian head (mean and
log-variance of the block's x,y displacement in cm), trained by Gaussian negative log-likelihood on a bootstrap sample,
with PETS's learned soft bounds on the log-variance and early stopping on a held-out tenth of the training pool. Held-out
error as equivalent sigma (cm), one random member per prediction, **with sampling** (`offline/model_error_prob_fork.csv`):

| Training transitions | resting, out of reach | resting, near gripper | pushed |
|---|---|---|---|
| 2,000 | 0.20 | 0.22 | 0.71 |
| 10,000 | 0.22 | 0.26 | 0.77 |
| 40,000 | 0.11 | 0.32 | 0.71 |

Without sampling (member mean only) the same models give 0.10 / 0.12 / 0.62 (2k) and 0.04 / 0.13 / 0.55 (40k).

## Arms

| Arm | Augmentation | Seeds | Env steps |
|---|---|---|---|
| `mpw_a1` | next block x,y sampled from the 2k probabilistic ensemble | 0-9 | 4e5 |
| `mps_a1` | same with the 40k ensemble | 0-9 | 4e5 |
| `mpwl_a1` | 2k probabilistic ensemble + locality-consistency correction | 0-9 | 4e5 |

Unit test (`offline/test_augmentations.py`): finite predictions, rewards recomputed from the sampled position, two passes
give different samples, and the correction sets covered copies to the current position. All pre-round-13 classes give
identical next states with the same seed before and after this patch change (dump comparison).

## Scoring and tests (fixed now)

Score = mean success of the 5 evaluations nearest 1.8e5 updates; learned = score >= 0.5. Comparators: seeds 0-9 of x1,
exact TranslateGoal and the round-9 deterministic arms when available.

| ID | Comparison | Test (two-sided) | Prediction |
|---|---|---|---|
| Q1 | 2k probabilistic vs no augmentation | Fisher on learned counts | learns more often (benefit kept) |
| Q2 | 2k probabilistic + correction vs 2k probabilistic | Mann-Whitney U on scores | no clear difference |

Holm over Q1 and Q2. Reasoning: with sampling, error on resting out-of-reach blocks is 0.1-0.2 cm equivalent sigma, at
or below the 0.2 cm at which error on every copy still left 6 of 10 runs learning; error on pushes (0.7-0.8 cm) falls
where push-only error was tolerated even at 1-2.5 cm. Exploratory: 40k vs 2k; each vs exact TranslateGoal; probabilistic
vs deterministic (round 9) at the same training size.

## What would change the paper

- Q1 confirmed: sampled learned-model data keeps the benefit; the Gaussian stress test is a worst case for this task.
- Q1 not confirmed: realistic model error removes the benefit too; logged errors on the agent's own data say where.
- Q2 significant in favour of the correction: even model noise of 0.1-0.2 cm on resting blocks matters.
- Every round-13 run is reported, whatever it shows.
