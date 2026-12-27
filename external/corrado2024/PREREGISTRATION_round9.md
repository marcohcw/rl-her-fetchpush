# Round 9 pre-registration (written 2026-12-26, committed before any round-9 session was launched)

Round 9 (Kaggle sessions R83-R90, 30 runs) replaces our Gaussian error with the error of a **real learned dynamics
model**, the main limitation left after the reviewer pass: our NoisyTranslateGoal error is constant and independent of
the state, whereas a learned model's error is not.

## Models (fixed before any RL run)

`offline/train_dynamics_models.py` collected 49,732 PandaPush-v3 transitions in the authors' panda-gym fork (random,
scripted and noisy scripted pushing) and trained MBPO-style ensembles (5 MLPs, 3 x 200 ReLU, bootstrap samples) to
predict the block's one-step x,y displacement from the observation and action. The weak model saw 2,000 training
transitions, the strong model 40,000. Their held-out error, as an equivalent sigma comparable with NoisyTranslateGoal
(random ensemble member per prediction, `offline/model_error_fork.csv`):

| Model | resting, out of reach | resting, near gripper | pushed |
|---|---|---|---|
| weak (2k) | 0.14 cm | 0.16 cm | 0.62 cm |
| strong (40k) | 0.02 cm | 0.14 cm | 0.47 cm |

On the different transitions of `offline/test_augmentations.py` (gripper driven into the block) the push error was
larger (0.74 and 0.57 cm), a first sign of distribution shift. During training, each run logs the realised error on the
agent's own data by case (`[model-error]` lines), which is part of the result.

## Runs

| Arm | Augmentation | Seeds | Env steps |
|---|---|---|---|
| `mw_a1` | TranslateGoal, next block x,y from the weak model | 0-9 | 4e5 |
| `ms_a1` | same with the strong model | 0-9 | 4e5 |
| `mwl_a1` | weak model + locality-consistency correction | 0-9 | 4e5 |

Everything else (hyperparameters, alpha = 1, evaluation) is as in rounds 1-8. Each copy uses one randomly chosen
ensemble member, as MBPO does.

## Scoring and tests (fixed now)

Score = mean success of the 5 evaluations nearest 1.8e5 updates; learned = score >= 0.5; IQM with 95% bootstrap.
Comparison conditions are the existing Push arms with all seeds available when round 9 is analysed (x1 and exact
TranslateGoal: seeds 0-19 after round 8).

| ID | Comparison | Test (two-sided) | Prediction |
|---|---|---|---|
| M1 | weak model vs no augmentation | Fisher on learned counts | weak model learns more often (benefit kept) |
| M2 | strong model vs no augmentation | Fisher on learned counts | strong model learns more often |
| M3 | weak model vs exact TranslateGoal | Mann-Whitney U on scores | no clear difference |
| M4 | weak model + correction vs weak model | Mann-Whitney U on scores | little difference |

Holm correction over M1-M4. Reasoning behind the predictions: the models' errors sit mostly on pushes (0.5-0.6 cm),
where our push-only condition kept the benefit even at 1-2.5 cm, and their errors on resting blocks (0.02-0.14 cm) are
below the 0.2 cm at which error on every copy still left 6 of 10 runs learning. If the logged errors on the agent's own
data are much larger than offline, the weak model should instead fall towards the every-copy results and the
correction should then help (M4).

## What would change the paper

- M1/M2 confirmed: Gaussian error on every copy is a worst case; a learned model's error pattern keeps the benefit.
- M1/M2 not confirmed: learned-model data harms this method too, and the logged error profile says where.
- Every round-9 run is reported, whatever it shows.

## Amendment (2026-12-27, after session R83 started and before any round-9 result was collected)

`ModelTranslateGoal` gained a `prob` option (default 0) for round 13's probabilistic ensembles. With `prob=0`, which all
round-9 arms use, it gives identical next states with the same seed before and after the change (dump comparison in
`offline/test_augmentations.py`). Round 9's models are deterministic regressors; each copy uses one member's mean
prediction, which follows MBPO's ensemble structure but not its Gaussian sampling. Round 13 adds sampled models.
