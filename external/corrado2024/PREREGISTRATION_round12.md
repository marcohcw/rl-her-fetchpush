# Round 12 pre-registration (written 2026-12-27, committed before any round-12 session was launched)

Round 12 (Kaggle sessions R119-R123, 20 runs) compares the locality-consistency correction with the simplest
alternative a reviewer asked for: **discard** the copies the correction would reset instead of correcting them.

## Arms (class `DiscardNoisyTranslateGoal` in `noisy_aug.patch`, tested in `offline/test_augmentations.py`)

| Arm | Augmentation | sigma | Seeds | Env steps |
|---|---|---|---|---|
| `d10_a1`, `d25_a1` | NoisyTranslateGoal, but a transition whose block is at rest (< 1 cm/s) and more than 10 cm from the end effector gets no augmented copy at all | 1, 2.5 cm | 0-9 | 4e5 |

Every stored copy carries the full error; there are fewer copies, so each is sampled more often (256 augmented samples
per update, as in all rounds). Unit test on 1,835 real transitions: all 1,109 covered transitions got no copy, every
other transition got one, and the kept copies carried the error. Runs log the share of transitions without a copy.

## Scoring and tests (fixed now)

Score = mean success of the 5 evaluations nearest 1.8e5 updates; learned = score >= 0.5; seeds 0-9 for comparisons.

| ID | Comparison | Test (two-sided) | Prediction |
|---|---|---|---|
| D1 | discard (d10 + d25, 20 runs) vs corrected (l10 + l25, 20 runs) | Fisher on learned counts | no directional prediction |
| D2 | discard (20) vs error on every copy (n10 + n25, 20 runs) | Fisher on learned counts | discard learns more often (removing the harmful copies helps) |

Holm over D1 and D2. Exploratory: per sigma; discard vs exact TranslateGoal and vs push-only error.

## What would change the paper

- D2 confirmed and D1 not significant: removing the copies of resting, out-of-reach blocks is what matters; replacing
  them with exact copies adds little. The correction is then one of two equivalent ways to use the prior.
- D1 significant in favour of the correction: replacing with exact copies matters (the exact copies themselves carry
  information, or the share of noisy copies in the buffer matters).
- D2 not confirmed: the copies the correction fixes are not what removes the benefit, against our mechanism.
- Every round-12 run is reported, whatever it shows.
