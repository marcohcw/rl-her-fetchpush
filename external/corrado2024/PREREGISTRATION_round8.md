# Round 8 pre-registration (written 2026-12-26, committed before any round-8 session was launched)

Round 8 adds 63 runs (Kaggle sessions R56-R82 in `kaggle_corrado2024.ipynb`). This file fixes, before any result
exists, what each run is for, how it will be scored and which tests count as confirmatory. The git commit that adds
this file is earlier than every round-8 result commit made by the scheduler, which is the evidence for that.

## Why these runs

A reviewer pass on the draft (rounds 1-7, 193 runs) raised three points that more runs can answer:

1. **Only one task.** The Slide pilot had 2-3 seeds per condition. Slide is the one other panda-gym task in Fig. 3 of
   Corrado & Hanna that fits our error model (a position error on an object) and tests something new: the puck keeps
   sliding after it is struck, so the "at rest" condition of the correction matters.
2. **An unexplained exploratory result.** At sigma = 1 cm, corrected runs were more consistent than exact augmentation
   (10/10 vs 7/10 learned; MWU p = 0.023) and learned more often than push-only error (10/10 vs 5/10; p = 0.033),
   although they keep error on copies near the gripper. Those tests were chosen after seeing seeds 0-9, so they are
   repeated here on new seeds 10-19.
3. **Reference conditions with fewer seeds.** x2 policy data had 7 seeds; x1 and TranslateGoal are taken to 20 seeds
   for a tighter reproduction.

## Runs

| Task | Conditions (runs.txt arm) | New seeds | Env steps |
|---|---|---|---|
| PandaSlide-v3 | no augmentation (`s_x1`), exact TranslateGoal (`s_tg`) | 3-9 | 8e5 (as in the pilot) |
| PandaSlide-v3 | 1 cm error on every copy (`s_n10`), same + correction (`s_l10`) | 2-9 | 8e5 |
| PandaPush-v3 | `no_da`, `translate_goal`, `l10_a1` (1 cm + correction), `m10_a1` (1 cm, pushes only) | 10-19 | 4e5 |
| PandaPush-v3 | `x2_policy` | 7-9 | 6e5 (= 1.2e6 env steps, data factor 2) |

Hyperparameters, code (commit of this file) and evaluation (80 episodes every 1e4 env steps) are unchanged.

## Scoring (fixed now)

- **Push:** score = mean success of the 5 evaluations nearest 1.8e5 gradient updates, as in the paper.
- **Slide:** score = mean success of the 5 evaluations nearest **3.0e5** updates (Slide learns more slowly; every
  pilot run reached at least 3.75e5 updates). Scores at 1.8e5 are reported as well, as secondary.
- Summary per condition: interquartile mean (IQM) with 95% percentile bootstrap over seeds.
- "Learned" = score >= 0.5 (reported, but on Slide the no-augmentation runs also pass 0.5, so Slide tests use scores).

## Confirmatory tests (two-sided; Holm correction over these four)

| ID | Comparison | Seeds | Test | Prediction |
|---|---|---|---|---|
| P1 | Push: 1 cm + correction vs exact TranslateGoal | 10-19 only | Mann-Whitney U on scores | none stated: tests whether the round-1-7 advantage replicates |
| P2 | Push: 1 cm + correction vs 1 cm push-only | 10-19 only | Mann-Whitney U on scores | corrected higher, if leftover error near the gripper helps |
| S1 | Slide: exact TranslateGoal vs no augmentation | 0-9 | Mann-Whitney U on scores | exact higher (reproduces the Slide panel of [1]) |
| S2 | Slide: 1 cm + correction vs 1 cm on every copy | 0-9 | Mann-Whitney U on scores | corrected higher |

Fisher's exact test on learned counts is reported beside P1 and P2.

## Descriptive and exploratory (no correction, not used for claims)

- Slide: 1 cm on every copy vs no augmentation. Expected direction is uncertain: the typical puck step (median
  2.7 cm in our simulator check) is larger than a block push (1.5 cm), so a 1 cm error is a smaller fraction of real
  motion and may do less harm than on Push. The rule covers fewer Slide steps (34% vs 48%).
- Slide: the same tests on the new seeds only (sensitivity check, since the pilot seeds were seen).
- Push, seeds 0-19 pooled: x1 vs TranslateGoal vs x2 policy data (reproduction), and P1/P2 pooled.
- Push x2 policy data to 10 seeds: reference only, no test.

## What would change the paper

- If P1/P2 do not replicate, the exploratory claim of rounds 1-7 is dropped and reported as not replicated.
- If S1 fails, the Slide reproduction is reported as not matching [1]. If S2 fails, the correction is reported as not
  helping on Slide, with the coverage of the rule as a possible reason.
- Every round-8 run is reported, whatever it shows.

## Amendment (2026-12-26, before any round-8 result had been collected)

Round-8 sessions launched after commit b0d856b use a `noisy_aug.patch` that also contains the round-9 class
`ModelTranslateGoal`. The classes used in round 8 are unchanged (`offline/test_augmentations.py` checks each of them on
real transitions), so the change does not affect any round-8 run. Session R83 (round 9) was queued among the round-8
sessions as an early check of the new code; it is not part of round 8.

## Amendment 2 (2026-12-27, before any round-8 result had been collected)

Round-8 sessions launched after the round-10 commit use a `noisy_aug.patch` that adds two round-10 classes and logging
lines to `MovingNoisyTranslateGoal` and `LocalityCorrectedNoisyTranslateGoal`. With the same random seed these classes
produce identical next states before and after the change (`offline/test_augmentations.py`, dump comparison), so no
round-8 run is affected; the later Push sessions (R61+) will log the push share and how often the correction rule is
wrong on the agent's own data. Round-10 sessions R91-R105 are queued before R61 because they test the main design
objection to the round-1-7 claims.

## Note on the analysis (2026-12-30, written after the Push results had been read)

- P1, P2 and the 20-seed baselines were computed on 30 December, when all their seeds had finished but the PandaSlide runs
  (S1, S2) and seeds 7-9 of `x2_policy` had not. The plan did not say whether to wait. The number of seeds was fixed in advance and
  complete, so the Push results could not influence when their runs stopped.
- The Holm correction runs over four tests, two of which are not known yet. An adjusted p-value of P1 or P2 is at most four times
  the raw one whatever S1 and S2 give; `controls.txt` quotes that bound.
- Result: P1 (p = 0.85) and P2 (p = 0.12) are not significant even before correction. As planned above, the exploratory claims of
  rounds 1-7 are dropped and reported as not replicated.
