# Round 11 pre-registration (written 2026-12-27, committed before any round-11 session was launched)

Round 11 (Kaggle sessions R106-R118, 50 runs) answers three points from the second round of reviews.

1. **Where exactly is the harm?** The corrected arm keeps error on resting blocks near the gripper, which push-only
   error leaves exact, yet it learned more often than push-only error. So the harmful copies may be specifically those
   of resting blocks *out of the gripper's reach*, the copies the correction fixes. Arm `f` puts error only there.
2. **Does error on untouched blocks near the gripper help?** The corrected 1 cm arm beat exact TranslateGoal early in
   training (10/10 vs 2/10 runs learned at 1.2e5 updates; exploratory). Arm `nr` puts error only on resting blocks near
   the gripper that did not move.
3. **Does the tolerance depend on one frozen noisy copy per transition?** With `--aug-n 4`, each real transition gets
   four copies with independent goals and independent noise, so zero-mean error can partly average out across copies of
   the same (s, a), and each copy is replayed a quarter as often.

## Arms (classes in `noisy_aug.patch`, tested in `offline/test_augmentations.py`)

| Arm | Augmentation | sigma | Seeds | Env steps |
|---|---|---|---|---|
| `f10_a1`, `f25_a1` | error only on copies the correction would fix (block at rest, > 10 cm from the end effector, current state only); all other copies exact | 1, 2.5 cm | 0-9 | 4e5 |
| `nr10_a1` | error only on copies with the block at rest within 10 cm of the end effector that did not move in the real transition (oracle) | 1 cm | 0-9 | 4e5 |
| `tg_n4` | exact TranslateGoal, 4 copies per transition | 0 | 0-9 | 4e5 |
| `n10_n4` | NoisyTranslateGoal, 4 copies per transition, independent noise per copy | 1 cm | 0-9 | 4e5 |

Everything else as in rounds 1-10 (alpha = 1, i.e. 256 augmented samples per update; with 4 copies the augmented
buffer is 4e6, as the source code sets it). Unit test on 1,835 real transitions: region 0 selected 60.4% of copies and
region 1 6.8%; error was on exactly the selected copies; with 4 copies, each copy got its own goal and its own noise.

## Scoring and tests (fixed now)

Score = mean success of the 5 evaluations nearest 1.8e5 updates; learned = score >= 0.5. Comparison arms use seeds 0-9.

| ID | Comparison | Test (two-sided) | Prediction |
|---|---|---|---|
| F1 | error only where the correction acts (f10 + f25, 20 runs) vs corrected (l10 + l25, 20 runs) | Fisher on learned counts | f learns less often (the harm sits in the copies the correction fixes) |
| F2 | 4 noisy copies (n10_n4) vs 1 noisy copy (n10_a1) | Fisher on learned counts | no prediction; tests whether averaging over copies restores the benefit |

Holm over F1 and F2. Exploratory, uncorrected: nr10 vs exact TranslateGoal and vs corrected 1 cm (MWU on scores, and
counts at 1.2e5 and 1.8e5 updates); tg_n4 vs translate_goal; n10_n4 vs tg_n4; f10/f25 vs every-copy error.

## What would change the paper

- F1 confirmed: the harm is located in copies of resting blocks out of the gripper's reach; H2 is restated that way.
- F1 not confirmed (f learns as often as corrected): error on those copies is not what removes the benefit, and the
  mechanism claim is withdrawn.
- F2: if 4 independent copies restore the benefit, the paper states that the tolerance applies to one copy per
  transition (one frozen draw per (s, a)) and that averaging over copies is a cheap mitigation; if not, the tolerance
  holds for both.
- nr10 >= exact: error near the gripper is not harmful and may help; reported as exploratory.
- Every round-11 run is reported, whatever it shows.
