# Round 10 pre-registration (written 2026-12-27, committed before any round-10 session was launched)

Round 10 (Kaggle sessions R91-R105, 60 runs) answers the main design objection of the round-1 reviews: push-only error
(H2) and the locality-consistency correction (H3) both leave fewer augmented copies noisy than error on every copy.
Their benefit could therefore come from the **amount** of noisy data rather than from **which** copies carry it. Our
mechanism says it is which copies: error on resting, untouched blocks does the harm. Round 10 separates the two.

## Arms (new classes in `noisy_aug.patch`, tested in `offline/test_augmentations.py`)

| Arm | Augmentation | sigma | Seeds | Env steps |
|---|---|---|---|---|
| `rs10_a1`, `rs25_a1` | rest-only error: noise only where the block did NOT move (<= 1 mm) in the real transition; push outcomes exact (oracle complement of push-only) | 1, 2.5 cm | 0-9 | 4e5 |
| `qp10_a1`, `qp25_a1` | random subset: each copy noised with probability equal to the running share of copies that push-only error would noise (block moved > 1 mm), drawn independently of the copy itself | 1, 2.5 cm | 0-9 | 4e5 |
| `ql10_a1`, `ql25_a1` | random subset matched in the same way to the share of copies the correction leaves noisy (not resting-and-out-of-reach) | 1, 2.5 cm | 0-9 | 4e5 |

The running share is a cumulative mean for the first 10^4 copies and then an exponential average over about the last
10^4 copies; augmentation is called once per environment step with one copy, so the matching is over time. On 36,700
real transitions the unit test found noised and matching shares within 0.6 points of each other, and the probability of
being noised did not depend on whether the copy itself matched (31.5% vs 32.0%; 38.9% vs 39.6%). Each run logs the
matching and noised shares (`[matched-random]`, `[rest-share]` lines). Everything else (hyperparameters, alpha = 1,
evaluation, budget) is as in rounds 1-9.

Comparison arms are the existing seeds 0-9 of push-only (`m10_a1`, `m25_a1`), corrected (`l10_a1`, `l25_a1`) and every-copy
error (`n10_a1`, `n25_a1`).

## Scoring and tests (fixed now)

Score = mean success of the 5 evaluations nearest 1.8e5 updates; learned = score >= 0.5; IQM with 95% bootstrap.
Pooled over sigma = 1 and 2.5 cm (20 runs per arm type), as for H2 and H3.

| ID | Comparison | Test (two-sided) | Prediction from our mechanism |
|---|---|---|---|
| C1 | rest-only vs push-only | Fisher on learned counts | rest-only learns less often |
| C2 | random subset matched to push share vs push-only | Fisher on learned counts | random subset learns less often |
| C3 | random subset matched to correction share vs corrected | Fisher on learned counts | random subset learns less often |

Holm correction over C1-C3. Secondary, uncorrected: the same comparisons per sigma, Mann-Whitney U on scores, and each
new arm against every-copy error and against exact TranslateGoal.

## What would change the paper

- C1 confirmed: error on resting blocks alone removes the benefit (direct evidence for the mechanism).
- C2 not confirmed (random subset as good as push-only): H2's result is explained by the smaller amount of noisy data,
  not by where it is, and the paper says so.
- C3 not confirmed (random subset as good as the correction): the correction helps by noising fewer copies, not by
  choosing the right ones; the paper says so. (A random subset is not a usable method, since it needs the true outcome
  to undo the noise; it is a control only.)
- Every round-10 run is reported, whatever it shows.

## Logging added to existing classes (behaviour unchanged)

The same patch adds logging only to `MovingNoisyTranslateGoal` (share of copies that are pushes) and to the correction
in `LocalityCorrectedNoisyTranslateGoal` and `ModelTranslateGoal` (how often the rule fires on a copy whose block did in
fact move in the real transition, i.e. how often the rule is wrong on the trained agent's own data). With the same
random seed, all pre-round-10 classes give identical next states before and after this change on 1,835 real
transitions (`offline/test_augmentations.py` with a dump file, run on both patch versions).

## Amendment, 27 December 2026 (before any round-10 result was collected; sessions R91-R95 were running)

Independent AI reviews of the paper draft pointed out two weaknesses of the plan above.

1. **The comparison arms are older runs.** Seeds 0-9 of `m10_a1`, `m25_a1`, `l10_a1`, `l25_a1` ran on 10-23 December and were
   already known to do well, so a difference from the new control arms could reflect the session or a lucky draw. We therefore
   add the same four arms on new seeds 10-19, run in the days around the controls: `m25_a1` and `l25_a1` in the new sessions
   R147-R151 (20 runs), `m10_a1` and `l10_a1` in the round-8 sessions already pre-registered (moved forward in the queue).
2. **Power.** Against 12 of 20 push-only runs, the random subset must learn in at most 4 of 20 runs for p < 0.05 (3 of 20 at
   the strictest Holm step). If its true rate were 10%, 20% or 30%, the chance of that is 96%, 63% and 24% (87%, 41% and 11%).
   Against 18 of 20 corrected runs the limits are 11 of 20 and 10 of 20, with a chance of at least 98% up to a true rate of 30%.
   So C3 can settle the question for the correction, while a non-significant C2 would not show that amount explains H2.

The primary tests C1-C3 stay as written (comparators: seeds 0-9). In addition we report C1n-C3n: the same tests against
seeds 10-19 of the comparison arms (20 runs per arm type), and the pooled comparison (40 comparison runs). If C1-C3 and
C1n-C3n disagree in direction or only one of them is significant, the paper calls that point unresolved. For C2, the paper
also reports the 95% interval of the difference in learned proportion and does not read a non-significant result as equality.

**Correction to this amendment (27 December, later the same day).** Four of the 40 new comparison runs had already finished
before the amendment, as part of round 8: seeds 10 and 11 of `m10_a1` and `l10_a1` (sessions R57 and R59, collected on 27
December at 05:52 and 05:22 UTC); all four had learned. They were chosen in round 8, not for this comparison, but they were
known. C1n-C3n are therefore also reported without them (1 cm seeds 12-19 only).
