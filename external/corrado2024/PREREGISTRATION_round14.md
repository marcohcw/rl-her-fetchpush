# Round 14 pre-registration (written 2026-12-27, committed before any round-14 session was launched)

Two independent reviews of the draft raised four points that rounds 8-13 do not cover. Round 14 (Kaggle sessions
R132-R146, 60 runs) tests each of them.

1. **H1 rests on few runs.** Reward-only vs state-only error at 1 cm gave 5/10 vs 0/10 runs learned (Fisher p = 0.033) at
   1.8e5 updates, but p = 0.47 at 1.5e5 and p = 0.087 with a threshold of 0.53 instead of 0.5. Both arms are repeated on
   new seeds.
2. **Displaced blocks at zero velocity.** NoisyTranslateGoal shifts the block's next position but not its velocity, so a
   copy of a resting block shows an impossible position-velocity pair. The harm could come from that inconsistency
   rather than from phantom motion.
3. **Zero-mean error is not a worst case.** A real model's error is systematic, and cannot cancel across copies.
4. **H1 compares unequal doses.** State-only error disturbs every copy, reward-only error about 2% of them.

## Arms (classes in `noisy_aug.patch`, tested in `offline/test_augmentations.py`)

| Arm | Augmentation | Seeds | Env steps |
|---|---|---|---|
| `r10_a1`, `s10_a1` | reward-only and state-only error, sigma = 1 cm (unchanged classes) | 10-19 | 4e5 |
| `v10_a1` | error on every copy, sigma = 1 cm, and the block's next velocity changed by shift / 0.04 s (one control step) | 0-9 | 4e5 |
| `b02_a1`, `b03_a1` | every copy shifted by one constant vector for the whole run; length = mean displacement at sigma = 0.2 and 0.3 cm (0.25 and 0.38 cm); direction drawn once per run | 0-9 | 4e5 |
| `fs10_a1` | next state shifted (sigma = 1 cm) only in the copies whose success label the shift would flip; reward true | 0-9 | 4e5 |

Simulator check for `v10_a1` (13,543 fork transitions): when the block moves, its next velocity equals its displacement
divided by 0.04 s with slope 0.96 (r = 0.94). Unit test: `fs10_a1` and reward-only error disturb the same share of copies.
The existing classes give identical outputs with the same seed before and after this patch change.

## Scoring and tests (fixed now)

Score = mean success of the 5 evaluations nearest 1.8e5 updates; learned = score >= 0.5. All tests two-sided, Holm over E1-E4.

| ID | Comparison | Test | Prediction |
|---|---|---|---|
| E1 | reward-only vs state-only, seeds 10-19 only | Mann-Whitney U on scores (Fisher beside it) | reward-only higher (H1) |
| E2 | `v10_a1` vs exact TranslateGoal (`translate_goal`, seeds 0-9) | Fisher on learned counts | fewer runs learn: phantom motion is harmful even when the velocity matches |
| E3 | drift (`b02` + `b03`, 20 runs) vs zero-mean error of the same mean size (`n02` + `n03`, 20 runs) | Fisher on learned counts | none stated; the paper only says systematic error could be worse |
| E4 | `fs10_a1` vs reward-only (seeds 0-19) | Mann-Whitney U on scores | none stated: compares the two channels at an equal share of disturbed copies |

Exploratory: `v10_a1` vs `n10_a1`; E1 at 1.2, 1.5 and 2.0e5 updates and pooled over seeds 0-19; `fs10_a1` vs exact; each drift size.

## What would change the paper

- E1 not confirmed: H1 is reported as not replicated and removed from the abstract's claims.
- `v10_a1` runs learn about as often as exact ones: the harm came from the position-velocity mismatch, and the
  phantom-motion explanation is dropped.
- Drift clearly worse than zero-mean error: the tolerance is reported as holding for unstructured error only, with the
  drift result beside it. No difference: the tolerance is described as similar for these two structures.
- `fs10_a1` close to exact and reward-only lower: per disturbed copy the reward channel is the more harmful one, and H1 is
  stated as a consequence of how many copies each channel reaches.
- Every round-14 run is reported, whatever it shows.

## Amendment (2026-12-27, before any round-14 session was launched and before any round 9-13 result was analysed)

**A read-only diagnostic for every later session.** A reviewer pointed out that DDPG has a known failure in deterministic,
sparse-reward tasks (Matheron et al., arXiv:1911.11679): if reward is not found early enough, the actor drifts to the edge
of the action range, the critic stops depending on the action, and neither moves again. Our bimodal outcomes could be that
deadlock, and phantom motion could act by making it more likely rather than by blurring the action-effect signal
throughout training. Sessions launched after this commit therefore print, every 20,000 environment steps, on 512 real
replay states: the share of action components with |a| > 0.99, the share of actions saturated in all three, the spread of
actions over states, and the mean absolute difference between Q(s, pi(s)) and Q(s, random action)
(`actor_stats.patch`). The callback uses its own random generator and no gradients. With every source of entropy fixed, a
7,000-step run gives identical evaluations with and without it.

**Planned use (descriptive, no test).** For runs with a score below 0.2 and runs with a score of at least 0.5 at 1.8e5 updates, we
report the median share of saturated components and the median |Q(pi) - Q(random)| at the last print before 1.8e5 updates.
Runs that never take off with nearly all components saturated and almost no dependence on the action support the deadlock
reading. If stuck runs are not saturated, the paper says that the deadlock does not explain them.

**What a seed fixes.** While checking the diagnostic we found that a seed fixes the network initialisation, the exploration
noise and the replay sampling, but not the environment: the panda-gym fork draws a new entropy seed at every reset without
a seed, and random exploration actions come from an unseeded action space. Two runs with the same seed therefore differ.
Runs with the same number in different arms share only their initialisation. This holds for every run in this study and
does not change any test, all of which treat runs as independent.
