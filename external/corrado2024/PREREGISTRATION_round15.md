# Round 15 pre-registration (written 2026-12-27, committed before any round-15 session was launched)

Two independent AI reviews of the draft pointed out a confound that rounds 8-14 do not cover. Every augmented arm trains on
512 samples per update (256 real, 256 copies), the no-augmentation arm on 256. So when runs with error of 1 or 2.5 cm on
every copy score *below* no augmentation, part of that could be the cost of 256 extra samples that bring no information, and
not the physical error. The break-even error (where noisy augmentation equals no augmentation) contains the same cost.

## Arm (class `DuplicateTransition` in `noisy_aug.patch`, tested in `offline/test_augmentations.py`; sessions R152-R154, 10 runs)

| Arm | Copy | Seeds | Env steps |
|---|---|---|---|
| `cp_a1` | exact duplicate of the real transition: same goal, reward and terminal flag, no error | 0-9 | 4e5 |

The copy adds no information and no error; everything else is as in `n10_a1`. A duplicate also means that each real transition
is replayed about twice as often, which Corrado & Hanna found harmful for a larger batch. So `cp_a1` measures the cost of the
larger batch without new data, not of "uninformative" samples in general.

## Scoring and tests (fixed now)

Score = mean success of the 5 evaluations nearest 1.8e5 updates; learned = score >= 0.5. Two-sided, Holm over F1-F2.
Mann-Whitney U on scores, because no run learned within this budget without augmentation or with 1 cm error.

| ID | Comparison | Prediction |
|---|---|---|
| F1 | `cp_a1` vs `n10_a1` (error of 1 cm on every copy, seeds 0-9) | duplicates higher: wrong copies harm beyond the larger batch |
| F2 | `cp_a1` vs `no_da` (seeds 0-9) | none stated |

Exploratory: the same against `no_da` seeds 10-19 (round 8), which run closer in time; F1 with `n25_a1`; sigma* and the
half-benefit error recomputed with the mean score of `cp_a1` as the baseline.

## What would change the paper

- F1 not confirmed: the paper stops saying that wrong copies are worse than none and says that the drop below no
  augmentation may be the cost of the larger batch.
- `cp_a1` clearly below `no_da`: the paper reports the break-even error against both baselines.
- `cp_a1` about as good as `no_da`: the paper says that the larger batch alone does not explain the drop (with the interval).
- Every run is reported, whatever it shows.

At the time of writing, four round-10 sessions (R91-R94) had been collected but not analysed, and none concerns this question.
