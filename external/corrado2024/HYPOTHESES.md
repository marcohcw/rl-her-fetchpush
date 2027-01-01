# When each hypothesis was fixed

The hypotheses were first written down in a paper draft in this repository (`paper/paper.js` at the commits below; the
paper itself was later moved out of the repository). `git show 40f6388:paper/paper.js` shows the full text.

| Item (name in the paper) | Commit, time (UTC) | Text as committed |
|---|---|---|
| Correction (method) | `95467e3`, 11 Dec 2026 14:58 | class `lcc_noisy_translate_goal` in `noisy_aug.patch`, thresholds 10 cm and 1 cm/s |
| H1 | `40f6388`, 19 Dec 2026 17:56 | "the error harms learning through the next state, not the reward, so state-only error should reproduce the damage and reward-only error should not" |
| H2 and H3 (one hypothesis there, called H2) | `40f6388`, 19 Dec 2026 17:56 | "the harmful part is the motion of objects that nothing touches, so removing the error from those copies alone should restore much of the benefit" |
| Success criterion of the correction | `40f6388`, 19 Dec 2026 17:56 | "at least 6 of 10 runs learning at 1 and 2.5 cm, against 0 of 6 without it" |
| Three primary tests, pooling and Holm correction | `394bb24`, 26 Dec 2026 20:29, after all runs of the paper had finished | see `make_paper_figures.py` at that commit; the H2 test then used all 20 push-only runs (12/20 vs 0/20, p = 4.5e-5) |
| Primary H2 test restricted to the 13 push-only runs launched after H2 was written | `0fd29d0`, 27 Dec 2026 05:53, with both results known | 9/13 vs 0/20, p = 1.9e-5; changed because the first seven runs had suggested H2; no conclusion changes |
| Measurement point (1.8e5 updates) | `d6c0cdb`, 10 Dec 2026 | after the first three seeds of the first conditions had been seen |
| Threshold for "a run learned" (score of at least 0.5) | `c9c3e8c`, 11 Dec 2026 13:13 | before any run for H1 or the correction |
| Controls: resting only, random copies (tests C1-C3) | `43f7658`, 27 Dec 2026 04:37; first run started 05:55 | `PREREGISTRATION_round10.md`, with amendments of the same day |
| Control: exact duplicates (tests F1-F2) | `7301920`, 27 Dec 2026 19:07; first run started 28 Dec 17:40 | `PREREGISTRATION_round15.md` |
| Repeat of the pushes-only and corrected runs on seeds 10-19 (C1n-C3n) | `PREREGISTRATION_round10.md`, amendment of 27 Dec 2026 | rule: if the repeat and C1-C3 disagree, the point is called unresolved. Four of the 40 runs had finished before the amendment; the tests are also reported without them |
| Baselines on seeds 10-19, and the two unplanned comparisons of the 1 cm corrected runs (P1, P2) | `PREREGISTRATION_round8.md`, 26 Dec 2026 | rule: if P1 and P2 do not replicate, the claims are dropped |
| Repeat of H1 on seeds 10-19, velocity-matched error, constant shift, label-flip error (E1-E4) | `87fbae0`, 27 Dec 2026 13:54; first run started 29 Dec 10:11 | `PREREGISTRATION_round14.md`; rule: if E1 is not confirmed, H1 is reported as not replicated and leaves the abstract's claims. Result: 5/10 vs 0/10 as before, Mann-Whitney p = 0.026, 0.077 after Holm over the four tests, so H1 is not confirmed |
| Error only on resting blocks out of reach, or near the gripper; four copies per transition (F1-F2 of round 11) | `0038df4`, 27 Dec 2026 05:07, before any round-11 session | `PREREGISTRATION_round11.md`; prediction for F1: learns less often than the corrected runs. Result: 0/20 vs 18/20, Fisher p = 3e-9, 7e-9 after Holm, as predicted. F2 had no prediction: four copies did not help (0/10 vs 0/10) |

Differences between the committed text and the paper: H1 gained "mainly" and is stated for "this error" only; H3 as tested is narrower
than the committed sentence, because the correction leaves untouched blocks near the gripper noisy. The thresholds of the
correction come from CoDA's hand-written rule (10 cm) and its authors' remark about velocity; the simulator check in
`offline/physics_checks.py` was first committed on 19 December.

Runs around these times (start and end from `monitor.csv`, UTC):

- Before 19 December: 7 push-only runs (1 cm seeds 0-3, 2.5 cm seeds 0-2) and 6 runs with error on every copy (1 and
  2.5 cm, seeds 0-2). H2 was suggested by these push-only runs, so its primary test uses only the 13 later ones.
- First ten correction runs (1 and 2.5 cm, seeds 0-4): started 19 Dec 17:50-17:51, i.e. five minutes before commit
  `40f6388`; the first finished at 21:53 and the last at 22:32 the same day. The other ten started on 20 December.
- Reward-only and state-only runs: all started on or after 21 December.
- Error sizes: 1, 2.5 and 5 cm were planned first; 0.2 and 0.5 cm were added after the first runs showed that 1 cm already
  removes the benefit, and 0.3 cm after that (`runs.txt`). The 5 cm arms have no recorded runs.
