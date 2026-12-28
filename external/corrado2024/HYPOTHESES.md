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
