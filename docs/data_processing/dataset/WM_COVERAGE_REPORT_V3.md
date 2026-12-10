# Coverage and quality report, dataset v3 (`data/wm_dataset_v3`)

Version `wm_dataset_v3`, built 2026-11-22T23:47:41Z from code `1488f61`, delivery commit `a99e7428500eda601a0f340042fb0834ae980fde`. Generated from the built files by `python -m wmdata.report`; do not edit by hand. The card is `docs/dataset/WM_DATASET_V3.md`.

## 1. What was read

- `teammate_rcx`: 24,712 index rows; 0 without a summary.json; 0 summary.json files that no index row names.
- `fred_scenariorunner`: 5,351 runs (2,993 current), unchanged from v2.
- Sequence errors (a missing or NaN model-input column; the run keeps its row): 0.

## 2. Runs per case

| case | engine | runs | superseded | INVALID | current valid | with a sequence | valid | invalid | inconsistent |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RC01 | victor | 402 | 0 | 34 | 368 | 368 | 368 | 0 | 0 |
| RC03 | victor | 497 | 111 | 0 | 386 | 386 | 386 | 0 | 0 |
| RC04 | victor | 370 | 185 | 0 | 185 | 185 | 185 | 0 | 0 |
| RC05 | victor | 284 | 142 | 6 | 136 | 136 | 136 | 0 | 0 |
| RC06 | victor | 364 | 199 | 0 | 165 | 165 | 165 | 0 | 0 |
| RC07 | kent | 2,352 | 0 | 0 | 2,352 | 2,352 | 2,352 | 0 | 0 |
| RC08 | kent | 1,734 | 0 | 0 | 1,734 | 1,734 | 1,734 | 0 | 0 |
| RC09 | victor | 330 | 165 | 5 | 162 | 162 | 162 | 0 | 0 |
| RC10 | kent | 3,175 | 0 | 0 | 3,175 | 3,175 | 3,175 | 0 | 0 |
| RC11 | kent | 2,974 | 0 | 0 | 2,974 | 2,974 | 2,974 | 0 | 0 |
| RC12 | kent | 3,584 | 1,836 | 0 | 1,748 | 1,492 | 1,492 | 256 | 0 |
| RC13 | victor | 486 | 243 | 63 | 180 | 180 | 180 | 0 | 0 |
| RC14 | kent | 3,265 | 0 | 0 | 3,265 | 3,265 | 3,265 | 0 | 0 |
| RC15 | kent | 2,451 | 0 | 0 | 2,451 | 2,451 | 2,451 | 0 | 0 |
| RC16 | kent | 539 | 0 | 0 | 539 | 539 | 539 | 0 | 0 |
| RC18 | kent | 216 | 0 | 0 | 216 | 202 | 202 | 14 | 0 |
| RC19 | kent | 1,689 | 254 | 0 | 1,435 | 1,181 | 1,181 | 254 | 0 |

Failed checks over all `teammate_rcx` runs: `ended_before_decision` 524.

## 3. Histories, worlds and recovery profiles

| case | histories | with >1 world | worlds | supported | refuted | unresolved | recoverable true | false | null |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RC01 | 63 | 0 | 1 | 174 | 110 | 35 | 45 | 5 | 13 |
| RC03 | 28 | 2 | 15 | 45 | 92 | 9 | 16 | 11 | 1 |
| RC04 | 43 | 0 | 1 | 59 | 118 | 3 | 30 | 11 | 2 |
| RC05 | 30 | 0 | 1 | 46 | 55 | 40 | 17 | 1 | 12 |
| RC06 | 39 | 1 | 2 | 86 | 64 | 7 | 34 | 4 | 1 |
| RC07 | 40 | 40 | 4 | 279 | 110 | 62 | 39 | 0 | 1 |
| RC08 | 40 | 40 | 3 | 159 | 280 | 39 | 31 | 8 | 1 |
| RC09 | 20 | 2 | 10 | 45 | 53 | 41 | 11 | 3 | 6 |
| RC10 | 92 | 89 | 6 | 196 | 704 | 103 | 64 | 16 | 12 |
| RC11 | 90 | 90 | 6 | 157 | 757 | 75 | 43 | 29 | 18 |
| RC12 | 73 | 36 | 4 | 35 | 674 | 71 | 14 | 52 | 7 |
| RC13 | 1 | 1 | 40 | 0 | 40 | 44 | 0 | 0 | 1 |
| RC14 | 164 | 16 | 4 | 534 | 1,208 | 308 | 119 | 29 | 16 |
| RC15 | 40 | 40 | 4 | 105 | 144 | 184 | 35 | 0 | 5 |
| RC16 | 40 | 0 | 1 | 237 | 81 | 65 | 40 | 0 | 0 |
| RC18 | 19 | 0 | 1 | 10 | 169 | 23 | 4 | 13 | 2 |
| RC19 | 116 | 0 | 1 | 467 | 618 | 96 | 90 | 25 | 1 |

Keys that split a delivered `history_id` (number of source ids split): RC10: `headway` 1, `rear` 5, `rear_bp` 5, `rear_gap` 5; RC11: `adjL` 2, `adjL_dx` 6, `adjR` 2, `adjR_dx` 6, `benign_dec` 6, `headway` 9, `rear` 9, `rear_bp` 13, `rear_gap` 13, `slide` 6, `v` 8, `wx` 3; RC14: `rear` 2, `rear_bp` 2, `rear_gap` 2; RC19: `case` 28.

### Hidden worlds that are visible before the decision point

A history whose hidden worlds look different in the pre-decision window is split into one history per group of worlds that look the same (spec amendment (l)). `settings` counts, per declared hidden setting, the split histories in which its value differs between two groups; settings that change together are all counted, so it shows which settings travel with a visible difference, not which one causes it.

| case | histories split | histories after the split | settings that differ between groups |
| --- | ---: | ---: | --- |
| RC10 | 2 | 4 | `b_spin` 1, `rear_b` 1, `rear_react` 1, `slide_dir` 1, `t_reveal` 1 |
| RC12 | 30 | 67 | `follow_react` 30, `intrude` 30, `lead_brake` 30, `psi_rest` 30, `rear_react` 30 |
| RC14 | 74 | 148 | `bike_fast` 74 |

## 4. Alignment of the histories

| case | aligned | misaligned | unverified |
| --- | ---: | ---: | ---: |
| RC01 | 60 | 0 | 3 |
| RC03 | 28 | 0 | 0 |
| RC04 | 42 | 1 | 0 |
| RC05 | 28 | 0 | 2 |
| RC06 | 39 | 0 | 0 |
| RC07 | 39 | 1 | 0 |
| RC08 | 37 | 3 | 0 |
| RC09 | 20 | 0 | 0 |
| RC10 | 87 | 5 | 0 |
| RC11 | 82 | 8 | 0 |
| RC12 | 44 | 29 | 0 |
| RC13 | 1 | 0 | 0 |
| RC14 | 162 | 2 | 0 |
| RC15 | 36 | 4 | 0 |
| RC16 | 40 | 0 | 0 |
| RC18 | 11 | 8 | 0 |
| RC19 | 112 | 3 | 1 |

64 histories are still misaligned after that split; they are kept and flagged. Quantities beyond their tolerance, by number of misaligned histories: `action` 62, `pending_commands` 34, `rel_s` 24, `rel_t` 2, `rel_vs` 32, `rel_vt` 11, `speed` 31, `visibility` 2.

387 histories have repeats compared separately (`repeats_max_abs_diff`).

## 5. Decision point and history length

| case | own cue | own first policy tick | another run's | pre-roll end | none | ended before | median history s | < 5.0 s | excluded actors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RC01 | 368 | 0 | 0 | 0 | 0 | 0 | 9.30 | 0 | 0 |
| RC03 | 386 | 0 | 0 | 0 | 0 | 0 | 5.00 | 0 | 0 |
| RC04 | 185 | 0 | 0 | 0 | 0 | 0 | 5.00 | 0 | 0 |
| RC05 | 136 | 0 | 0 | 0 | 0 | 0 | 5.00 | 0 | 0 |
| RC06 | 165 | 0 | 0 | 0 | 0 | 0 | 5.00 | 0 | 0 |
| RC07 | 2,252 | 0 | 0 | 100 | 0 | 0 | 3.05 | 2,352 | 0 |
| RC08 | 1,734 | 0 | 0 | 0 | 0 | 0 | 3.05 | 1,734 | 0 |
| RC09 | 162 | 0 | 0 | 0 | 0 | 0 | 5.00 | 0 | 0 |
| RC10 | 3,135 | 0 | 0 | 40 | 0 | 0 | 3.05 | 3,017 | 0 |
| RC11 | 2,926 | 0 | 0 | 48 | 0 | 0 | 3.05 | 2,857 | 0 |
| RC12 | 1,348 | 0 | 4 | 396 | 0 | 256 | 4.45 | 1,492 | 0 |
| RC13 | 0 | 1 | 179 | 0 | 0 | 0 | 4.80 | 180 | 0 |
| RC14 | 3,067 | 0 | 198 | 0 | 0 | 0 | 3.95 | 3,265 | 0 |
| RC15 | 2,451 | 0 | 0 | 0 | 0 | 0 | 1.95 | 2,451 | 0 |
| RC16 | 302 | 0 | 237 | 0 | 0 | 0 | 5.05 | 252 | 0 |
| RC18 | 184 | 0 | 0 | 32 | 0 | 14 | 4.45 | 202 | 0 |
| RC19 | 1,100 | 0 | 12 | 323 | 0 | 254 | 3.05 | 1,181 | 0 |

## 6. Pass rules

931 `kent-v1` FAIL runs fail only inside the 0.05 band above a reserve (they would pass a 0.5 m rule): RC07 90, RC08 105, RC10 178, RC11 79, RC12 46, RC14 138, RC15 260, RC16 22, RC18 1, RC19 12. Labels are not recomputed.

## 7. Totals

| runs | current valid | with a sequence | histories | ended before the decision | excluded actors | dataset MB | sequences MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24,712 | 21,471 | 20,947 | 938 | 524 | 0 | 722 | 688 |
