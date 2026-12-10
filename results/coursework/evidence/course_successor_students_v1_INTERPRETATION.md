# Successor-informed teachers and students: completed experiment

The registered end-to-end comparison is complete: **804/804 scored CARLA executions**, 30 fixed-endpoint student fits, and full controller replay. The correction round **does not improve recoverability**. Supported held-out executions decrease from **94/108 to 76/108**, although progress increases among supported outcomes. The complete results preserve this negative finding; models, thresholds and test assignments were not changed after observing it.

## What was completed

The upstream [Stage 2 study](../course_successor_stage2_v2/INTERPRETATION.md) contains 384 TRAIN/validation executions, 1,134 fresh confirmation executions, and seven learning arms across three seeds. The downstream experiment adds 156 core executions, 108 learner-state acquisitions, 324 independently checked continuations, and 108 pre-correction plus 108 post-correction executions. All 804 downstream runs have qualified complete 28-second trajectories, with 1,125,600 controller ticks replayed. Twelve core, nine pre-correction and nine post-correction students each use the prospectively amended 600-update endpoint.

The [closure receipt](CLOSURE_VERIFICATION.json) verifies source and checkpoint hashes, group separation, all-assigned coverage, export parity and exact learner-prefix alignment. Its pass status certifies evidence integrity, not a positive learning effect. The maximum student export discrepancy is below 1e-5. The original update-zero checkpoint-selection failure and original fits are retained alongside the pre-test amendment.

## Main physical outcomes

Support requires the complete declared clearance, road, acceleration-envelope and terminal conditions. Collision-free execution alone is insufficient.

| Arm | Core supported | Core supported progress | Before correction | After correction | Before / after supported progress |
| --- | ---: | ---: | ---: | ---: | ---: |
| Equal-label causal | 36/36 | 292.44 m | 30/36 | 24/36 | 357.51 / 483.41 m |
| Full causal | 36/36 | 247.34 m | 34/36 | 28/36 | 373.37 / 484.54 m |
| Full no propagation | 36/36 | 252.06 m | 30/36 | 24/36 | 357.51 / 483.41 m |
| Exhaustive-reference-trained student | 36/36 | 483.36 m | Not assigned | Not assigned | — |
| Always brake | 12/12 | 218.53 m | Not assigned | Not assigned | — |

The reference arm is an executed student trained on exhaustive **development** labels, not a TEST oracle. Its 24-plan development search is a higher-cost ceiling, not a budget-matched competitor. The other teachers share three charged checks per context, including mandatory braking. All core runs pass, including always-brake, so the core study demonstrates progress differences rather than a support-rate advantage. Full causal progresses 4.73 m less than full no-propagation (paired group interval −4.75 to −4.70 m); no useful downstream propagation advantage is established there.

Only the before/after rows have matched second-decision authority and measure aggregation. Every arm loses six supported executions: −16.7 percentage points, with a descriptive six-group paired-bootstrap interval of [−33.3, 0.0] points. Equal-label and no-propagation go from 10/12 to 8/12 in every seed. Full causal goes from 10/12, 12/12, 12/12 to 8/12, 10/12, 10/12 for seeds 17, 29, 43.

There are zero contacts and zero unresolved outcomes in these held-out panels. All 14 pre-correction and 32 post-correction refutations are single-sample acceleration-envelope violations: peaks 9.8279–9.9379 m/s² against the fixed 9.80665 m/s² limit. Road, clearance, stability and terminal checks pass. The violations are small and sampled, but the registered limit remains unchanged; these executions cannot be relabelled supported because they look satisfactory in video.

Progress is conditional on support and must not hide lost support. On pairs supported both before and after, equal-label/no-propagation gain 103.70 m [103.05, 104.36] across 24 pairs/four groups; full gains 68.86 m [33.83, 103.82] across 28 pairs/six groups. These are not unconditional improvements. Only full-causal versus full-no-propagation isolates propagation; equal-label versus full-no-propagation also changes the learning objective.

## Why the correction did not establish recovery preservation

The new checked targets contain 92 R_d16 evasions, 14 B_g06 braking choices and two no-positive rows. The latter mean no supported choice was found within the three-check budget, not that recovery is physically impossible. All 324 checked continuations exactly match their acquisition prefix, including observation, tracker memory and queued requests. The 108 acquired histories contain only 24 distinct student-input arrays from six TRAIN groups.

The frozen [TRAIN target audit](STUDENT_FIT_DIAGNOSTIC.md) finds **92/92 evasive targets imitated and 0/14 braking exceptions imitated**. Every missed braking target instead selects R_d16, whose independent continuation check is refuted at that TRAIN state. Therefore the failure is already present in fitting, not solely in held-out generalization. No exact same-input/head pair has conflicting positive labels within a model. Class frequency, nearly indistinguishable inputs, feature sensitivity and optimization remain possible causes; this audit does not identify one as causal. One full-causal seed also retains imperfect original cue imitation (7/12 after versus 8/12 before).

A second limitation is [decision timing](PREFIX_TIMING_DIAGNOSTIC.json): an inherited switch resets the actuator-output hold. In 96/108 acquisitions, all 50 ticks before the second decision are held and no new emergency tracker output has been applied. This predominantly tests early reselection under delay, not replanning after an applied evasive manoeuvre. The protocol was preserved and this limitation is reported rather than repaired retrospectively.

## What the world model contributes, and what it does not

Stage 2 provides a separate positive numerical finding: equal-label causal successor-margin MAE is 0.3167 versus 0.6638 without propagation. The full combined profile objective is worse at 0.3651. Imagined-margin supervision helps this panel; adding both profile-distance objectives does not. Boundary errors and false admissions remain. The adapter combines learned residuals with a constant-velocity baseline and known clock/action updates; there is no clock-only control isolating the neural transition alone.

The downstream results show that better numerical estimates do not automatically produce useful checked targets or a recoverability-preserving student. All 144 initial raw development proposals pass their checks, but the exhaustive progress-best plan is absent from every budgeted teacher shortlist in all 16 contexts. At learner states the checker does encounter refuted proposals, yet the student then fails to imitate its braking exceptions. These are distinct proposal-selection and imitation limitations.

## Evidence, demonstrations and cost

[Complete tables and paired intervals](RESULTS_V2.json), [teacher opportunity audit](TEACHER_OPPORTUNITY_DIAGNOSTIC.md), [aggregation audit](AGGREGATION_DIAGNOSTIC.md), and the source/checkpoint receipts are retained. Native demonstrations were selected prospectively: six core cases and four equal-label before/after cases, all on the first held-out group and seed 17, in both corridor conditions. Each has dashcam, overhead and conflict views. This group is supported before and after, so the clips illustrate behaviour but **do not visually represent the later-group envelope failures**. The viewer includes the full-panel result and failure diagnosis.

The 804 downstream executions represent 22,512 simulation seconds; Stage 2 represents 42,504. Summed downstream execution wall time is 18,116 s, excluding startup, replay, checking and media. Thirty fixed student fits take 28.13 s in total and 21 world-model fits 1,658.41 s. These sums are not elapsed campaign times. Cached physical checks are charged as checks; no online search speedup is claimed.

## Coursework scope and next technical step

This completes the registered Stage 2 → checked teachers → students → one matched aggregation round as a controlled experiment, including a negative correction result. It does not complete every original proposal commitment. The [proposal audit](../../docs/COURSEWORK_PROPOSAL_AUDIT.md) retains the stochastic latent architecture, scalar/terminal controls, second-family successor scope, raw-versus-filtered evaluation and final submission gaps.

The immediate learning priority is a separately registered **TRAIN/validation-only student fitting repair**: establish whether a common student protocol can retain the braking exceptions as well as the evasive targets without damaging original decisions. Use unchanged checked labels and per-class fitting diagnostics, preserve these models and TEST results, and only evaluate a selected repair on a new held-out panel. Do not begin another architecture search to explain a failure already observable on TRAIN. Any broader proposal experiment remains separately versioned.
