# Mission 18 — interpretation

The complete pedestrian study is verified. Stochastic forecasting has lower robust-margin error than the deterministic model in the six-group comparison. The direct predictor still has lower mean error; learned ranking does not improve the fixed shortlist. Useful uncertainty and recovery decisions remain separate tests.

All **1,152 main reference executions**, **21 fixed-endpoint fits**, and **six predetermined demonstrations with 18 native 1080p camera videos** are complete. The demonstration repeat check passes for 6/6 cases. Rendered reruns never replace the scored references. All six predetermined illustrations happen to be supported; they do not depict the 88 refuted and 28 unresolved confirmation executions. These are fixed-response demonstrations, not learned-student drives.

## What was tested

A car approaches an occluded pedestrian. The pedestrian either waits or crosses and pauses. Sensor delivery is delayed by 0, 2 or 3 seconds. From an original public cue, a model predicts recovery outcomes at a later query after either a nominal prefix or a short braking pulse. Immediate stopping, nominal following and observation-conditioned stopping are independently executed to the full 28-second horizon.

The 16 base groups are split 8/2/6 across TRAIN, validation and confirmation. All siblings stay together. Models receive delivered geometry and action history; the hidden behavior, release setting and future controls are excluded. The declared 50:50 mode mixture is an experimental distribution.

The stochastic architecture has a 64-unit recurrent state and a 16-dimensional Gaussian latent with learned prior, observation-conditioned posterior, observation likelihood and KL training. Imagination propagates the prescribed prefix with approximate 100 ms feedback. Recovery heads predict complete continuation outcomes; they do not internally simulate every continuation for 28 seconds.

## Physical references and coverage

| Split | Assigned | Supported | Refuted | Unresolved |
|---|---:|---:|---:|---:|
| development | 720 | 508 | 190 | 22 |
| confirmation | 432 | 316 | 88 | 28 |

These are counts of mode-specific physical executions, not independent scenes or numbers of learned decisions. Unresolved runs retain construction/matching masks and are not counted as supported. Independent physical failures remain refuted. Complete physical labels and robust compatible-mode labels are distinct.

## Prospective original-cue forecasting

Values below average the three fixed seeds; each seed uses group-macro metrics over the six independent confirmation groups. Lower MAE, Brier and NLL are better. The scalar control has only a nominal-support output and is evaluated on that same slice separately.

| Arm | Robust margin MAE | Robust support Brier | Progress MAE m | Physical margin NLL |
|---|---:|---:|---:|---:|
| direct | 0.19539 | 0.07175 | 25.197 | 0.1223 |
| finite_mode | 0.20708 | 0.08028 | 22.525 | -0.4224 |
| deterministic | 0.21219 | 0.08605 | 27.025 | -0.3933 |
| stochastic | 0.20347 | 0.07355 | 24.428 | -0.2918 |
| full | 0.20610 | 0.07270 | 24.849 | -0.4044 |
| no_terminal | 0.16519 | 0.05826 | 26.319 | 1.9023 |

Paired base-group bootstrap intervals retain siblings and seeds within each resampled group. They quantify uncertainty within this small constructed family, not across real traffic populations. Negative differences favor the first named arm.

| Comparison | MAE difference | 95% interval |
|---|---:|---|
| stochastic − deterministic | -0.00871 | [-0.01470, -0.00279] |
| stochastic − finite_mode | -0.00361 | [-0.00559, -0.00182] |
| full − stochastic | 0.00263 | [-0.00047, 0.00547] |

The full-profile objective changes the primary robust-margin MAE by +0.00263 relative to equal-label stochastic learning. This is the registered secondary comparison; it must be read with its interval and boundary/decision results rather than presented as a blanket benefit.

## Recovery-boundary recognition and admissions

The next table uses the conservative registered admission rule: predicted support probability at least 0.95 and predicted margin fifth percentile at least zero. Ordinary 0.5 classification and mean-margin sign errors are also retained in RESULTS.json. Neither rule certifies robust recovery.

| Arm | False admissions, mean over seeds | Refuted denominator | Missed supports, mean over seeds | Supported denominator | Correct gain endpoints / gains | Correct loss endpoints / losses |
|---|---:|---:|---:|---:|---|---|
| direct | 0.00 | 68 | 50.67 | 126 | 0.67 / 6 | 0.00 / 0 |
| finite_mode | 0.00 | 68 | 54.00 | 126 | 0.00 / 6 | 0.00 / 0 |
| deterministic | 0.00 | 68 | 54.00 | 126 | 0.00 / 6 | 0.00 / 0 |
| stochastic | 0.00 | 68 | 54.00 | 126 | 0.00 / 6 | 0.00 / 0 |
| full | 0.00 | 68 | 54.00 | 126 | 0.00 / 6 | 0.00 / 0 |
| no_terminal | 2.00 | 68 | 30.67 | 126 | 0.00 / 6 | 0.00 / 0 |

Transition columns require both earlier/later endpoint signs to be correct and include only resolved endpoint pairs. Their denominators count response pairs across both physical modes, delays and prefixes; they are clustered, not independent scenes.

## Scalar control, terminal targets and latent use

The history-only scalar predicts nominal-response robust support. TRAIN has 186 resolved nominal profiles, with supported fraction 0.1398. Constant target: **False**. The TRAIN-frequency constant achieves confirmation Brier 0.14762.

| Arm, same nominal slice | Confirmation Brier |
|---|---:|
| direct | 0.07706 |
| finite_mode | 0.08237 |
| deterministic | 0.10818 |
| stochastic | 0.07332 |
| full | 0.06968 |
| scalar | 0.05016 |
| no_terminal | 0.06522 |

Removing terminal terms changes qualified TRAIN targets in 2 independent groups: m18_g01, m18_g06. The prospectively specified terminal gate is enabled. Both physical and robust recovery targets, including their support labels, are changed in the enabled ablation; progress and dynamics remain shared objectives. Complete terminal evaluation remains unchanged.
The no-terminal-minus-stochastic confirmation MAE difference is -0.03829, with grouped 95% interval [-0.09276, 0.02441]. The gate establishes target sensitivity; it does not itself establish a favorable learning effect.

| Arm | Final training KL, mean | Forecast latent variance | Forecast margin sample variance |
|---|---:|---:|---:|
| stochastic | 2.03276 | 0.41659 | 0.0018318 |
| full | 2.35314 | 0.43021 | 0.0015789 |
| no_terminal | 1.80004 | 0.16089 | 0.0003255 |

Nonzero latent variability is not semantic mode coverage. The latent coordinates are not behavior IDs. OBSERVATION_DIAGNOSTICS.json separately measures future public-state error and sampled probability of delivered moving-pedestrian evidence, where that target is observable. It does not relabel that event as a probability of the hidden crossing mode.

## What additional observations change

| Arm | Cue robust margin MAE | Actual-query readout MAE |
|---|---:|---:|
| deterministic | 0.21219 | 0.21031 |
| stochastic | 0.20347 | 0.20067 |
| full | 0.20610 | 0.19953 |

The query column receives newly delivered history, so it is an information-update diagnostic rather than a fair substitute for the prospective cue prediction. Direct/finite-mode query readouts are saved but lack the causal arms’ matched query auxiliary supervision. Physical-mode likelihood, interval coverage and sharpness, and distinguished/indistinguishable slices are reported separately in DIAGNOSTICS.json.

## Does learned ranking help checked selection?

The TRAIN-only fixed shortlist was frozen as **immediate + conditioned** before confirmation. Each learned selector proposes immediate stopping plus one other response. Independent checks evaluate every compatible mode for each candidate, charging two or four branches versus three or six for exhaustive selection.

| Cue-ranked selector | Supported, mean over seeds | Assigned rows per seed | Mean regret among supported |
|---|---:|---:|---:|
| direct | 72.00 | 72 | 0.236 |
| finite_mode | 72.00 | 72 | 0.236 |
| deterministic | 72.00 | 72 | 0.236 |
| stochastic | 72.00 | 72 | 0.236 |
| full | 72.00 | 72 | 0.236 |
| no_terminal | 72.00 | 72 | 0.236 |

For the same cue-commitment rows, the fixed shortlist supports 72/72, exhaustive selection supports 72/72, and fixed/exhaustive choices agree on 68/72 rows. Paired mode rows remain clustered. Original-cue commitment checks all modes compatible at the cue; reached-history selection in RESULTS.json conditions separately on observations available at the later query.

This is a reference-backed decision analysis. It is not a new pedestrian student-driving result and does not show real-time on-road verification. Mission 17 supplies the completed checked-teacher → imitation → fresh driving comparison.

## Verification, costs and limitations

CLOSURE_VERIFICATION.json verifies source/data/checkpoint identities, all assignments, fixed update endpoints, checkpoint reload parity, public policy/delivery replay, matched histories and prospective public-input reconstruction. Forecasts are saved before physics advances at the cue and separately at the query. The raw archive preserves all failed and interrupted attempts. Four CARLA workers were used after an eight-worker host-memory failure; the infrastructure recovery changed no completed outcome.

Per-fit wall time and active parameter counts are in the fit receipts and DIAGNOSTICS.json. Every live inference reply records per-model time and peak CUDA allocation; cached requests do not remove charged physical checks. Reproduction boundaries and the approximate feedback controller are documented in REPRODUCTION.md.

The experiment is bounded to two declared pedestrian behaviors, a fixed map and sensor law, narrow parameter variations and six confirmation groups. Main labels are sampled physical evidence, not a continuous-time guarantee. The proposed profile objective, stochastic dynamics and terminal supervision must each be judged on its measured comparison; successful execution alone does not prove their benefit.

## Coursework contribution

Mission 18 closes the separately registered pedestrian successor study, genuine stochastic prior/posterior implementation, and explicitly defined scalar control. It adds terminal-sensitive evidence if the recorded gate passes. Combined with earlier initial-query work and Mission 17’s motorway teaching/imitation/driving experiment, it supplies the missing technical comparisons without erasing negative controls.

Reused infrastructure includes CARLA integration, native vehicle control, road/body checks and earlier pedestrian geometry. New coursework work here includes the grouped post-action dataset, synchronized causal interface, stochastic learning comparison, separate physical/robust heads, scalar control, prospective inference, bounded decision analysis and reproducible evidence release. Human individual contributions are not inferred from assistant activity. Final submission formatting, presentation and verified attribution remain separate delivery work.

## Qualification-aware probability and observation audit

The primary table uses all individually resolved numerical labels. To retain the declared 50:50 mode mixture, a separate complete-pair audit scores an action only when both corresponding physical-mode outcomes resolve. It retains **188/216 later-query physical action rows**, with the same exclusions for every model. All six groups remain represented. This is a conditional resolved-pair comparison; it does not impute the 28 missing rows. The prospective diagnostic clarification is in PROBABILISTIC_EVALUATION_NOTE.json.

| Arm | Complete-pair physical NLL | 90% interval coverage |
|---|---:|---:|
| direct | 0.07572 | 79.03% |
| finite_mode | -0.52708 | 93.03% |
| deterministic | -0.49505 | 94.81% |
| stochastic | -0.38535 | 90.20% |
| full | -0.50798 | 97.56% |
| no_terminal | 2.14460 | 94.15% |

The stochastic model improves robust-margin regression over deterministic propagation, but **does not improve physical-outcome likelihood**. On complete mode pairs its NLL is worse than deterministic by +0.10970 (grouped 95% interval [0.07117, 0.14629]) and finite-mode by +0.14173 [0.11910, 0.16572]. NLL is a continuous predictive-density score, so negative values are possible.

The full-profile objective improves physical NLL relative to equal-label stochastic learning by -0.12263 [-0.15300, -0.08887], and slightly improves robust-support Brier. Its robust-margin MAE is worse on average, and its recovery-transition and checked-choice results do not improve. The measured likelihood benefit should be retained; a blanket claim that the objective helps every recovery task, or helps nothing, would both be inaccurate.

## Do samples preserve different observable futures?

Twelve paired contexts have identical original-cue public inputs but different later moving-pedestrian observations. These are correlated conditions within six base groups. We score the empirical sample fraction showing a known, visible pedestrian moving faster than 0.5 m/s. An absent track in the paired waiting case is a negative observation event, not omitted evidence. Track identity is used only in this evaluation; no predictor receives it. Borrowed scoring slots are confirmed unknown/invisible in all 12 waiting counterparts.

| Arm | Both observation categories sampled, seeds 17 / 29 / 43 | Balanced event Brier, seed mean |
|---|---|---:|
| direct | 0/12 / 0/12 / 0/12 | 0.50000 |
| finite_mode | 12/12 / 12/12 / 12/12 | 0.25000 |
| deterministic | 0/12 / 0/12 / 0/12 | 0.50000 |
| stochastic | 12/12 / 0/12 / 12/12 | 0.46171 |
| full | 12/12 / 0/12 / 12/12 | 0.47015 |
| no_terminal | 0/12 / 0/12 / 0/12 | 0.50000 |

The finite-mode comparator retains both event alternatives in every tested pair. Stochastic/full samples do so in two seeds, while seed 29 collapses to one event category. Their probabilities remain substantially worse than the declared equal mixture on this observable-event diagnostic. This measures event coverage, not coherent complete hidden-mode trajectories or formal support coverage.

| Arm | Ego longitudinal forecast error m | Delivered pedestrian relative-longitudinal error m |
|---|---:|---:|
| direct | 29.482 | 39.397 |
| finite_mode | 0.026 | 34.416 |
| deterministic | 2.131 | 85.420 |
| stochastic | 1.072 | 119.964 |
| full | 1.623 | 120.691 |
| no_terminal | 1.916 | 113.008 |

Pedestrian geometry errors are scored only where the actual public value is known; unknown zeros are not treated as positions. Large errors expose a substantial decoder/geometry weakness despite useful coarse recovery readouts. These public-state diagnostics are descriptive: direct history has no dynamics decoder objective, and the finite-mode baseline has declared law structure. A nonzero latent KL is not evidence of a calibrated pedestrian belief.

## What observation updates actually achieve

For stochastic equal-label learning, actual-query robust-margin MAE improves only slightly, from 0.20347 to 0.20067. Among 60 resolved complete-pair action rows with distinguishing observations per seed, its outcome intervals contract in **37, 32 and 36** rows; **36, 31 and 36** of those contractions still cover the target. One previously covered target loses coverage in each seed. These are recovery-outcome intervals, not a posterior probability of the hidden behavior. Updates can also change results while histories remain indistinguishable; aggregate update gains alone do not establish successful mode identification.

## Classification evidence beyond resolved numerical margins

A qualified physical counterexample can refute robust support even if another compatible branch prevents resolving its numerical minimum. The supplementary classification audit therefore retains **198/216 resolved statuses: 126 supported and 72 refuted**, four more refutations than the primary numerical-margin slice. Eighteen remain unresolved. Stochastic/full models make zero conservative false admissions among these 72 refutations, while missing 54/126 supports in every seed. This conservative result is not a zero-error classifier: ordinary probability-0.5 errors are retained in PROBABILISTIC_DIAGNOSTICS.json.

## Terminal ablation: average error and false admission disagree

The no-terminal arm has lower aggregate robust-margin MAE (0.16519 versus 0.20347), but the grouped difference interval spans zero. It admits the same **two terminal-refuted conditioned responses in group m18_g11 in every seed**: waiting behavior, zero delivery delay, both prefixes. The ordinary stochastic arm avoids those admissions. These are two conditions in one independent group, not six independent discoveries. Removing terminal supervision also worsens complete-pair physical NLL to 2.14460. See TERMINAL_ADMISSION_DIAGNOSTIC.json. This establishes a concrete bounded failure mode that average margin error conceals; it does not establish a population-wide safety effect.

## Decision utility and component timing

Every learned cue-ranked selector returns exactly the same checked choices as the TRAIN-fixed immediate-plus-conditioned shortlist, across all 72 commitment rows and all seeds. All 72 choices are supported. Fixed and exhaustive choices agree on 68/72 rows; the fixed shortlist has mean supported-progress regret 0.23574 m. Thus learned ranking adds **no measured selection benefit**. These are checked reference decisions, not 72 new student drives.

All 56 confirmation ego-envelope violations occur at or after ego contact; none precedes contact. The full assigned panel has 92 ego-contact executions, including unresolved construction cases, which are not all qualified refutations. The envelope is often the minimum margin even on supported runs, so limiting-component counts should not be confused with failure causes. Projection and clipped-target counts remain in COMPONENT_TIMING.json.

## Measured computation and infrastructure accounting

The 21 fits total 966.3 summed fit-seconds; parallel elapsed time is different. Main reference execution totals 5502.4 summed seconds, excluding simulator startup/review. The campaign interval spans 109.2 minutes, including fitting and infrastructure gaps. There are 156 distinct cached confirmation requests. Their median all-model inference time is 0.0280 s and p95 is 1.0527 s on the tested RTX 5090; this is not an on-road latency guarantee.

Completed attempt logs do not count every killed/incomplete attempt. The eight-worker memory failure, source-snapshot guard interruption and final native Vulkan crash have separate archived evidence and recovery receipts. The crash left 18 unfinished assignments, which were rerun unchanged. No completed unfavorable outcome was replaced. SOURCE_AND_TIMING_VERIFICATION.json additionally verifies every archived source byte, per-run public frame/time identity, and forecast-before-completed-result ordering.

All 3276 model/request replays across 156 distinct prospective requests reproduce every saved recovery head, latent sample and decoded observation exactly on the same RTX 5090/software environment. See FORECAST_REPLAY_VERIFICATION.json. This is checkpoint/inference reproducibility, not a cross-platform guarantee.
