# Mission 17 — learning recovery after an applied action

All **1,944 scored executions, 15 predictor fits and 12 continuation-student fits are complete**. All assigned outcomes remain in the archive. The result is mixed: learned causal prediction improves average margin error modestly over trained constant-velocity propagation, but the fixed shortlist remains the strongest simple downstream competitor. The added full-profile objective does not improve the registered aggregate result.

## What was tested

Fourteen new independent motorway parameter groups were split before outcomes: six TRAIN, two validation and six confirmation. Each has occupied, intermediate and open receiving-lane arrangements, two prescribed initial plans and matched earlier/post-action decision times. The 1,008 references cover 168 six-action profiles. The 936 fresh comparison drives contain 864 student executions and 72 baseline executions. Six native-camera demonstration reruns are outside the scored count.

Forecasts start at the original cue and see only public history, declared plan, horizon and candidate descriptor. Students receive observations available at the later post-action decision. Their task is one continuation after a prescribed initial response. Better student decisions do not by themselves validate an original-cue forecast. Actual-successor and recorded-control diagnostics use extra information and are reported separately.

## Forecasting: useful regression, incomplete boundary recognition

| Predictor | Post-action margin MAE, seed mean | Progress MAE (m), seed mean | False admissions, seeds 17/29/43 | Missed supports | Exact support sets /35 |
|---|---:|---:|---|---|---|
| direct_conditioned | 0.21554 | 7.85 | 1 / 1 / 1 | 36 / 49 / 45 | 17 / 13 / 14 |
| trained_cv_clock | 0.11798 | 7.50 | 1 / 1 / 1 | 6 / 6 / 6 | 30 / 30 / 30 |
| equal_label_causal | 0.11430 | 8.08 | 1 / 1 / 1 | 6 / 6 / 11 | 30 / 30 / 25 |
| full_profile_causal | 0.12550 | 8.12 | 1 / 1 / 1 | 8 / 6 / 28 | 28 / 30 / 18 |
| equal_label_no_terminal | 0.11430 | 8.08 | 1 / 1 / 1 | 6 / 6 / 11 | 30 / 30 / 25 |

These metrics use 215 qualified action outcomes out of 216 assigned at the later horizon: 125 supported, 90 refuted and one unresolved. Exact support sets use 35 complete profiles out of 36 assigned. Across both confirmation horizons, 431/432 references qualify. TRAIN qualifies 432/432 and validation 143/144. Unresolved constructions are retained and masked, not silently counted as successes.

Equal-label causal minus direct MAE is **−0.10124**, with a 95% grouped bootstrap interval [−0.10647, −0.09530]. Causal minus trained CV/clock is **−0.00369** [−0.00461, −0.00269]: about 3.1% lower error. Causal seed 17 loses to its matched CV seed. This is a small seed-averaged complete-system advantage; the causal system also has actual-margin/dynamics objectives, so it is not exclusive attribution to its neural transition.

Full minus equal-label MAE is **+0.01120** [0.00920, 0.01388]. Its seed 29 is individually better, but choosing that seed would abandon the registered comparison. All uncertainty resamples six independent base groups, keeping correlated corridor/plan/timing/action siblings and all three seeds together. Six groups provide limited generalization evidence. The margin improvement does not extend to progress regression: causal progress MAE is 8.08 m versus 7.50 m for trained CV and 7.85 m for direct prediction.

The 215 qualified earlier/later action pairs contain 35 gains of support, 13 losses and 167 unchanged outcomes. Equal-label recognizes both endpoint signs for 5/9/7 gains and 9/3/8 losses across seeds. CV recognizes 0/8/9 gains and 9/7/8 losses. Full recognizes 0/0/0 gains and 0/0/10 losses. Thus better average error has not established reliable recovery-boundary recognition or a consistent causal advantage on lost options. Full transition rows, margin-change errors and unchanged-pair errors are retained in RESULTS.json.

## Teachers: the fixed shortlist matches the exhaustive ceiling

Every teacher selects a reference-supported action at all 36 later confirmation states. The TRAIN-selected shortlist and the separately frozen pilot shortlist are the same set: `{B, B_g06, R_d16}`. Both achieve 354.593 m mean progress and zero regret to the six-action exhaustive reference at every state. Most learned teachers achieve 354.113 m (0.480 m regret); full seed 43 achieves 354.353 m (0.240 m regret). Always-B achieves 226.129 m. There is no learned-teacher advantage over the fixed shortlist.

Each budgeted teacher pays three full-horizon checks, including B. Exhaustive selection pays six. The fixed shortlist also required 216 offline TRAIN design checks; predictors use 432 TRAIN reference labels. Shared cached reference branches do not make those checks free and do not measure on-road latency. B_g06 denotes 0.6 g braking; R_d16 has a 1.6-second maneuver duration, not a 1.6-second delay.

## Fresh physical students: checking helps one failure state

| Student or baseline | Mode | Supported / assigned | Refuted | Contacts | Mean supported progress (m) |
|---|---|---:|---:|---:|---:|
| direct_conditioned | raw | 105/108 | 3 | 0 | 350.181 |
| direct_conditioned | checked | 108/108 | 0 | 0 | 354.477 |
| equal_label_causal | raw | 105/108 | 3 | 0 | 350.181 |
| equal_label_causal | checked | 108/108 | 0 | 0 | 354.477 |
| full_profile_causal | raw | 105/108 | 3 | 0 | 350.263 |
| full_profile_causal | checked | 108/108 | 0 | 0 | 354.556 |
| fixed_train_shortlist | raw | 108/108 | 0 | 0 | 354.593 |
| fixed_train_shortlist | checked | 108/108 | 0 | 0 | 354.593 |
| always_B | baseline | 36/36 | 0 | 0 | 226.129 |
| exhaustive_reference | baseline | 36/36 | 0 | 0 | 354.593 |

All 936 fresh physical results are qualified; none is unresolved, and none has ego contact. There are no status disagreements or margin differences above 0.02 against the selected references. These are fresh trajectories, not just selection-table entries.

The nine raw refutations all occur at **one distinct state**, `m17_co00_open_p1_post_action`, for the three learned-teacher sources and all three seeds. They select BR_s02_d18 and violate the unchanged acceleration envelope (margin −0.02691368), without a collision. The violated constraint is the positive longitudinal acceleration cap: one sample at 15.32 s reaches 5.1673 m/s² against the unchanged 0.5 g (4.903325 m/s²) limit. It is not a combined road-plane acceleration-over-g event. Do not count these as nine independent scenario failures or describe the envelope failure as a crash. The complete component and first-failure timing records are retained.

Checking raises each learned-teacher student from 105/108 to 108/108 supported. For equal-label, the paired support change is +2.78 percentage points, grouped interval [0, 8.33]. Among the same 105 jointly supported pairs, checking adds only 0.326 m mean group progress [0.217, 0.412]. The larger difference between the two unconditional supported-progress means partly reflects different coverage.

Equal-label raw versus fixed-shortlist raw loses 2.78 percentage points of support [−8.33, 0] and 0.448 m of jointly supported group-mean progress [−0.509, −0.374]. Equal-label raw versus always-B gains 123.85 m on jointly supported pairs [110.43, 134.88], but loses support. The fixed-shortlist student achieves the exhaustive ceiling with 108/108 raw support; improved progress over braking is therefore not evidence that learned imagination was necessary here.

All 12 students fit every positive TRAIN target (36/36) and validation target (12/12), including braking targets. Nevertheless, this does not prevent the held-out raw violation. There are only three distinct TRAIN target sets and seven unique exported parameter sets across the 12 fits. Direct/equal/full seed 17 are identical, as are their seed 29 fits; direct/equal seed 43 also coincide. Repeated fits are not twelve independent policies or additional independent scenes. STUDENT_TARGET_IDENTITIES.json records the equivalence groups.

Checked execution checks the top two non-B student choices plus B at an exactly matched reached prefix. It is a simulation-based verification benchmark under the declared actor law, with three charged checks per decision. It is not a real-time on-road safety oracle. Raw execution retains the common low-level controller/projection but has no high-level outcome check.

## Label limits, ablation and diagnostics

TRAIN contains 52 mixed and 20 all-supported profiles; validation contains 17 mixed, six all-supported and one unresolved. TRAIN has 36 earlier/later gains and 15 losses across all six base groups; validation has 12 gains and two losses across both groups. The dataset therefore contains nontrivial temporal changes. However, later occupied TRAIN states share the two-braking-action support pattern and open states support all six actions; intermediate states provide several patterns. Corridor occupancy is a strong shortcut risk, and temporal contrast also changes the continuation release/queue timing. The results do not isolate physical dynamics from elapsed time or queue effects. DATA_AUDIT.json preserves these design-role and observed-type distinctions.

Removing terminal components changes **zero targets** in TRAIN, validation and confirmation. The no-terminal and equal-label fits/predictions coincide. This completes the ablation implementation but leaves its scientific effect unidentified; it does not show that terminal supervision is unnecessary. Full terminal checks remain active in evaluation.

| Reference subset | Qualified / assigned | Clipped targets | Raw margin range | Assigned contacts |
|---|---:|---:|---|---:|
| train/early | 216/216 | 46 | -26.14934 to 0.27244 | 46 |
| train/post_action | 216/216 | 88 | -55.29090 to 0.06870 | 89 |
| validation/early | 72/72 | 15 | -25.82729 to 0.27359 | 15 |
| validation/post_action | 71/72 | 29 | -28.07682 to 0.06524 | 29 |
| confirmation/early | 216/216 | 46 | -53.97163 to 0.27455 | 46 |
| confirmation/post_action | 215/216 | 88 | -28.60597 to 0.06865 | 88 |

Reference rows enumerate counterfactual actions, not the success rate of a deployed policy. Raw components and clipping counts are in REPORT_SUPPLEMENT.json; the training target is clipped while raw margins remain preserved. The minimum component cannot establish the first cause of a contact. FIRST_FAILURE_TIMING.json separately records first contact, first acceleration norm over g and first native road failure; terminal predicates remain end-of-horizon checks. ENVELOPE_FAILURE_TIMING.json supplements the frozen norm diagnostic with all four original envelope inequalities and both measured and finite-difference components, reproducing every recorded envelope violation count and minimum. This is a post-outcome descriptive audit, not a changed primary metric or threshold.

RESULTS.json also reports the prospectively assigned contrast (occupied/intermediate) and benign (open) subsets, without relabelling them by outcomes. Actual-history and recorded-control readouts are post-confirmation diagnostics. No-propagation from a causal checkpoint is distinct from the separately trained direct control.

## Post-confirmation diagnostics and compute

Diagnostic margin MAE below combines both decision horizons (431 qualified / 432 assigned) and averages all three seeds. It is not the primary post-action table. Recorded controls and actual later history provide extra information; applying these readouts also changes their input distribution. These are diagnostics of the frozen systems, not optimized oracle baselines. The no-propagation readout reuses the same checkpoint and is not the separately trained direct model.

| Arm | Forecast replay | No propagation | Recorded controls | Actual later history |
|---|---:|---:|---:|---:|
| direct_conditioned | 0.19661 | 0.19661 | not applicable | 0.36257 |
| trained_cv_clock | 0.09461 | 0.65308 | not applicable | 0.60549 |
| equal_label_causal | 0.09083 | 0.48090 | 0.12916 | 0.09332 |
| full_profile_causal | 0.10328 | 0.43869 | 0.16384 | 0.09826 |

Small float differences between diagnostic forecast replay and prospective stored forecasts do not replace the prospective values used for primary comparisons.

| Predictor | Total parameters | Trainable parameters | Mean fit wall time (s) |
|---|---:|---:|---:|
| direct_conditioned | 75957 | 49106 | 6.8 |
| trained_cv_clock | 75957 | 49106 | 135.0 |
| equal_label_causal | 75957 | 75957 | 156.7 |
| full_profile_causal | 75957 | 75957 | 160.9 |
| equal_label_no_terminal | 75957 | 75957 | 156.0 |

Summed scored simulator job wall time is 8.9 hours; summed predictor fit time is 0.5 hours and summed student fit time is 0.2 minutes. Fits and simulator workers ran concurrently, so these sums are not campaign elapsed time. Server startup/audit are excluded; this is not on-road latency. RTX 5090 CUDA was used for the predictor fits.

## Verification, delivery and contribution

The closure integrity audit verifies all 1,944 job identities, raw/reference hashes, source/data/checkpoint freezes, empty command barriers and recorded exact replay receipts for **2,721,600 ticks**. This closure audit verifies existing replay evidence; it is not an additional simulation campaign. Predictor checkpoint reload errors are zero; student Torch/NumPy probability errors are below 1e-5 with equal argmax choices. Focused interface tests, finite CUDA gradients and future-input isolation passed before confirmation.

One pre-trajectory CARLA map-metadata timeout was archived and retried under the identical frozen assignment. No completed outcome was overwritten and no confirmation-driven retuning occurred. The fit receipt was preserved byte-for-byte as STUDENT_FITS_COMPLETE.json before the frozen physical collector reused STUDENTS_COMPLETE.json for its 936-run phase receipt. ATTEMPTS.jsonl and EXECUTION_RECOVERY.json preserve this operational history. The final timing scan was parallelized by running the unchanged frozen function over disjoint assignments; ordered coverage and serial sample equality passed before its output was used. PARALLEL_ANALYSIS_VERIFICATION.json and ANALYSIS_RUNTIME_RECOVERY.json preserve that runtime change.

Six illustrations were selected before results: the first confirmation group, unswitched cue/BR plan, occupied/open corridors, equal-label seed-17 raw/checked and always-B. Each has complete 28-second dashcam, overhead and conflict views at native Epic 1920×1080/25fps. They do not show the switched-plan failure state and are not a visual census of every result. All 18 videos fully decode, and all six reruns have zero position, speed, applied-control and margin differences from their scored sources. Native frame samples and both figures were visually inspected.

The LLM archive includes source, settings, compact evidence for every assignment, frozen weights, original-cue inputs and arrays. Full raw traces and trusted controller pickle caches remain on the project SSD. The package supports independent prediction replay and evidence inspection; complete retraining/CARLA re-execution also requires the excluded raw history/controller caches and simulator setup. REPRODUCTION.md gives these limits explicitly.

The new contribution is the registered applied-action experiment, matched earlier/later profiles, trained simple-propagation control, causal prediction/teacher integration and physical raw-versus-checked comparison, with all negative controls retained. The CARLA integration, low-level emergency controllers, reference evaluator and earlier scenario construction are reused infrastructure. See CONTRIBUTION_RECORD.md for this distinction.

**Mission 17 completes this bounded experiment, not the entire coursework proposal.** Genuine stochastic latent prior/posterior dynamics, a separately defined history-only scalar safety-head control, second-family successor/imagination evidence, final report/presentation and verified individual attribution remain. The earlier timing pilot’s failed all-context readiness gate remains failed. The experiment observes early braking after two prescribed initial responses, not mid-lane-change recovery, indefinite replanning or broad safety generalization.
