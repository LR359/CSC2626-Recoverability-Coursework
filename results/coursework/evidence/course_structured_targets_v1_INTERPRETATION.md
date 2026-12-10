# Mission 20: structured recovery targets and fresh decision qualification

## Target-information audit completed

All 432 existing Mission 19 outcomes were reconstructed from committed-interval, continuation and global constraints. Maximum component error is 3.55e-15. Original support statuses, terminal predicates, progress and applied-control rate maxima match. Full-horizon safety labels are unchanged. Native-road receipts are preserved, not re-measured offline.

| Development split | Previously tied supported pairs | Separated by future scalar | By original component vector (supplementary) | By continuation + terminal vector |
|---|---:|---:|---:|---:|
| train | 628 | 540 | 628 | 628 |
| validation | 391 | 333 | 391 | 391 |

![Target information](TARGET_INFORMATION.png)

The registered information gate passes on both splits. This demonstrates that constraint components retain differences hidden by the minimum scalar. The original full-horizon component vector is an essential control: if it already separates the pairs, temporal decomposition cannot be credited with that separation alone. Temporal decomposition additionally identifies when a constraint becomes committed; a learning advantage must be tested separately.

The envelope component itself does gain discrimination from temporal separation: the original envelope separates 0 TRAIN and 0 validation tied pairs, versus 538 and 333 for the continuation envelope. Full component counts are retained in `COMPONENT_CONTROL.json`; this is a descriptive control, not a new learning result.

Distinct targets are a necessary information check, not proof of learnability, beneficial gradients or improved decisions. Pair counts are correlated counterfactual comparisons, not independent experimental samples. The already examined Mission 19 validation groups remain development data.

## Safety semantics and timing

The partition uses the first actual unheld control application. Its first transition includes the previous state for swept-body geometry and retains finite-difference acceleration and previous applied control. Contacts are partitioned by the corresponding physics frame. Terminal spacing and stability retain their exact original windows and remain global. The native-road override is global because the historical receipt does not localize every failure. Earlier violations cannot be erased by a positive future target.

Committed does not mean already observed: the actuator hold after the decision is still future motion at planning time. Its realized margin is a supervised label, never a permitted query input. A later learning experiment must predict that shared interval from causal history/queue information and combine it with continuation constraints; it cannot feed recorded future hold outcomes into selection.

## Why a future minimum is not a progress score

| Split | Future-margin/progress discordant pairs | Tied | Concordant |
|---|---:|---:|---:|
| train | 291 | 135 | 213 |
| validation | 203 | 86 | 102 |

This supplementary rank table treats margin differences below 0.001 or progress differences within 0.1 m as ties. The frozen exact-sign diagnostic is retained in the original summary JSON. Neither table is an uncertainty estimate. A safer remaining margin and more progress are separate objectives. The future-only scalar must not replace full-horizon safety admission or be assumed to rank useful progress.

## Fresh crossed-timing pilot completed

288 executions and 403200 exact replayed controller ticks. Four TRAIN and two fresh development-validation base groups, each with four timing combinations. No confirmation results or new model fits.

**Registered decision: NO_GO_FOR_LEARNING_ON_THIS_PANEL.** Technical gate True; complete validation coverage False.

| Baseline | Supported / assigned | Mean complete-profile progress regret (m) | Groups | >1 m regret profiles |
|---|---:|---:|---|---:|
| fixed | 8/8 | 0.2879 | {'m20_va00': 0.0, 'm20_va01': 0.6717125957058366} | 1 |
| rule | 8/8 | 0.2568 | {'m20_va00': 0.0, 'm20_va01': 0.5992079008948773} | 1 |
| nearest | 8/8 | 0.2895 | {'m20_va00': 0.0, 'm20_va01': 0.6756163162855652} | 1 |

TRAIN-selected fixed shortlist: `B_g035, R_d16, B`. Threshold rule: `road_lateral_velocity <= 2.6626853468769696e-06`, with shortlists `BR_g06_s04_d22, B_g035, B` and `B_g035, R_d16, B`. These controls are fitted before scoring validation and receive no validation outcomes as proposal inputs.

The fitted rule splits on a near-zero lateral-velocity value. Its threshold should not be interpreted as a robust traffic rule; the independent fixed-shortlist result is important here. No semantic robustness claim is made for that small fitted threshold.


![Fresh pilot headroom](HEADROOM.png)

![All assigned continuations](PROFILES.png)


## Timing and recovery options (supplementary)

![Timing support](TIMING_SUPPORT.png)

Each cell counts supported actions only when all twelve labels qualify; incomplete cells are N/A. Rows are independent base groups and columns are correlated timing interventions. `TIMING_DIAGNOSTIC.json` retains paired gained/lost action sets, with unknown comparisons masked. This describes the finite library under the complete execution contract, not a general recoverability guarantee.

Sensor delay here delays the entire public perception packet used by the high-level policy. The low-level tracker continues using current measured ego proprioception, matching the original native runner. Exact replay checks both interfaces; this is a controlled observation contract, not a claim about a deployed sensor stack.


Qualified outcome counts: {'SUPPORTED': 127, 'REFUTED': 160, 'UNRESOLVED': 1}. Every assigned outcome is retained. Unresolved profiles do not certify the exhaustive ceiling.

The fixed, threshold and retrieval controls share all TRAIN labels and the same causal public inputs. They check three actions including B; the exhaustive reference checks twelve. Validation comprises two independent groups, not eight independent scene samples.

The pilot stops at its registered gate. Conditional training and student execution were not run; there was no outcome-driven resampling or threshold relaxation. The completed information audit remains useful, but it does not establish a learned safety or decision improvement.

Unresolved case: `pilot_m20_va01_d20_h80_R_d22`, with original quality failures ['TRAFFIC_ENVELOPE'] and affected traffic actors ['right_rear_sedan']. The ego margin is positive, but that does not override failed traffic qualification. Its entire profile is excluded from exhaustive-ceiling regret, leaving seven complete validation profiles in this pilot. The raw evidence is retained.

## Reproduction and evidence

See `course_structured_targets/README.md`, both registrations, the 36 per-profile decomposition records and the pilot per-run reference/replay receipts. Raw traces remain on the SSD. The compact review supports offline summary and baseline recomputation; physical replay requires the raw traces and CARLA runtime.
