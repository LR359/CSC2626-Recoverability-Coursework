# Student fitting repair: completed development experiment

**Development gate: NOT PASSED — no fresh confirmation was authorized by the registered rule.**

Training fitting succeeds, but transfer is partial: checked learner-validation support improves from **20/36 to 24/36** and target agreement from **20/34 to 24/34**, with no lost supported decisions. Four of nine matched pairs improve and five remain unchanged. All four changed assignments share **one distinct validation history**, in the occupied context of `s2pv01`; they are not four independent recoveries. The all-nine gate is not passed, and no fresh repaired-student confirmation was run.

The repair applies TRAIN-only feature standardization to the existing recurrent student. The model architecture, labels, optimizer, 600 updates, seeds, controller, authority timing and safety envelope are unchanged. Both conditions use the same initial tensors. All nine controls exactly reproduce the earlier post-correction model tensors.

## Training result

The input has 100 existing observation/control features. A 64-unit tanh encoder and 64-unit GRU feed the initial-plan and six-continuation heads. Standardization adds no observation or capacity: it subtracts TRAIN means and divides by TRAIN standard deviations (floor 0.01), leaving visibility/known/activation masks unchanged. The shared representation and both heads still train together.

All nine standardized students fit all 106 positive learner targets, including the 14 missed braking labels. Those 14 labels represent only two distinct histories in one TRAIN parameter group; they are not 14 independent rare scenes. The controls fit 92/106. Original TRAIN cue agreement improves from 103/108 to 108/108; original successor agreement remains 108/108. This establishes that the fixed architecture and update budget can fit these labels after changing feature conditioning. It does not establish transfer or recoverability improvement.

The TRAIN audit found strongly opposing braking/evasion shared gradients (cosines near −1). Standardization is a controlled intervention supported by that diagnosis, not proof that scaling is the only cause. No class weights or extra updates were introduced.

## Execution-state audit

The read-only audit covers all 108 historical TRAIN acquisitions. Their inputs reduce to 24 distinct histories. Six input classes contain different selected plans and pending execution states across models. Thus the bare observation/applied-control history is not a complete description of known execution state across these controllers. However, there are zero within-model mixed-state classes or contradictory positive-target classes in these data. The six mixed-plan classes each retain a single positive target, so this aliasing does not explain the missed braking labels in the collected data. A fixed student/runtime knows its own weights and earlier choice; these findings do not prove its task is unobservable.

In 96/108 acquisitions, all 50 ticks before the second decision remain held. The state audit uses the last tick before that decision, avoiding its queue reset. This experiment therefore retains the earlier delayed-execution setting; it does not demonstrate replanning after an executed maneuver. Causal plan/queue/phase inputs and post-execution timing remain separate interventions. See `EXECUTION_STATE_AUDIT.json`.

## Independently checked learner validation

The campaign completed 252 CARLA runs: 36 frozen-baseline acquisitions and 216 continuation checks. All 352,800 controller ticks replay exactly, and all 216 continuation prefixes match. There are four contexts from **two independent parameter groups**, with 8 distinct input arrays among 36 assigned histories. These are baseline-reached states, not physical rollouts of the repaired student.

Recorded simulation/qualification time sums to 126.9 minutes across all assignments (mean 30.22 seconds per job). These JOB_DONE timings exclude server startup and post-execution replay; they are not elapsed parallel wall time or an online-search latency estimate.

All-six diagnostic action outcomes: {'supported': 88, 'refuted': 128}. The teacher still uses three checks per reached state (108 charged teaching checks); the complete six-action audit adds 108 checks. Unresolved outcomes remain unknown.

There are 34 positive teacher targets and two no-positive shortlists. In both no-positive cases, the six-action diagnostic finds supported `B_g06` outside the original three checked proposals. Those cases are **teacher-search misses**, not proof that the state is unrecoverable. They remain no-positive teaching rows; the extra diagnostic label is not retroactively inserted into training or teacher targets.

| Teacher / seed | Target agreement, control → repair | Checked support, control → repair | Refuted, control → repair | Informative braking exception | Gate |
|---|---:|---:|---:|---|---|
| equal_label_causal_seed17 | 2/4 → 3/4 | 2/4 → 3/4 | 2 → 1 | True | Pass |
| full_causal_seed17 | 2/4 → 3/4 | 2/4 → 3/4 | 2 → 1 | True | Pass |
| full_no_propagation_seed17 | 2/4 → 3/4 | 2/4 → 3/4 | 2 → 1 | True | Pass |
| equal_label_causal_seed29 | 2/3 → 3/3 | 2/4 → 3/4 | 2 → 1 | True | Pass |
| full_causal_seed29 | 3/4 → 3/4 | 3/4 → 3/4 | 1 → 1 | True | Not passed |
| full_no_propagation_seed29 | 2/3 → 2/3 | 2/4 → 2/4 | 2 → 2 | True | Not passed |
| equal_label_causal_seed43 | 2/4 → 2/4 | 2/4 → 2/4 | 2 → 2 | True | Not passed |
| full_causal_seed43 | 3/4 → 3/4 | 3/4 → 3/4 | 1 → 1 | True | Not passed |
| full_no_propagation_seed43 | 2/4 → 2/4 | 2/4 → 2/4 | 2 → 2 | True | Not passed |

Negative constraint counts among refuted selected actions: {'control': {'envelope': 16}, 'standardized': {'envelope': 12}}. Selected-action contact counts: {'control': 0, 'standardized': 0}. These are counterfactual action checks on baseline-reached histories, not actual repaired-student executions. Full components and unresolved quality flags are retained in `SELECTED_ACTION_DIAGNOSTIC.json`.

Gate reasons by model:

- equal_label_causal_seed17: All criteria passed.
- full_causal_seed17: All criteria passed.
- full_no_propagation_seed17: All criteria passed.
- equal_label_causal_seed29: All criteria passed.
- full_causal_seed29: No learner validation agreement improvement.
- full_no_propagation_seed29: No learner validation agreement improvement.
- equal_label_causal_seed43: No learner validation agreement improvement.
- full_causal_seed43: No learner validation agreement improvement.
- full_no_propagation_seed43: No learner validation agreement improvement.

Unknown selections and original-validation results are retained in `DEVELOPMENT_RESULTS.json`; the gate requires no increase in refuted/unknown choices, no group support loss, improved target agreement, informative braking exceptions and no original-decision regression. All nine models must pass. Repeated seeds are not independent scenarios.

## Teacher shortlist diagnosis

A fixed shortlist selected only on exhaustive TRAIN references is `BR/h0.5/BR`, `BR/h0.5/R_d16`, plus mandatory `cue/B`. It uses three checks at query time, just like the learned teachers. Its offline design used 253 candidate pairs and exhaustive TRAIN labels, so this is not equal total information cost.

On four original validation contexts it provides supported choices in 4/4, mean progress 483.22 m, and includes the exhaustive progress-best choice in 3/4. Learned teachers provide 4/4 supported choices each, with mean progress 242.77–373.32 m and include that reference in 0/4 each.

An oracle that ranks by true margin still reaches only 252.55 m and includes the progress-best choice in 0/4. It sees all 24 outcomes and is strictly a nondeployable diagnostic. This points to a ranking-objective mismatch: prioritizing the largest margins can exclude supported high-progress candidates even with perfect margin predictions. The retrospective result does not demonstrate a new physical student or a faster online search.

## Numerical amendment and limits

Folding standardization into the first layer failed the strict probability parity test (0.00022918 versus 1e−5). That failed attempt is preserved. The amended export applies mean/scale explicitly, reproduces already-fitted tensors exactly and retains the original tolerance. All 18 final exports pass, including the newly collected validation histories.

No historical confirmation outcome was used for fitting or model selection. No controller/timing change, stochastic world-model architecture or additional scene family is claimed. Previous negative physical results remain unchanged. This bounded experiment closes a fitting hypothesis, not the entire coursework proposal.

## Reproduction and evidence

Read `configs/course_student_repair/protocol_v1.json`, `FIT_PROTOCOL.json`, `EXPORT_AMENDMENT.json`, and `EVALUATION_FREEZE.json` in that order. `FITTED_MODELS_V2.json` identifies the 18 final checkpoints. `VALIDATION_DATASET.json` retains every assignment and six checked action outcomes. `CLOSURE_VERIFICATION.json` binds all 252 raw receipts and trace hashes.

From the repository root, `.venv-m07/bin/python -m course_student_repair.evaluate` reruns the offline development comparison; `.venv-m07/bin/python -m course_student_repair.close` verifies the raw evidence and regenerates this report. Physical acquisition uses the CARLA Python environment; the explicit-normalization runtime must be used for any separately registered repaired-student execution.
