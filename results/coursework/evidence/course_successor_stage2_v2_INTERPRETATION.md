# Stage 2: successor learning and policy-driven imagination

The main amended experiment is complete: 288 TRAIN executions, 96 validation
executions, 21 world-model fits, and 1,134 fresh confirmation assignments. Of the
confirmation assignments, 1,129 have resolved physical labels. All assigned
trajectories completed; their 1,587,600 controller ticks replay correctly.
Five unresolved outcomes remain in coverage accounting.

The experiment provides a positive result for supervising recovery margins on
imagined successor states. It does not establish a benefit for the complete
profile-distance objective, and prediction signs remain imperfect.

## Positive-horizon confirmation

Each model is evaluated on 972 assigned successor candidates (967 resolved),
across six independent base groups. Values below average the three model seeds'
macro-base-group margin errors. All-query results remain in the full analysis.

| Objective | Actual successor history | No propagation | Recorded controls | Causal policy-driven |
| --- | ---: | ---: | ---: | ---: |
| Direct history | 0.3440 | 0.6758 | — | — |
| Prediction-only representation probe | 0.5983 | 0.7437 | 0.6724 | 0.7095 |
| Local margin, no imagined supervision | 0.2954 | 0.6599 | 0.9424 | 0.8821 |
| Equal-label imagined-margin supervision | 0.3274 | 0.6638 | 0.3452 | 0.3167 |
| Observed-history profile objective | 0.3294 | 0.6628 | 0.2815 | 0.2816 |
| Imagined-profile objective | 0.2957 | 0.6922 | 0.3126 | 0.2950 |
| Full combined profile objective | 0.3476 | 0.6646 | 0.3325 | 0.3651 |

For equal-label learning, the paired causal-minus-no-propagation successor MAE
is **−0.3470**, with a descriptive independent-group bootstrap interval
**[−0.3808, −0.3147]**. For the local-margin model without imagined-state recovery
supervision, propagation instead increases error by **0.2222 [0.1972, 0.2475]**.
This supports the usefulness of training the recovery readout on the states that
the model actually imagines in this setup.

The full objective has higher causal MAE than equal-label in all six base groups
when paired seeds are averaged. The registered all-query difference is
**+0.0411 [0.0343, 0.0463]**. The local-profile arm has the smallest aggregate
successor error in this panel, but it was not selected retrospectively as the
downstream teacher. The prospectively registered equal-label, full causal, and
full no-propagation teacher arms remain unchanged.

## Signs and scope

Equal-label causal false admissions are **20, 15, and 90** across the three seeds;
missed supported successor options are **94, 89, and 54**. Full causal false
admissions are **87, 65, and 99**, with **46, 92, and 43** missed supported options.
Lower average numerical error is therefore not equivalent to reliable recovery
boundary recognition. Independent checking remains required by the downstream
experiment.

All model checkpoints were frozen before confirmation. The independent unit is
the base scene group, not a candidate, corridor sibling, horizon, or random seed.
The causal adapter receives predicted feedback and generated controls; recorded
future controls belong to a separate diagnostic mode. Its geometric decoder is
approximate, and the model remains a deterministic residual GRU, not a stochastic
latent belief model. These results establish neither general traffic safety nor
unrestricted policy transfer.

The no-propagation control keeps the original query representation unchanged.
The propagated adapter combines learned residual dynamics with a constant-velocity
baseline and exact updates of known clock/action fields. Its improvement over no
propagation therefore tests that complete adapter, not the neural transition in
isolation. No separate clock-only propagation control was run. The equal-label
versus local-margin comparison still uses the same adapter architecture and
isolates the added imagined-margin training objective under the registered design.

## Familiar-structure successor subset

The analysis also isolates BR prefixes, occupied/open corridors and the six seen
continuation settings, at positive horizons. These are fresh confirmation base
groups under familiar training structure: **216 assigned and resolved candidates**.
This is a subset of the main confirmation panel, not another set of executions.

| Objective | Actual history | No propagation | Recorded controls | Policy-driven |
| --- | ---: | ---: | ---: | ---: |
| Local margin | 0.1026 | 0.4927 | 0.9343 | 0.8726 |
| Equal label | 0.1011 | 0.4933 | 0.1127 | 0.0946 |
| Observed profile | 0.1033 | 0.4930 | 0.1002 | 0.1023 |
| Imagined profile | 0.1079 | 0.5270 | 0.1352 | 0.1215 |
| Full profile | 0.1182 | 0.4901 | 0.1532 | 0.1218 |

These descriptive three-seed means show that imagined-margin supervision also
helps under the structures used in training. The harder combined-transfer panel
has larger error. Neither slice establishes reliable support-sign recognition,
and neither was used to change the prospectively registered downstream arms.
The exact values are under `in_support_successors` in the analysis JSON.

## What this closes

The successor-data, matched-loss and causal-imagination comparison is complete.
Checked teacher quality, student execution, and learner-state correction are
separate downstream experiments. Their execution must not be inferred from the
world-model numbers above.

The exact source is `CONFIRMATION_ANALYSIS.json`; it includes all seven arms,
three seeds, four modes where applicable, assigned coverage, prefix validity,
horizon/corridor/continuation-transfer breakdowns, and paired intervals.
