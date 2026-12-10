# Direct recovery prediction: what the completed study establishes

All 20 registered fits, selected-checkpoint evaluations and exact output reload checks are complete. The remaining Mission 22 work is not complete.

The history Transformer reduces mean component-equal margin error by **42.3%** relative to the policy-only neural control (0.2152 versus 0.3733). The paired exploratory 95% interval for the absolute difference is -0.1986 to -0.1173 across 103 scored connected groups and five seeds. This supports the value of conditioning recovery prediction on the observed scene in this archive.

| Model | Margin MAE | False admissions among resolved admissions | Supported candidate retention | Admitted unknown candidates |
|---|---:|---:|---:|---:|
| History GRU | 0.2512 | 8.26% | 38.30% | 52.4 |
| History Transformer | 0.2152 | 8.01% | 51.37% | 94.0 |
| Last augmented observation | 0.2304 | 7.53% | 51.52% | 97.0 |
| Policy only | 0.3733 | 32.78% | 7.19% | 24.2 |
| History trees (fixed control) | 0.2063 | 1.96% | 27.78% | 16 |

Decision statistics are five-seed means for neural models and the existing fixed tree result. All use the same 2,207 candidate entries across 214 retrospective profiles; 1,574 have numerical margins. Thresholds remain the registered +0.03 admission and -0.03 refutation cutoffs. Unknown admissions are neither successes nor failures and are not included in the resolved-admission failure denominator.

The Transformer has lower mean error than the GRU (0.2512), with an exploratory paired difference interval excluding zero. Its advantage over the last augmented observation (0.2304) is uncertain: the paired interval is -0.0346 to +0.0036. The last observation contains derived motion/controller measurements, so this is not a memory-free sensor snapshot.

History trees retain the best mean error (0.2063). The Transformer-minus-tree interval is -0.0194 to +0.0356, so this study does not establish superiority or equivalence. At the fixed threshold, the Transformer retains more reference-supported candidates (51.4% versus 27.8%) but has more false admissions among resolved admissions (8.0% versus 2.0%) and more unknown admissions. This is a measured tradeoff, not a safety improvement.

The last-observation model also retains about 51.5% of supported candidates. Thus the results support informative scene inputs and a competitive Transformer baseline, while leaving the incremental value of temporal history unresolved. They do not demonstrate a world-model, profile-distance, policy-transfer or student-execution advantage.

The next registered world-model block must beat these strong direct controls under its declared scope. The equal-label distance × successor-consistency factorial, unfamiliar-policy tests and checked student loop remain the decisive original-proposal experiments. Do not tune current models or admission thresholds using these retrospective test outcomes.

The two generated figures were visually inspected: all labels, seed markers, control lines and learning curves are visible. Full per-case/engine metrics, all five seeds, uncertainty diagnostics and incomplete-bound accounting remain in DIRECT_ARCHIVE_RESULTS_V1.json.
