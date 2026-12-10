# Data, frozen assets and information boundaries

## Included, self-contained
`examples/synthetic_contract` contains the synthetic raw fixture and processed output: numeric supported/refuted cases, an unresolved missing-world entry, and separate invalid evidence. It tests the interface, not physical validity. Missing-cue synthetic rows use an explicitly declared tick-1 query for the bounded adapter exercise. The unresolved invalid record has no sequence: it remains in accounting with a masked target and is not silently fabricated into a training sequence.

`examples/real_frozen_mini` contains three corrected held profiles, all 23 candidate entries, original sequence arrays, the global feature specification, original policy-program schema, candidate vectors, complete world/profile target records, masks, exact TRAIN normalizer and selected T/seed11 weights. Only optimizer state was removed from the checkpoint; model tensors are unchanged. Source and exported checkpoint hashes are in its manifest. This mini sample is not a new dataset build and never refits normalization.

`examples/motorway_replay` contains three confirmation histories, complete six-action reference outcomes and the full-profile/seed17 student NumPy weights. `examples/ASSET_HASHES.json` binds all mini data and feature assets. Any mismatch fails before archive inference; there is no padding/truncation or vocabulary re-sorting fallback.

## Full inputs
The default demonstration needs no external assets. For full archive fitting, supply a directory containing every relative path in `configs/archive_external_assets.json` (about 1.03 GB total). This is the **corrected processed cache and registered schedules**, not merely the teammate v3 sequence ZIP. The wrapper checks exact size and SHA256 before fitting. Relevant roots are `lineage_repair_data_v1/profile_cache_v2/archive`, `lineage_repair_data_v1/normalization_v1/archive.json`, and `lineage_schedules_v1`.

For controlled motorway fitting, provide the exact files in `configs/motorway_external_assets.json` directly beneath `--data-root`. These include TRAIN/validation arrays and controller packets, registration, jobs and learning freeze. `scripts/train_controlled.py` creates a fresh execution workspace, preserves source/data/config hash gates and links input files read-only by convention; model outputs go to its separate workspace.

Full datasets are distributed separately. Request access from the project team and verify files against the supplied manifests. The original v3 sequence release alone is insufficient to reproduce the corrected experiment. Original local locations are recorded solely as provenance, never used as runtime fallbacks.

## Preserved contracts
- `fred_scenariorunner:RC02` and `teammate_rcx:RC02` are different catalogues. `victor-v1` and `kent-v1` keep native evaluator semantics.
- Delivered yaw is in degrees, lateral positive right. `observed_history` converts once to radians; Victor past action indexing is shifted by one tick, Kent indexing follows its recorder convention.
- History ends at `decision_step - 1`. Future and hidden reference information cannot enter the ordinary history tensors.
- The v2 corrected provenance overlay unions weather parents (including RC18/RC12), look-alikes and declared RC19 relationships. Its component assignments and upstream splits are both retained. Integration tests require disjoint connected components and TRAIN-only normalizer membership.
- Unresolved is unknown, not FAIL. Missing worlds do not become exact robust margins. Physically invalid evidence is distinct from a refuted valid continuation.
- New `UNRESOLVED` raw records use `learning_compatibility.json` schema `unresolved-compat-v1`; source label/reason remain untouched and all learning outcome masks are false. The legacy `wmdata` builder deliberately rejects that raw label. Do not combine these records with legacy frozen training rows until a separately versioned processor supports the sidecar.
