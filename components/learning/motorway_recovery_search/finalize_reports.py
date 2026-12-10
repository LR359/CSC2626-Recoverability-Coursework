"""Finalize conclusions only after all frozen mandatory executions exist."""
import json,sqlite3,collections,time
from .common import ROOT,BASE,write
from .reporting import reports
from .analysis import analyze
from .research_metrics import run as metrics
from .archive import build

def run():
    db=sqlite3.connect(str(BASE/'work.sqlite3'));counts=dict(db.execute('select status,count(*) from jobs group by status'));assert not any(counts.get(k,0) for k in ['PENDING','RUNNING','FAILED','HOLD']),counts
    assert (BASE/'learning_pipeline_complete.json').exists()
    assert (BASE/'comparison_producer_complete.json').exists()
    result=analyze();metrics();reports(True)
    summary=json.loads((BASE/'summary.json').read_text());assert summary['main_reference_outcomes']==1152 and summary['neural_fits']==6 and summary['primary_checkpoints']==3
    for kind,n in [('offline_search',1536),('matched_U',288),('matched_PU',288),('matched_P',288),('fresh_live',432)]:assert sum(summary['counts_by_kind'][kind].values())==n,(kind,summary['counts_by_kind'][kind])
    archive=build();profile_counts=json.loads((BASE/'registered_input_profiles.json').read_text())['counts'];a=json.loads((BASE/'research_metrics.json').read_text());history=json.loads((BASE/'common_history_audit.json').read_text());numeric=json.loads((BASE/'numerical_confirmation_audit.json').read_text());assert len(numeric['pairs'])==72 and not numeric['missing']
    fits=[json.loads(l) for l in (BASE/'learning/fits.jsonl').read_text().splitlines()];assert sum(f['status']=='STARTED' for f in fits)==6
    unknown=sum(p['history_unknown'] and p['physical_world_status']=='SUPPORTED' for p in archive['parents']);sources=json.loads((BASE/'learning/training_sources.json').read_text());teachers=len(sources['sources'])
    def append(name,text):
        p=BASE/name;p.write_text(p.read_text()+'\n'+text+'\n')
    append('SOURCE_AND_CONTRACT_AUDIT.md',f'''## Closure and provenance

`source/final_preservation_check.json` confirms the original archive and all 30 preserved files. There were {summary['attempt_ids']} distinct physical attempt IDs, including failed starts and both separately replayed legacy diagnostics. Six neural fits were started and completed: three initial fits were superseded after the teacher-input alignment audit, then the same three seeds were refitted with qualified targets. No aggregation fits were performed. The full ledger remains authoritative. `budget_audit.json` separately inventories physical attempts, all six fits and complete-search model rollouts, including superseded work. Exact copies of a model-result file are not double-counted; the known overwritten first pilot is disclosed.

`runtime_provenance.json` maps long-running workers to their actual loaded source snapshots. Older per-job disk hashes are not misrepresented as the code already loaded by those workers. Later workers additionally record module-import hashes. Observable-history qualification uses the original frozen tolerances, without retuning them to gain support. All assigned cases remain in the tables.
''')
    append('PHYSICS_QUALIFICATION.md',f'''## Numerical closure

All 72 registered 10 ms confirmations completed. **{numeric['agreement']}/72** agree with the corresponding 20 ms classification. Every margin difference and disagreement is in `numerical_confirmation_audit.json`; a nominal-only witness is not called a time-step-independent guarantee. The 15 discrepant confirmations fail the traffic-envelope gate at 10 ms; they are not hidden as ego successes. Examples in `numerical_traffic_transients.json` include longitudinal propulsion pulses of 7.493 m/s² (left queue sedan at 7.43 s) and 5.566 m/s² (near-right sedan at 9.42 s), with large simultaneous normal acceleration. These observations do not establish a specific tire/gear cause. The final current-anchor B, F and optimized BR independently pass at 10 ms, with minimum envelope margins 0.268, 1.141 and 1.966 m/s². Their matching 20 ms media runs also pass. The broad teacher archive remains qualified at the registered 20 ms runtime, not universally across numerical resolutions.

The independent swept convex hull construction is conservative: a reserve violation without a collision callback is reported as a reserve failure, not an observed collision.

Actual front-wheel angles are read in degrees and converted to radians for qualification. Sampled wheel-rate peaks depend on the measurement step; the normalized steering command limit is not a universal physical wheel-rate certificate. `qualification_audit.json` includes the isolated straight/combined tests, low-speed steering authority tests, and three actual mapped steady-turn runs. The model's assumed 0.25 rad/s wheel response is a screening approximation; it does not replace those measurements.

The logged `model_force_accel` diagnostic is not applied as a separate grade-feedforward command. The executed tracker uses its speed-dependent pedal feedforward and measured road-plane acceleration feedback. No pure tire-force measurement is claimed.
''')
    append('SCENARIO_AND_OBSERVATION_CONTRACT.md',f'''## Observed history qualification

Across all 384 fixed-reference alternate-world comparisons, {history['query_matched']} matched through the delivered query and {history['matched']} matched throughout the first four seconds under the frozen 5 mm / 5 mm/s / 1e-6 control tolerances. The rest remain explicitly mismatched. An all-world physical pass is **UNKNOWN for robust same-history support** unless its own executed prefixes qualify. This gate currently withholds robust support from {unknown} otherwise all-world-passing archive parents. The world set was not resampled and the tolerance was not relaxed.

`history_qualification/` supplies candidate-specific checks for every complete multi-world parent, including learned comparison parents. The distinction between `physical_world_status`, `status`, and `history_unknown` is intentional. Execution-level physical refutations remain available. When the history gate fails, neither all-world support nor a refuted same-history profile is claimed.

In the recorded anchor, the slow sedan first becomes geometrically visible at 0.98 s; the sustained delivered conflict cue occurs at 1.16 s. These differ from the source reconstruction's old 1.70 s AES trigger. `visibility_events.json` records range, visibility and delivery separately for all actors. Initial gap **parameters** and actor identities are retained; the repaired dynamics do not imply identical numerical poses throughout the source choreography.

The successor follow/no-secondary pair after primary clearance has a matched executed prefix; the braking comparison's approximately 3.5 cm prefix discrepancy exceeds the registered tolerance. Its separate outcome remains recorded, but it is not an exact matched counterfactual.
''')
    append('SEARCH_RESULTS.md',f'''## Completed search evidence

All 1,536 offline shortlist world executions completed. The archive contains {archive['counts']}; these counts include the common-history qualification gate. Candidate-conditioned archive counts are distinct from the shared-input profile. The latter conditions every coordinate on the registered first-world reference-B cue history and has counts {profile_counts}; mismatched input replays are UNKNOWN with no claimed score bound. Fixed cross-scene profile values and controller parameters are in `recovery_profiles.csv`, with their input-run IDs. `research_metrics.json` contains the executed cost-to-first-supported curve, all eight rank masks, world-call costs, panel progress, projected-command fractions, contact-free refutations and physical failure categories.

Screening table (within the checked shortlist only): `{json.dumps(a['screening_table'],sort_keys=True)}`. This is a conditional audit, not an unbiased false-acceptance/rejection rate over all model samples. Uncertainty is not a physical refutation. The eight uniform-sampling control executions are exposed-development evidence, not a second held-out benchmark. This control retains the same one warm baseline per family/iteration: 3,048 uniformly drawn candidates plus 24 warm-start rollouts, with no elite reuse.

Behavioral equivalence is computed from executed controls, trajectories and abort branches over every required world. The complete archive and `behavioral_diversity_all.json` preserve these groups; renaming a brake policy does not create a second demonstration mode. Benign-panel progress and interventions are retained even when the policy is safe. The nominal benign generator sometimes produces an observed braking cue, so it is a low-speed control rather than a guaranteed no-conflict scene.
''')
    table=['| Method | Offline supported fraction (95% lineage CI) | Fresh-live supported fraction | Selected worlds | Fallback worlds |','|---|---:|---:|---:|---:|']
    for arm in ['U','P','PU']:
        m=result['metrics'][arm];x=m['offline_any_supported'];y=m['fresh_live_supported'];table.append('| %s | %.3f [%.3f, %.3f] | %.3f [%.3f, %.3f] | %d | %d |'%(arm,x['mean'],*x['ci95'],y['mean'],*y['ci95'],m['selected_worlds'],m['fallback_worlds']))
    baseline=result['fixed_baselines']['B'];pb=result['paired_P_minus_fixed_B'];physical_delta=result['paired_physical_PU_minus_U'];delta=result['paired_PU_minus_U'];conclusion=('Learned warm starts increased history-qualified offline support in this experiment; this alone does not establish a physical recovery advantage.' if delta['ci95'][0]>0 else 'The matched evidence does not establish an improvement from learned warm starts.' if delta['ci95'][1]>=0 else 'Learned warm starts reduced history-qualified offline support in this experiment.')
    append('LEARNED_PROPOSAL_RESULTS.md',f'''## Executed comparison

Three primary seeds were fitted from **{teachers} independent TRAIN lineages** after all assigned TRAIN reference and shortlist worlds completed. The initial three fits were superseded because 112 of 301 target histories failed alignment with their fitting input. `comparison_repair.json` preserves those models and 25 initial live runs as diagnostic evidence. The corrected target selection additionally matches every target world against its actual fitting input; architecture, seeds, epochs, test cases and budgets stayed unchanged. The primary alignment audit passes for every retained target. Six total fits exhaust the permitted fit budget. Same-history failures were excluded from supported teacher targets. The three 600-epoch fits use only TRAIN histories/verified targets; no learner-state aggregation or architecture sweep was performed.

All 864 offline held-out comparison executions and 432 fresh-live executions completed. U and P+U each use 3,072 model rollouts and two physical checks per required world; P uses one. Offline support also requires the executed candidate prefixes to match the actual reference-B planning input, even for single-world cases. Fresh-live proposals consume their own delivered history and do not use this replay shortcut. The second search check is the declared rejected/uncertain audit, not an extra hindsight winner. Validation/calibration P executions are retained separately from the 32-lineage TEST metrics below. The student proposes controllers and does not predict a scalar recoverability profile, so its maneuver likelihood is not assigned a profile-error or support-calibration score. The measured fixed-controller profiles and supported-delay samples remain separate outputs.

{chr(10).join(table)}

Paired P+U minus U offline supported fraction: **{delta['mean']:+.3f}**, 95% lineage-bootstrap interval **[{delta['ci95'][0]:+.3f}, {delta['ci95'][1]:+.3f}]**. {conclusion} The fixed strongest-braking baseline achieves qualified support {baseline['qualified_supported']['mean']:.3f} and an all-world physical pass fraction {baseline['physical_all_world_pass']['mean']:.3f}, with one call/world. P minus fixed braking is {pb['mean']:+.3f} [{pb['ci95'][0]:+.3f}, {pb['ci95'][1]:+.3f}]. Thus a benefit over search alone does not establish a benefit over already available braking. Training-seed rates, all unknown masks, physical-only aggregates before the history gate, and parent records are in `comparison_results.json`. The corresponding physical all-world-pass difference before the replay-history gate is {physical_delta['mean']:+.3f} [{physical_delta['ci95'][0]:+.3f}, {physical_delta['ci95'][1]:+.3f}]. A change in qualified-support count can reflect numerical history matching as well as physical recovery; it must not be attributed solely to the learned controller. Bootstrap units are independent base lineages; worlds and frames are not independent samples.

Fresh-live runs advance CARLA while planning. A proposal can be credited only when the selected controller actually executes before the 0.20 s deadline. Overruns retain strongest braking as the declared fallback. A fallback-supported run is evidence for that combined system, not a neural-policy success. Per-run dispatch, deadline and selection clocks remain in `live_selection.json`, and actual solver costs remain in `comparison/` and `live_plans/`. After fallback, `observed_response_wall_s` is the end-of-episode collection time, not solver latency; use the server `planning_seconds` field. The exposed-anchor live adapter check records this distinction in `live_interface_qualification.json`.
''')
    live_records=[]
    for lineage in json.loads((ROOT/'configs/mission13/frozen_manifest.json').read_text())['lineages']:
        if lineage['split']!='test':continue
        for world in lineage['worlds']:
            for seed in [0,1,2]:
                from .common import resolve_run
                tag=resolve_run(world['id']+'_live_P_seed%d'%seed)
                live_records.append(json.loads((BASE/'runs'/tag/'outcome.json').read_text()))
    physical_live=collections.Counter(o['status'] for o in live_records);timing=result['metrics']['P']['selected_wall_latency']
    utility=[]
    for family,name in [('B','strongest braking'),('F','adaptive following')]:
        u=result['selected_P_progress_minus_fixed'][family];v=u['qualified_selected_subset']
        if v:utility.append(f"P minus {name}: {v['mean']:+.2f} m, 95% lineage interval [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}], {v['lineages']} lineages / {u['matched_seed_pairs']} seed pairs.")
    live_detail=f"""The primary P controller was selected in all 144 fresh world executions: raw execution outcomes were {dict(physical_live)}. Selection latency was median {1000*timing['median']:.2f} ms, p95 {1000*timing['p95']:.2f} ms and maximum {1000*timing['max']:.2f} ms. The one physical failure, `m13_test_031_w1_live_P_seed2_h1`, selected left evasion and collided with the left-blocking SUV at 3.02 s. `learned_failure_case.json` retains the participant identities and raw pre-impact vectors; its camera replay independently reproduces a collision but is labelled as a separate execution. U and P+U each fell back in all 144 fresh worlds; their search solver medians were {result['metrics']['U']['planning_seconds']['median']:.2f} s and {result['metrics']['PU']['planning_seconds']['median']:.2f} s, far beyond 0.20 s. Their physical passes cannot be credited to executed search proposals. These wall times are measured under the recorded concurrent eight-worker schedule and resident planner service; they are not an isolated best-case deployment latency benchmark.

{' '.join(utility)} These progress comparisons use only jointly supported, input-history-qualified pairs with the learned controller actually selected. They are conditional utility evidence, not an all-assigned safety improvement. The policy advances farther than protected braking on that subset but trails adaptive following; this does not establish a broad advantage over the fixed competitors."""
    append('LEARNED_PROPOSAL_RESULTS.md','## Timing, failure and progress\n\n'+live_detail)
    p=BASE/'RESEARCH_DECISION.md';p.write_text(f'''# Mission 13 — Research decision

Completed executed study; finite, simulator-specific evidence.

**The separately repaired E13 anchor is recoverable under the new measured contract.** Strongest braking, adaptive following and a staged brake/right response have complete checked witnesses. The original v6 reconstruction remains outside the proposed acceleration envelope and is preserved as a separate reference. E13 support does not certify the original real dashcam event.

**{conclusion}** Paired P+U minus U is {delta['mean']:+.3f}, with 95% lineage interval [{delta['ci95'][0]:+.3f}, {delta['ci95'][1]:+.3f}]. The fixed strongest-braking reference has qualified supported fraction {baseline['qualified_supported']['mean']:.3f}, versus P-minus-braking difference {pb['mean']:+.3f} [{pb['ci95'][0]:+.3f}, {pb['ci95'][1]:+.3f}]. An improvement over search is not automatically an improvement over this serious fixed competitor. Before the replay-history gate, P's physical all-world-pass fraction is {result['metrics']['P']['physical_all_world_pass_before_history_gate']['mean']:.3f}, versus 1.000 for fixed braking. The large drop in P's qualified offline support is therefore principally an input-history reproducibility limitation, not an equivalent rate of collisions. Three primary fitted seeds and all assigned held-out cases are retained.\n\n{live_detail}

The study completed 1,152 fixed-reference executions, 1,536 teacher-shortlist executions, 864 held-out offline comparison executions and 432 fresh-live executions, plus qualification, delay, successor, numerical and media trials. Total distinct attempts: {summary['attempt_ids']} / 12,000; neural fits: 6 / 6 maximum (three superseded, three primary). All failures and numerical disagreements remain available. Isolated response-calibration records without an episode `outcome.json` retain their raw traces and qualification measurements; they are not recovery pass labels.

Projection alone did not enforce the measured envelope. Engine braking, low-speed impulses, traffic gear transitions, body reserves, continuation dynamics and command timing changed results. The cheap model both accepted physical failures and rejected physical successes; it remains a proposal-ranking aid. The physically checked archive is the teacher, not model reward.

Common-history qualification is a material limitation: some nominally identical prefixes drift beyond the frozen tolerance. Those multi-world passes are withheld from robust support and causal teacher targets. The report does not silently loosen the tolerance, replace cases, or promote them to robust demonstrations. Likewise, numerical-step disagreements remain runtime-specific; the conservative swept geometry can refute a reserve without an observed contact.

A next recovery-world-model experiment can target complete action-conditioned recovery under an explicit information, timing, world and terminal contract. It should improve long-horizon dynamics and history reproducibility before claiming generalization or safety. These results do not establish physical impossibility, road-going safety, injury risk, full APEX reproduction or general autonomous-driving competence.

Read `SOURCE_AND_CONTRACT_AUDIT.md`, `PHYSICS_QUALIFICATION.md`, `SCENARIO_AND_OBSERVATION_CONTRACT.md`, `SEARCH_RESULTS.md`, `LEARNED_PROPOSAL_RESULTS.md`, and the acceptance matrix. The synchronized native CARLA gallery and portable core contain linked, independently checkable evidence.
''')
    # Remove provisional conclusions now superseded by the executed sections.
    for name in ['SEARCH_RESULTS.md','LEARNED_PROPOSAL_RESULTS.md']:
        p=BASE/name;s=p.read_text().replace('currently present','completed').replace('currently contains','contains').replace('when complete','in the completed analysis');p.write_text(s)
    write(BASE/'completion_checks.json',dict(executions_complete=True,queue_counts=counts,main_reference=1152,teacher_shortlist=1536,offline_comparisons=864,fresh_live=432,neural_fits=6,primary_checkpoints=3,attempt_ids=summary['attempt_ids'],history_limited_parents=unknown,packaging_verification_pending=True,time=time.time()))
    print('FINAL_REPORTS',conclusion,flush=True)

if __name__=='__main__':run()
