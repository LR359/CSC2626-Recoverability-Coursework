"""Additional interpretation of the frozen Mission 18 diagnostics."""
import json
import statistics as st
from .common import BASE as b

def main():
    r=lambda n:json.loads((b/n).read_text());p=r('PROBABILISTIC_DIAGNOSTICS.json');o=r('OBSERVATION_DIAGNOSTICS.json');d=r('DIAGNOSTICS.json');cost=r('COST_DIAGNOSTICS.json');timing=r('COMPONENT_TIMING.json');results=r('RESULTS.json')
    seeds=(17,29,43);arms=['direct','finite_mode','deterministic','stochastic','full','no_terminal']
    lines=['','## Qualification-aware probability and observation audit','',
    'The primary table uses all individually resolved numerical labels. To retain the declared 50:50 mode mixture, a separate complete-pair audit scores an action only when both corresponding physical-mode outcomes resolve. It retains **188/216 later-query physical action rows**, with the same exclusions for every model. All six groups remain represented. This is a conditional resolved-pair comparison; it does not impute the 28 missing rows. The prospective diagnostic clarification is in PROBABILISTIC_EVALUATION_NOTE.json.',
    '', '| Arm | Complete-pair physical NLL | 90% interval coverage |','|---|---:|---:|']
    for a in arms:
     v=[p['complete_pair_scores'][f'{a}_{s}_cue_physical']['later'] for s in seeds]
     lines.append(f"| {a} | {st.mean(x['nll'] for x in v):.5f} | {100*st.mean(x['coverage90'] for x in v):.2f}% |")
    lines+=['','The stochastic model improves robust-margin regression over deterministic propagation, but **does not improve physical-outcome likelihood**. On complete mode pairs its NLL is worse than deterministic by +0.10970 (grouped 95% interval [0.07117, 0.14629]) and finite-mode by +0.14173 [0.11910, 0.16572]. NLL is a continuous predictive-density score, so negative values are possible.','',
    'The full-profile objective improves physical NLL relative to equal-label stochastic learning by -0.12263 [-0.15300, -0.08887], and slightly improves robust-support Brier. Its robust-margin MAE is worse on average, and its recovery-transition and checked-choice results do not improve. The measured likelihood benefit should be retained; a blanket claim that the objective helps every recovery task, or helps nothing, would both be inaccurate.',
    '', '## Do samples preserve different observable futures?','',
    'Twelve paired contexts have identical original-cue public inputs but different later moving-pedestrian observations. These are correlated conditions within six base groups. We score the empirical sample fraction showing a known, visible pedestrian moving faster than 0.5 m/s. An absent track in the paired waiting case is a negative observation event, not omitted evidence. Track identity is used only in this evaluation; no predictor receives it. Borrowed scoring slots are confirmed unknown/invisible in all 12 waiting counterparts.',
    '', '| Arm | Both observation categories sampled, seeds 17 / 29 / 43 | Balanced event Brier, seed mean |','|---|---|---:|']
    for a in arms:
     v=[o['observable_alternative_coverage'][f'{a}_{s}'] for s in seeds]
     lines.append(f"| {a} | {' / '.join(str(x['both_categories_sampled'])+'/12' for x in v)} | {st.mean(x['balanced_event_brier'] for x in v):.5f} |")
    lines+=['','The finite-mode comparator retains both event alternatives in every tested pair. Stochastic/full samples do so in two seeds, while seed 29 collapses to one event category. Their probabilities remain substantially worse than the declared equal mixture on this observable-event diagnostic. This measures event coverage, not coherent complete hidden-mode trajectories or formal support coverage.',
    '', '| Arm | Ego longitudinal forecast error m | Delivered pedestrian relative-longitudinal error m |','|---|---:|---:|']
    for a in arms:
     v=[o['summary'][f'{a}_{s}']['group_macro'] for s in seeds]
     lines.append(f"| {a} | {st.mean(x['ego_position_error_m'] for x in v):.3f} | {st.mean(x['pedestrian_forward_error_m'] for x in v):.3f} |")
    lines+=['','Pedestrian geometry errors are scored only where the actual public value is known; unknown zeros are not treated as positions. Large errors expose a substantial decoder/geometry weakness despite useful coarse recovery readouts. These public-state diagnostics are descriptive: direct history has no dynamics decoder objective, and the finite-mode baseline has declared law structure. A nonzero latent KL is not evidence of a calibrated pedestrian belief.',
    '', '## What observation updates actually achieve','',
    'For stochastic equal-label learning, actual-query robust-margin MAE improves only slightly, from 0.20347 to 0.20067. Among 60 resolved complete-pair action rows with distinguishing observations per seed, its outcome intervals contract in **37, 32 and 36** rows; **36, 31 and 36** of those contractions still cover the target. One previously covered target loses coverage in each seed. These are recovery-outcome intervals, not a posterior probability of the hidden behavior. Updates can also change results while histories remain indistinguishable; aggregate update gains alone do not establish successful mode identification.',
    '', '## Classification evidence beyond resolved numerical margins','',
    'A qualified physical counterexample can refute robust support even if another compatible branch prevents resolving its numerical minimum. The supplementary classification audit therefore retains **198/216 resolved statuses: 126 supported and 72 refuted**, four more refutations than the primary numerical-margin slice. Eighteen remain unresolved. Stochastic/full models make zero conservative false admissions among these 72 refutations, while missing 54/126 supports in every seed. This conservative result is not a zero-error classifier: ordinary probability-0.5 errors are retained in PROBABILISTIC_DIAGNOSTICS.json.',
    '', '## Terminal ablation: average error and false admission disagree','',
    'The no-terminal arm has lower aggregate robust-margin MAE (0.16519 versus 0.20347), but the grouped difference interval spans zero. It admits the same **two terminal-refuted conditioned responses in group m18_g11 in every seed**: waiting behavior, zero delivery delay, both prefixes. The ordinary stochastic arm avoids those admissions. These are two conditions in one independent group, not six independent discoveries. Removing terminal supervision also worsens complete-pair physical NLL to 2.14460. See TERMINAL_ADMISSION_DIAGNOSTIC.json. This establishes a concrete bounded failure mode that average margin error conceals; it does not establish a population-wide safety effect.',
    '', '## Decision utility and component timing','',
    'Every learned cue-ranked selector returns exactly the same checked choices as the TRAIN-fixed immediate-plus-conditioned shortlist, across all 72 commitment rows and all seeds. All 72 choices are supported. Fixed and exhaustive choices agree on 68/72 rows; the fixed shortlist has mean supported-progress regret 0.23574 m. Thus learned ranking adds **no measured selection benefit**. These are checked reference decisions, not 72 new student drives.',
    '', 'All 56 confirmation ego-envelope violations occur at or after ego contact; none precedes contact. The full assigned panel has 92 ego-contact executions, including unresolved construction cases, which are not all qualified refutations. The envelope is often the minimum margin even on supported runs, so limiting-component counts should not be confused with failure causes. Projection and clipped-target counts remain in COMPONENT_TIMING.json.',
    '', '## Measured computation and infrastructure accounting','',
    f"The 21 fits total {cost['fit_seconds']['sum']:.1f} summed fit-seconds; parallel elapsed time is different. Main reference execution totals {cost['reference_execution_seconds']['sum']:.1f} summed seconds, excluding simulator startup/review. The campaign interval spans {cost['main_campaign_elapsed_seconds']/60:.1f} minutes, including fitting and infrastructure gaps. There are {cost['unique_confirmation_inference_requests']} distinct cached confirmation requests. Their median all-model inference time is {cost['request_seconds']['median']:.4f} s and p95 is {cost['request_seconds']['p95']:.4f} s on the tested RTX 5090; this is not an on-road latency guarantee.",
    '', 'Completed attempt logs do not count every killed/incomplete attempt. The eight-worker memory failure, source-snapshot guard interruption and final native Vulkan crash have separate archived evidence and recovery receipts. The crash left 18 unfinished assignments, which were rerun unchanged. No completed unfavorable outcome was replaced. SOURCE_AND_TIMING_VERIFICATION.json additionally verifies every archived source byte, per-run public frame/time identity, and forecast-before-completed-result ordering.']
    f=b/'INTERPRETATION.md';f.write_text(f.read_text()+'\n'.join(lines)+'\n')
    replay=r('FORECAST_REPLAY_VERIFICATION.json')
    assert replay['pass_all']
    with f.open('a') as output:
        output.write('\nAll '+str(replay['model_request_replays'])+' model/request replays across '+str(replay['unique_requests'])+' distinct prospective requests reproduce every saved recovery head, latent sample and decoded observation exactly on the same RTX 5090/software environment. See FORECAST_REPLAY_VERIFICATION.json. This is checkpoint/inference reproducibility, not a cross-platform guarantee.\n')
    print('Added qualification, probability, observation, terminal and cost interpretation.')

if __name__=="__main__":main()
