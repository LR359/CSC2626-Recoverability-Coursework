"""Final reports generated from the completed, frozen experiment artifacts."""
import json,csv,collections,time
from pathlib import Path
import numpy as np
from .common import BASE,read,write
from .evaluate import summarize

def table(headers,rows):
 def cell(x):
  if x is None:return 'undefined'
  if isinstance(x,float):return '%.3f'%x
  return str(x).replace('|','/').replace('\n',' ')
 return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(cell(v) for v in r)+' |' for r in rows)+'\n'
def save(name,text):(BASE/name).write_text(text.strip()+'\n')

def findings(decisions):
 def range_text(arm):
  values=[summarize([r for r in decisions if r['system']==arm+'_seed%d'%s and r['panel']=='ordinary' and r['outcome']!='NOT_SUPPORTED'])['supported_fraction'] for s in [0,1,2]]
  return '%.1f–%.1f%%'%(100*min(values),100*max(values))
 hold=summarize([r for r in decisions if r['system']=='BRAKE_WAIT' and r['panel']=='ordinary']);ref=summarize([r for r in decisions if r['system']=='REFERENCE_LIBRARY' and r['panel']=='ordinary'])
 dyn=read(BASE/'evaluation/dynamics_diagnostics.json')['rows']
 def error(arm):return float(np.mean([r['ego_position_rmse_m'] for r in dyn if r['system'].startswith(arm+'_seed') and r['mode']=='rollout_recorded']))
 option=next(r for r in read(BASE/'evaluation/option_change_predictions.json')['metrics'] if r['system']=='D6_seed0' and r['route']=='frozen_model' and r['family']=='ALL')
 teacher=next(r for r in read(BASE/'evaluation/teacher_target_disagreement.json')['pairs'] if r['a']=='DIRECT_CHECKED' and r['b']=='COMPOSITIONAL_CHECKED')
 on_rows=read(BASE/'evaluation/on_policy_stratified.json')['metrics'];on_ordinary={r['system']:r for r in on_rows if r['panel']=='ordinary'};agg=on_ordinary['student_REFERENCE_AGGREGATED_seed0'];bc=on_ordinary['student_REFERENCE_BC_EXTRA_seed0']
 return f'''The primary comparisons do not establish a repeatable benefit from composition or recovery-supervised imagination. On ordinary held-out queries, D6 selects supported options on {range_text('D6')} across seeds, C6 on {range_text('C6')}, K-D6 on {range_text('K-D6')}, and K-C6 on {range_text('K-C6')}. Several calibrated systems abstain heavily or completely. Their low refutation count must be read together with lost coverage; it is not evidence of uniformly accurate recovery judgments.

On their applicable known-regime queries, W6 ranges from {range_text('W6')} supported selections and W6-R from {range_text('W6-R')}. The direction reverses across seeds. The transition-attribution control largely reproduces W6-R's decision behavior, while mean four-second recorded-action ego-position RMSE is {error('W6'):.3f} m for W6, {error('W6-R'):.3f} m for W6-R and {error('W6-R_head_only'):.3f} m for the head-only control. These results do not support an improved learned-world-model claim.

Protected waiting is supported on {hold['outcomes'].get('SUPPORTED',0)}/{hold['queries']} ordinary queries, with mean maximum advance {hold['mean_supported_progress_m']:.1f} m. The exhaustive reference has {ref['outcomes'].get('SUPPORTED',0)}/{ref['queries']} supported choices and mean maximum advance {ref['mean_supported_progress_m']:.1f} m. This panel tests useful progress versus preserving safety, but does not establish that feedback is necessary for safety or that the initial finite library becomes empty.

The reference-imitation students achieve {range_text('student_REFERENCE')} supported ordinary choices, versus {range_text('student_DIRECT_CHECKED')} for direct-checked students and {range_text('student_COMPOSITIONAL_CHECKED')} for composition-checked students. Checked training targets do not certify their imitations. The two bounded teachers differ on {teacher['histories']-teacher['identical_sets']}/{teacher['histories']} training histories, yet their resulting student choices and support outcomes are often identical.

The held-out successor panel contains {option['candidate_pairs']} resolved candidate pairs: {option['classes']['gain']['actual']} gains, {option['classes']['loss']['actual']} losses, {option['classes']['stable_supported']['actual']} stable-supported and {option['classes']['stable_refuted']['actual']} stable-refuted. Gain recognition has too little positive evidence for a broad conclusion. No additional test sampling was used to repair this imbalance.

The bounded on-policy iteration selects supported options on {agg['outcomes'].get('SUPPORTED',0)}/{agg['queries']} ordinary queries versus {bc['outcomes'].get('SUPPORTED',0)}/{bc['queries']} for the equal-update BC control. This is a single-seed offline diagnostic; both new checkpoints are excluded from additional deployment because all 28 allowed systems were already used. It suggests a data-coverage follow-up, not a confirmed world-model benefit.'''

def figures():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 out=BASE/'figures';out.mkdir(exist_ok=True);decisions=read(BASE/'evaluation/decisions.json');names=['D6','C6','K-D6','K-C6','W6','W6-R'];fig,axes=plt.subplots(1,2,figsize=(13,5))
 for ax,panel in zip(axes,['ordinary','boundary_challenge']):
  for offset,seed in zip([-.23,0,.23],[0,1,2]):
   values=[summarize([r for r in decisions if r['system']==a+'_seed%d'%seed and r['panel']==panel and r['outcome']!='NOT_SUPPORTED'])['supported_fraction'] for a in names];ax.bar(np.arange(6)+offset,values,width=.22,label='Seed %d'%seed)
  ax.set_xticks(range(6),names,rotation=25);ax.set_ylim(0,1);ax.set_ylabel('Supported selected option / applicable query');ax.set_title(panel.replace('_',' '));ax.legend()
 fig.suptitle('Frozen initial decisions; W methods apply only to known-regime queries');fig.tight_layout();fig.savefig(out/'initial_support.png',dpi=160);fig.savefig(out/'initial_support.pdf');plt.close(fig)
 fig,axes=plt.subplots(2,3,figsize=(13,8))
 for ax,arm in zip(axes.ravel(),names):
  for seed in [0,1,2]:
   curve=read(BASE/'models'/(arm+'_seed%d'%seed)/'curve.json');ax.plot([r['step'] for r in curve],[r['validation_loss'] for r in curve],label='Seed %d'%seed)
  ax.set_title(arm);ax.set_xlabel('Optimizer update');ax.set_ylabel('Masked validation loss');ax.legend()
 fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=160);fig.savefig(out/'learning_curves.pdf');plt.close(fig)
 budget=read(BASE/'teachers/budget_rows.json');fig,ax=plt.subplots(figsize=(8,5))
 for name in ['DIRECT_CHECKED','COMPOSITIONAL_CHECKED']:
  ys=[]
  for b in [1,2,4]:
   rs=[r for r in budget if r['teacher']==name and r['budget']==b];ys.append(sum(r['status']=='VERIFIED_TARGET' for r in rs)/len(rs))
  ax.plot([1,2,4],ys,'o-',label=name)
 ax.set_xlabel('Distinct complete policies checked');ax.set_ylabel('TRAIN histories with a verified positive target');ax.set_xticks([1,2,4]);ax.set_ylim(0,1);ax.legend();fig.tight_layout();fig.savefig(out/'teacher_budget.png',dpi=160);plt.close(fig)
 dyn=read(BASE/'evaluation/dynamics_diagnostics.json')['rows'];fig,axes=plt.subplots(1,3,figsize=(14,4))
 for ax,mode in zip(axes,['one_step_recorded','rollout_recorded','rollout_causal_nominal']):
  for arm in ['W6','W6-R','W6-R_head_only']:
   rs=[r for r in dyn if r['mode']==mode and r['system'].startswith(arm+'_seed')];ys=np.array([r['ego_error_by_step_m'] for r in rs]);ax.plot(np.arange(1,21)*.2,ys.mean(0),label=arm)
  if mode=='rollout_recorded':
   rs=[r for r in dyn if r['system']=='CALIBRATED_PHYSICS_CV'];ax.plot(np.arange(1,21)*.2,np.array([r['ego_error_by_step_m'] for r in rs]).mean(0),'--',label='Fixed physics/CV')
  ax.set_title(mode.replace('_',' '));ax.set_xlabel('Seconds');ax.set_ylabel('Mean ego position error (m)');ax.legend(fontsize=8)
 fig.tight_layout();fig.savefig(out/'dynamics_error.png',dpi=160);fig.savefig(out/'dynamics_error.pdf');plt.close(fig)

def main():
 assert read(BASE/'evaluation/audits_complete.json')['complete'];m=read(BASE/'acquisition_manifest.json');physical=read(BASE/'evaluation/physical_audit.json');fits=read(BASE/'evaluation/fit_audit.json');live=read(BASE/'evaluation/live_outcomes.json');gallery=read(BASE/'gallery/manifest.json');decisions=read(BASE/'evaluation/decisions.json');intervals=read(BASE/'evaluation/paired_intervals.json');equiv=read(BASE/'teachers/equivalence.json');on=read(BASE/'on_policy/summary.json');history=read(BASE/'evaluation/observed_history_audit.json');parents={p['id']:p for p in m['parents']};successors=[read(p) for p in (BASE/'successors').glob('*.json')];attempts=[json.loads(l) for l in (BASE/'attempts.jsonl').read_text().splitlines()];cost=collections.Counter(x['kind'] for x in attempts);primary=[a+'_seed%d'%s for a in ['D6','C6','K-D6','K-C6','W6','W6-R'] for s in [0,1,2]];ordinary=[]
 for name in primary:
  rs=[r for r in decisions if r['system']==name and r['panel']=='ordinary' and r['outcome']!='NOT_SUPPORTED'];v=summarize(rs);ordinary.append([name,v['queries'],v['coverage'],v['supported_fraction'],v['refuted_fraction'],v['mean_supported_progress_m']])
 comparison_rows=[[r['panel'],r['a'],r['b'],r['paired_queries'],r['root_clusters'],r['mean_root_support_difference'],'[%.3f, %.3f]'%tuple(r['interval95'])] for r in intervals]
 scope='Support means that this complete causal policy passed the full configured horizon in every checked history-compatible world, including the final four-second terminal continuation. It is finite-library empirical evidence, not a proof over all controls, all traffic, or infinite time.'
 limitations='''The policies use ideal structured observations with geometry-based 360-degree visibility and explicit van occluders. Building-mesh occlusion, image perception, human traffic realism and legal road compliance are not evaluated. These are custom closed-course routes with project-owned actor laws, not official CARLA benchmark scores.

Learned imagination is limited to known-regime, observed-track four-second rollouts. Unknown-world cross-reveal imagination is NOT_SUPPORTED. Deployment uses nominal controls predicted from permitted inputs; recorded future actions and measured future states occur only in explicitly privileged training/diagnostic panels. The fixed predictor has weak brake excitation, estimated undelivered sensor packets, approximate actor motion and fixed visibility masks. Independent physical replay retains actual controller memory and actuator queues; a prediction is not an exact replay.

The main panel contains 960 parameterized parents but only 108 grouped lineage roots, 36 of them test roots. There are few physical sites and three optimization seeds. Held-out sites were excluded from learning but qualified physically during development. Transfer descendants retain their source TEST root; changed variant/phase in the site controls prevents interpreting them as a pure paired causal site effect. Paired intervals describe this configured panel, not a population of roads.'''
 save('MISSION06_RESULTS.md',f'''# Mission 06 — Semantic traffic recovery

The frozen campaign executed {len(m['parents'])} main parents and {len(m['transfer'])} transfer parents across four families and all 20 variants. It retained {physical['world_executions']} complete policy/world executions in the main and transfer matrices. There are {len(successors)} successor parent profiles, 18 primary critics, nine additional ablation critics, {len(set(equiv.values()))*3} primary imitation fits and two matched additional reference-imitation fits. The gallery contains {gallery['cards']} annotated groups and {gallery['world_recordings']} fresh scored CARLA videos.

{scope}

## What the completed comparisons show

{findings(decisions)}

## Main scientific comparison

K-C6 versus K-D6 isolates compositional coupling with the same fixed predictor; C6 versus D6 tests that coupling without propagation. W6-R versus W6 adds qualified temporal recovery supervision; the head-only control separates transition-learning effects from extra recovery-head training. Initial weights and sample-stream matching are checked in `evaluation/fit_audit.json`.

The ordinary-panel results below use applicable queries. W methods exclude unsupported U inputs; their all-query denominators and explicit NOT_SUPPORTED rows remain in `evaluation/decisions.json`. Deferral is not counted as a supported selected option. Progress is reported separately from safety.

{table(['System','Queries','Coverage','Supported/query','Refuted/query','Supported max advance m'],ordinary)}

## Paired evidence, including nulls and losses

{table(['Panel','A','B','Paired queries','Root clusters','A minus B support','95% root interval'],comparison_rows)}

Intervals crossing zero do not establish a directional benefit. Three seeds are optimization replications, not additional roads. The full transfer-axis/family tables are in `evaluation/stratified_metrics.json`; family/site-specific paired root intervals are in `evaluation/stratified_paired_intervals.json`. Frozen 90% and 95% calibration operating points and achieved retention are in `evaluation/test_operating_points.json`. All arms, substitutions and failures remain reported.

Gain/loss precision and recall, both stable classes, false changes and disappearance of the checked option set are in `evaluation/option_change_predictions.json`. These compare independently labeled TEST successor histories at the frozen calibration threshold. Predicted-initial no-change and privileged reference-initial no-change are separate baselines. No continuous switching-time estimator was defined, so window-location prediction error is NOT_SUPPORTED; sampled development timing windows remain empirical evidence only.

## Physical and closed-loop evidence

The acquired matrices contain {len(physical['invalid'])} execution/scene-invalid rows. Strict final-continuation rescoring changed {physical['outcome_revision_changes']} raw v1 outcomes; the prospective v2 correction preserves every original result and is recorded in `evidence_v2_freeze.json`. There are {len(physical['post_first_conflict_hard_failures'])} measured hard-failure traces after first-conflict clearance; these do not all imply the same hazard mechanism.

The live panel contains {len(live['rows'])} executed parent/system/delay groups and {len(live['unsupported'])} explicit unsupported entries. One-shot choices, repeated observation-triggered decisions and injected delays are separate experiments. The on-policy diagnostic collected {on['actual_queries']} qualified learner-visited queries from {on['root_parents']} TRAIN parents and {on['physical_future_checks']} independent continuation checks. See `CLOSED_LOOP_REPORT.md` and `TEACHER_STUDENT_REPORT.md` for fallback behavior and the matched extra-update control.

## Limits and next justified step

{limitations}

The next justified step is to examine the measured-successor and recorded-action diagnostic gaps before expanding the learned predictor or increasing scenario complexity. Any extension should preserve the current test exposure and create a new held-out campaign. No superiority claim follows merely from completing this mission.

## Deliverables

Open `gallery/index.html` for the recordings, `figures/` for research plots, and the named audit/model/dataset reports beside this file. `CLAIM_LEDGER.csv` records completed evidence and remaining limits. `portable/` and its compressed archive contain complete reference parents, checkpoints, source and reproduction instructions. `attempts.jsonl` is the append-only physical-attempt ledger; {len(attempts)} attempts have been charged so far.
''')
 sites=collections.defaultdict(set)
 for p in m['parents']+m['transfer']:sites[p['family']].add(p['site_id'])
 familyrows=[]
 for family in sorted(sites):
  es=[x for x in physical['event_counts'] if x['family']==family];familyrows.append([family,', '.join(sorted(sites[family])),sum(p['family']==family for p in m['parents']),sum(p['family']==family for p in m['transfer']),sum(x['count'] for x in es if x['event']=='full_body_exit'),sum(x['family']==family for x in physical['post_first_conflict_hard_failures'])])
 variants=read(BASE/'evaluation/variant_semantics.json')['rows'];variantrows=[[r['family']+'-'+r['variant'],r['queries'],r['robust_hold_supported'],r['robust_maneuver_witness'],r['any_refuted_policy'],r['library_empty'],r['any_unresolved_policy']] for r in variants]
 save('SEMANTIC_VALIDATION_REPORT.md',f'''# Semantic validation

Scene construction and actor-route validity are separate from ego safety, progress and terminal success. A policy that remains safely behind the conflict is a valid scene execution. A valid collision is retained as a counterexample even if later planned events never occur.

{table(['Family','Measured sites','Main','Transfer','Full-body exit events','Post-conflict hard failures'],familyrows)}

SF01 uses measured opposing lanes, an obstruction, a departure/pass/return path and a final home-lane condition. SF02 uses same-direction adjacent lanes, physical taper/closure props, gap actors and an explicit source-return limit. SF03 uses real crossing routes and geometric van occlusion, including reveal and re-occlusion cases. SF04 independently checks the crossing, downstream exit and continuing queue/secondary interaction.

These are parameter/mechanism strata within four families, not twenty independent geometries. Several SF01 and SF02 cards share actor laws and differ in phase, lane-end position or the continuation being tested; SF04-B/E share a prolonged downstream-queue construction. The following table measures actual outcomes across the 960 main parents, including training, validation and calibration splits; it is descriptive semantic coverage, not held-out performance. A completed-maneuver witness requires a common supported policy with a completed-maneuver terminal in every required world.

{table(['Variant','Queries','Supported hold','Maneuver witness','Any refuted policy','Empty library','Any unresolved policy'],variantrows)}

Every final development qualification covers five variants at both main sites. Construction predicates are in `semantic_construction.json`; measured routes/visibility/events are in each run's `semantic_measured.json`. Final qualification and held-site receipts are under `runtime/`. Earlier failed van placements, road-seam constructions and control-application experiments remain in the development ledger and were excluded prospectively.

The sampled timing sweeps are retained in `development_timing_windows.json` and `development_merge_timing_window.json`; `evaluation/mechanism_examples.json` provides their final-continuation-v2 outcomes and one measured post-clearance counterexample with a same-world supported alternative per family where present. The portable package includes these full traces. The sweeps test six delays, not a continuous timing certificate. SF01's development scan brackets a supported 20-second wait with failed tested delays; other families may show multiple intervals or no bounded window on the scanned configuration. Mechanisms absent from a measured panel are marked NOT_PRESENT, not inferred from a variant's name.

All measured component failures and event denominators are in `evaluation/physical_audit.json` and `evaluation/world_outcomes.jsonl`. Terminal v2 requires a valid accepted terminal throughout the final 81 samples. An earlier safe hold followed by an unfinished late commitment cannot pass. Stable completed maneuvers may end stationary. Actor-route monitoring is pre-ego-contact; no claim is made that separate NPC collision sensors checked every actor-to-actor contact.
''')
 save('ACTOR_INFORMATION_AUDIT.md',f'''# Actor and information audit

Known-regime inputs expose the declared actor-law support and nuisance-parameter contract. Unknown-regime queries retain two compatible mechanisms: yield/cruise for SF02-E and absent/present for SF03-B/C/D. The same full causal policy is executed in every compatible world. Physical actor state, world IDs and future outcomes are evaluator-only.

Delivered history includes timestamps, structured ego/object measurements, map/support geometry, observed coverage and known actuation queues. Track slots are allocated only after observation; recently hidden tracks remain in memory. Encoders pool tracks without semantic-ID features. The model boundary tests mutate evaluator state, hidden population and future labels without changing encoded inputs; the measured reactive-actor intervention gives different actor response under different actual ego behavior with the actor law held fixed.

`runtime/final_qualification_*.json`, every matrix `initial_audit`, `runtime/replay_final.json`, and `runtime/mixed_policy_replay_qualification.json` retain prehistory, queue, applied-control and tracker-state matching evidence. Successor worlds with distinguishable histories become separate queries. Failed matching never becomes a negative label.

The encoded-history audit found {len(history['cross_split_exact'])} cross-split exact duplicates at six-decimal feature precision. The full nearest-TRAIN diagnostic and its TRAIN-only audit normalizer are in `evaluation/observed_history_audit.json`; approximate neighbor distances are not an independence proof.

`evaluation/privileged_world_oracle.json` allows per-world future-informed choices only as a labeled offline diagnostic. It is not a causal controller or an imitation target for indistinguishable inputs. A feedback-necessity claim is withheld whenever a common hold/timed policy succeeds. Learned cross-reveal imagination remains NOT_SUPPORTED.
''')
 policies=[['hold','Brake and remain on the home route; final protected hold required.'],['proceed','Execute the complete maneuver with observed post-maneuver car following.'],['timed','Wait two seconds from the query, then execute the maneuver.'],['observe','Approach the wait line and commit after ten safe observed guard frames.'],['abort','Proceed unless the observed guard triggers a source-route abort before its limit.'],['creep','Move to the observation line, then commit on a safe observation guard.']]
 save('CANDIDATE_DIVERSITY_AUDIT.md',f'''# Candidate diversity and check units

{table(['Canonical policy','Complete causal behavior'],policies)}

All policies use the same physics-enabled low-level tracker and observed car-following rule. The actual lookahead is max(3.5 metres, 0.75 times speed in metres/second); the constant 4.5-metre descriptor denotes its nominal value at 6 m/s, not a separately tunable minimum. Timing is relative to the query; the original episode deadline is retained. At a high-level live switch, physical state, actuator queue, tracker state and observed-track memory persist. High-level state-machine phase is initialized for the newly selected policy as explicitly implemented.

Canonicalization removes identical descriptors before checking. The six listed state machines are structurally distinct; agreement on one executed history does not merge policies that branch differently elsewhere. Synthetic control fixtures demonstrate divergent branch behavior, and the full matrices retain actual control sequences. No equivalence is inferred merely from equal final labels. The transfer composition replaces creep with `creep_then_timed`: a five-metre/second target and one-second post-observation delay using the same primitive feature vocabulary.

B=1,2,4 counts distinct complete policies, with every required compatible world charged. The reference checks all six. Shared exhaustive empty-library supervision is separately costed; a failed bounded search never teaches global emptiness. Candidate permutation equivariance and compositional-head bypass tests are in the unit-test results.

Teacher target-dataset equivalence is {json.dumps(equiv,sort_keys=True)}. It includes exact canonical action sets, missing targets and shared negatives at every training history. Equivalent conditions reuse the canonical trained student rather than manufacture a contrast.
''')
 save('DATASET_CARD.md',f'''# Mission 06 dataset card

The main dataset has 960 parents: TRAIN 480, VALIDATION 96, CALIBRATION 96 and TEST 288. Each family contributes 120/24/24/72. The ordinary test panel has 192 parents; the constructed boundary panel has 96. Acquisition cohorts were fixed at 32, 128, 384 and 960. All siblings, worlds, variants and main-site alternatives within a parameter-grid lineage cell share a split. There are 108 lineage roots, not 960 independent road samples.

Transfer contains 240 TEST descendants: 20 per family for held site, actor reaction law and policy composition. Main maps are Town01/Town04; held-site maps are Town02/Town05. Successor profiles use 120 preselected parents: per family 15 TRAIN, 3 VALIDATION, 3 CALIBRATION and 9 TEST, at at most two observed events and four continuations. Untriggered guards remain recorded. On-policy data use only preselected TRAIN parents.

`acquisition_manifest.json`, `acquisition_freeze.json`, `freeze_gate.json`, `successor_protocol_addendum.json` and `test_unlock.json` define membership, source hashes and exposure. Raw acquisition outcomes use monitor v1; all learning/evaluation uses the prospectively fixed final-continuation v2 contract. Earlier derived encodings are retained separately and were not consumed by primary fits.

One valid counterexample refutes a policy. Positive support requires full compatible-world coverage, successful final continuation and no unresolved conservative sweep. Missing/invalid evidence remains UNRESOLVED. Empty-library labels require all six distinct policies refuted. Tagged negative infinity for collision or terminal failure never enters finite regression as an invented distance.

Main/transfer execution validity errors: {len(physical['invalid'])}. The exact-history cross-split audit count is {len(history['cross_split_exact'])}; details and near-neighbor limitations remain visible. Encoded features use fixed physical scales; no final-test fitting, calibration, teacher selection or challenge redesign is permitted. No retroactive resampling balances desired gains/losses.

Portable evidence includes at least two complete parents per family and all six policy/world alternatives for each. Full local raw traces, timestamps, actor/controller memory, collision logs, road polygons, public definitions and source hashes remain under `runs/`.
''')
 save('MODEL_CARD.md',f'''# Mission 06 model card

Models rank a fixed finite set of executable causal controllers from permitted histories. They do not generate unrestricted controls or certify safety. Inputs are ego-centered histories sampled at 5 Hz, up to 24 observed/remembered object tracks, measured road/map tokens, public actor-law/support parameters, remaining time, sensor/command delay and pending controls, and interpretable candidate primitives. Raw sensor frames are not model inputs.

The common encoder uses object MLPs with masked mean/max pooling, a 128-unit history GRU, lane pooling and 128-unit fusion. D6 uses a direct full-horizon component head. C6 selects through the minimum of independently supervised prefix and suffix components. K-D6/K-C6 add the same fixed four-second forecast. W6/W6-R use a bounded learned residual transition around the calibrated ego response and object constant velocity. W6-R additionally trains transition-mediated successor recovery; the matched head-only ablation detaches that transition gradient.

All component, terminal and progress outputs are supervised from the same finite-world evidence. Contact and terminal completion remain separate from finite physical margins. The minimum of sigmoid component outputs is a ranking score, not a joint-safety probability. Operating thresholds are selected on calibration, then frozen. A no-selection output invokes a declared physical hold fallback in live execution; offline decision tables retain NO_SELECTION.

Learned dynamics are trained using recorded actions and initially observed track correspondence only on TRAIN/K data. Deployment uses causal nominal controls. Cross-reveal unknown-world prediction is NOT_SUPPORTED. One-step recorded-action, continuous recorded-action, causal nominal-action, frozen-head no-propagation, fixed substitution and measured-successor routes remain separately labeled.

{limitations}
''')
 modelrows=[[k,r['updates'],r['parameters'],r['train_queries'],r['validation_queries'],r['validation_loss'],r.get('temporal_examples',0)] for k,r in sorted(fits['critic_receipts'].items()) if not k.endswith('seed99')]
 save('TRAINING_REPORT.md',f'''# Training and attribution

Primary training used 18 critics across six arms and seeds 0/1/2. Nine additional ablations cover current-frame D6/C6 and W6-R head-only attribution. Two earlier development fits were retired prototypes. The append-only fit ledger records every reservation. Primary update budgets are 600 per critic and student; validation is checked every 50 updates, with common minimum 200 and patience four. No fit exceeds the mission's 15,000/10,000 update ceilings.

{table(['Fit','Updates','Parameters','TRAIN queries','VAL queries','Best VAL loss','Temporal pairs'],modelrows)}

Matched arm pairs start from identical parameter values and use independent, recorded random streams so extra temporal sampling cannot shift their recovery/dynamics batches. `evaluation/fit_audit.json` verifies initial weights and cumulative batch hashes at every shared checkpoint. Validation early stopping can produce different total update counts; this is recorded, not described as identical realized compute.

All input IDs/data hashes, calibration thresholds, checkpoints, learning curves and source archives are retained. `training_readiness.json`, `training_input_manifest.json`, `sample_stream_addendum.json`, and `training_completed.json` document the sequence before test unlock. Three primary seeds are separate optimization runs. Identical outcomes are not evidence of independent roads or a guaranteed method benefit.

Gradient tests check that the intended successor loss reaches the learned transition, and that compositional selection cannot bypass its declared construction via an auxiliary direct head. Figures include full validation curves and dynamics errors. The extra head-only control uses the same data, architecture and temporal loss with the transition gradient detached.
''')
 budget=read(BASE/'teachers/budget_rows.json');teacherrows=[]
 for name in ['REFERENCE','DIRECT_CHECKED','COMPOSITIONAL_CHECKED']:
  for b in ([6] if name=='REFERENCE' else [1,2,4]):
   rs=[r for r in budget if r['teacher']==name and r['budget']==b];teacherrows.append([name,b,len(rs),sum(r['status']=='VERIFIED_TARGET' for r in rs),sum(r['status']=='NO_VERIFIED_OPTION_WITHIN_BUDGET' for r in rs),sum(r['status']=='REFERENCE_LIBRARY_EMPTY' for r in rs),sum(r['cached_world_lookups'] for r in rs),sum(r.get('shared_exhaustive_emptiness_cost',0) for r in rs)])
 save('TEACHER_STUDENT_REPORT.md',f'''# Checked teachers and imitation

The direct teacher and its matched compositional partner are chosen using validation only. Complete independent reference matrices check all targets. Every teacher uses the same supported-action progress preference; candidates within two metres of the best verified progress form a set-valued target. Missing targets are masked. Exhaustively resolved empty-library examples are offered equally to every condition and costed separately.

{table(['Teacher','B','Queries','Positive targets','No target at B','Shared empty','Cached world checks','Shared exhaustive world cost'],teacherrows)}

Cached budgets compare ranking efficiency; the complete physical acquisition was already paid for and is recorded separately in `attempts.jsonl`. The physical main/successor evidence is not described as free checking. Equivalent target datasets reuse their canonical condition: {json.dumps(equiv,sort_keys=True)}. Exact target-set disagreement, positive-controller diversity and supported-target progress are in `evaluation/teacher_target_disagreement.json`.

Teacher progress is maximum forward route advance after the query, not final net displacement or a route-completion certificate. Raw live and gallery records report final net advance separately.

Students use the common relational/history encoder, candidate-equivariant logits and an explicit defer output. Raw live students have no test-time oracle or hidden safety filter. Deferral executes the declared hold fallback and is counted. Native, intersected coverage and exact reference-action-identical subsets are in `evaluation/student_comparisons.json`; all primary student checkpoints and outcomes are retained.

The bounded on-policy study actually executes the reference student, obtains new permitted histories, independently replays their physical prefixes and checks four continuations in each compatible world. It collected {on['actual_queries']} compatible queries, {on['covered']} with verified positive targets, from {on['root_parents']} TRAIN parents using {on['physical_future_checks']} future checks. These parents cover {read(BASE/'evaluation/denominators.json')['on_policy']['lineage_roots']} distinct lineage roots; the legacy summary key `root_parents` counts parent profiles. One aggregation iteration is compared with an equal 300-update BC-only continuation from the same reference checkpoint; both use the final checkpoint after exactly that budget. This is a single-seed diagnostic. Additional deployment is allowed only if it stays within 28 distinct deployed systems; eligibility is recorded in `on_policy/live_plan.json`.

The full predictions are in `on_policy/evaluation.json`; the ordinary, boundary and three transfer panels and paired root intervals are separated in `evaluation/on_policy_stratified.json`. No validation, calibration or test root enters aggregation. Four failed continuation checks do not imply a six-policy empty library.
''')
 liverows=[[r['protocol'],r['system'],r['delay_ticks'],r['parents'],r['supported'],r['refuted'],r['unresolved'],r['mean_progress_m'],r['switches'],r['fallbacks']] for r in live['metrics']]
 save('CLOSED_LOOP_REPORT.md',f'''# Continuous closed-loop execution

Every row below comes from newly executed CARLA trajectories. The one-shot panel uses 24 fixed test parents, six per family. Event-driven comparisons use 12 fixed parents, with guards based on observed track/coverage changes, approach, commitment and stabilization. There is one-second hysteresis and at most two evidence-change guards. Never-triggered guards remain observed outcomes, not invalid scenes.

{table(['Protocol','System','Injected ticks','Parents','Supported','Refuted','Unresolved','Mean net m','Switches','Fallback decisions'],liverows)}

Mean net advance first takes the minimum across compatible worlds for each parent, then averages parents. Switches and fallback decisions are summed across individual world executions, so they can exceed the parent count. High support obtained by falling back to a protected stop must be read together with its reduced progress.

The low-level tracker remains active every tick. Switching preserves physical state, actuator queues, tracking state and remembered observations; the selected high-level controller begins its declared state machine at that query. Complete trajectories are scored without resetting the original horizon. Independent mixed-policy prefix replay is qualified separately; individual safe reference segments are never spliced into a claimed safe live trajectory.

All world outcomes, exact input histories, decisions and command activation frames remain in `live/` and the referenced raw runs. `evaluation/live_failures.json` localizes first component/contact/terminal failures and the last decision; `evaluation/live_outcomes.json` contains robust groups and explicit NOT_SUPPORTED U rows. Its per-world records separately report contact, operating/physical/clearance/road failures, maximum planar acceleration, maneuver-departure delay, full-body exit time, final net advance and accepted terminal modes. A missing departure or exit event is not zero delay or completed progress. Peak acceleration is a limited comfort diagnostic, not passenger-comfort validation. A robust positive requires all compatible worlds and matching initial inputs.

Inference wall time is measured while synchronous simulation is paused. The separate delay panel holds previous controls while 0, 4 or 10 ticks advance, giving 0, 0.2 or 0.5 seconds of injected simulation delay in addition to the configured sensor and command queues. `evaluation/latency_observations.json` records both; neither establishes production real-time performance. Deferral invokes a physical hold and is included in live outcomes, while initial offline tables retain NO_SELECTION.

The gallery includes four additional fresh reference-student event recordings with numbered decision points as well as all 20 variants and protected-wait controls. Camera views are audit imagery, not policy observations.
''')
 claimrows=[
 ['Four families / 20 variants','COMPLETED','runtime/final_qualification_SF*.json; acquisition_manifest.json; gallery/manifest.json','Custom finite panel; variant names are not assigned outcomes.'],
 ['960 main + 240 transfer parents','COMPLETED','cohort960_gate.json; matrices/; evaluation/physical_audit.json','108 main lineage roots; transfer descendants are not new independent roots.'],
 ['Full-trajectory finite-world recovery','COMPLETED','evidence_v2_freeze.json; evaluation/world_outcomes.jsonl','No unrestricted-control or infinite-horizon guarantee.'],
 ['Matched prehistories and exact physical prefixes','COMPLETED','matrices/* initial_audit; runtime/replay_final.json; runtime/mixed_policy_replay_qualification.json','Only qualified matched histories contribute conditional labels.'],
 ['Learned prediction useful for recovery','NOT_ESTABLISHED','evaluation/paired_intervals.json; evaluation/dynamics_diagnostics.json; evaluation/measured_successor_decisions.json','Seed directions disagree; recovery-supervised dynamics have higher recorded-action error and no clear advantage over the head-only control.'],
 ['Cross-reveal U learned imagination','NOT_SUPPORTED','MODEL_CARD.md; evaluation/decisions.json','No belief-state branch propagation implementation.'],
 ['Budgeted checked teachers and trained reference student','COMPLETED','teachers/; students/; evaluation/student_comparisons.json','Cached policy checks are distinct from paid physical acquisition.'],
 ['On-policy learner-state aggregation','COMPLETED','on_policy/summary.json; on_policy/fitting_complete.json','One iteration, single-seed diagnostic and fixed extra-update control.'],
 ['Deployment of additional on-policy checkpoints','COMPLETED' if read(BASE/'on_policy/live_plan.json')['eligible'] else 'NOT_RUN','on_policy/live_plan.json; on_policy/evaluation.json','The 28-system deployment cap determines eligibility; offline held-out evaluation still runs for both matched checkpoints.'],
 ['Continuous timing-window location prediction','NOT_SUPPORTED','development_timing_windows.json; development_merge_timing_window.json; evaluation/option_change_predictions.json','Sampled empirical delay windows were executed; no continuous switching-time estimator or dense timing-label grid was defined.'],
 ['Broad gain-recognition benefit','INSUFFICIENT_POSITIVE_EVIDENCE','evaluation/option_change_predictions.json','Only one gain among 300 resolved held-out successor candidate pairs; no outcome-based resampling.'],
 ['Event-driven recovery in continuous CARLA','COMPLETED','live/events/; evaluation/live_outcomes.json','Observed finite-world outcomes, including failures and fallback.'],
 ['Production real-time performance','NOT_MEASURED','evaluation/latency_observations.json','Paused inference and injected-delay sensitivity only.'],
 ['Human/vision traffic realism and legal compliance','NOT_MEASURED','ACTOR_INFORMATION_AUDIT.md','Ideal structured observations and custom closed-course actor laws.'],
 ['Prediction controller clock, known memory and actuator queue','IMPLEMENTED_AND_TESTED','runtime/forecast_adapter_tests.log; forecast_adapter_freeze.json; evaluation/dynamics_diagnostics.json','Vehicle/actor dynamics and undelivered sensor packets remain predictions; exact physical replay is a separate test.'],
 ['Previous missions preserved','VERIFIED' if (BASE/'preservation_verification.json').exists() and read(BASE/'preservation_verification.json')['passed'] else 'VERIFICATION_REQUIRED','preservation_manifest.json; preservation_verification.json','Final content hash verification is required before delivery.'],
 ]
 with (BASE/'CLAIM_LEDGER.csv').open('w',newline='') as f:w=csv.writer(f);w.writerow(['capability','status','evidence','limitation']);w.writerows(claimrows)
 write(BASE/'resource_summary.json',dict(attempts=len(attempts),by_allocation=dict(cost),maximum=40000,free_disk_floor_gib=50));figures();write(BASE/'reports_generated.json',dict(time=time.time(),complete=True))
if __name__=='__main__':main()
