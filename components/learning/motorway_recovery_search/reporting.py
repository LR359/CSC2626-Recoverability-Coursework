"""Generate the handback from recorded outcomes; never assume a positive result."""
import json,collections,math,time,csv
from pathlib import Path
from .common import ROOT,BASE,write,open_trace,digest,resolve_run
from .archive import build
def collect():
 runs=[]
 repair=BASE/'comparison_repair.json';superseded=set(json.loads(repair.read_text())['superseded_attempts']) if repair.exists() else set()
 for p in sorted((BASE/'runs').glob('*/job.json')):
  job=json.loads(p.read_text())['job'];op=p.parent/'outcome.json';outcome=json.loads(op.read_text()) if op.exists() else None;ex=p.parent/'execution.json';execution=json.loads(ex.read_text()) if ex.exists() else None
  if p.parent.name in superseded:job=dict(job,kind='superseded_'+job.get('kind','development'))
  runs.append(dict(id=p.parent.name,job=job,outcome=outcome,execution=execution,error=json.loads((p.parent/'error.json').read_text()) if (p.parent/'error.json').exists() else None))
 return runs
def table_counts(runs,kind):
 selected=[r for r in runs if r['job'].get('kind')==kind];c=collections.Counter(r['outcome']['status'] if r['outcome'] else 'NO_OUTCOME' for r in selected)
 return '| '+kind+' | '+str(len(selected))+' | '+str(c['SUPPORTED'])+' | '+str(c['REFUTED'])+' | '+str(c['UNRESOLVED'])+' | '+str(c['INVALID_SCENE'])+' | '+str(c['NO_OUTCOME'])+' |'
def summarize():
 runs=collect();archive=build();ledger=[json.loads(l) for l in (BASE/'attempts.jsonl').read_text().splitlines()];ids={r['id'] for r in ledger};started={r['id'] for r in ledger if r['status']=='STARTED'};outcomes=[r for r in runs if r['outcome']];manifest=json.loads((ROOT/'configs/mission13/frozen_manifest.json').read_text());assigned=[]
 for l in manifest['lineages']:
  for w in l['worlds']:
   for p in manifest['references']:
    tag=resolve_run(w['id']+'_'+p['id']);assigned.append(dict(id=tag,present=(BASE/'runs'/tag/'outcome.json').exists()))
 summary=dict(updated_unix=time.time(),attempt_ids=len(ids),started_ids=len(started),physical_attempt_ceiling=12000,main_reference_expected=1152,main_reference_outcomes=sum(x['present'] for x in assigned),missing_main=[x['id'] for x in assigned if not x['present']],counts_by_kind={k:dict(collections.Counter(r['outcome']['status'] if r['outcome'] else 'NO_OUTCOME' for r in runs if r['job'].get('kind')==k)) for k in sorted({r['job'].get('kind','development') for r in runs})},parent_counts=archive['counts'],neural_fits=sum(json.loads(l)['status']=='STARTED' for l in (BASE/'learning/fits.jsonl').read_text().splitlines()) if (BASE/'learning/fits.jsonl').exists() else 0,primary_checkpoints=len(list((BASE/'learning').glob('proposal_seed*.pt'))))
 write(BASE/'summary.json',summary)
 fields=['id','kind','lineage','split','world','family','selection_attribution','status','policy_status','query_s','envelope_margin_mps2','clearance_margin_m','road_margin_m','progress_m','contacts','terminal','projection_fraction']
 with (BASE/'all_runs.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
  for r in runs:
   j=r['job'];o=r['outcome'] or {};m=o.get('margins',{});family=j.get('policy',{}).get('family');attribution='fixed descriptor';selection=BASE/'runs'/r['id']/'live_selection.json'
   if selection.exists():
    s=json.loads(selection.read_text())
    if s.get('selected_controller_executed'):family=s['response']['descriptor']['family'];attribution='selected proposal'
    else:family='B';attribution='deadline fallback' if s.get('fallback_executed') else 'no query'
   writer.writerow(dict(id=r['id'],kind=j.get('kind'),lineage=j.get('lineage'),split=j.get('split'),world=j.get('world'),family=family,selection_attribution=attribution,status=o.get('status','NO_OUTCOME'),policy_status=o.get('policy_status'),query_s=(r['execution'] or {}).get('query'),envelope_margin_mps2=m.get('envelope'),clearance_margin_m=m.get('clearance'),road_margin_m=m.get('road'),progress_m=o.get('progress_m'),contacts=len(o.get('ego_contacts',[])),terminal=o.get('terminal_mode'),projection_fraction=o.get('projected_fraction')))
 return summary,runs,archive
def reports(final=False):
 summary,runs,archive=summarize();status='FINAL RECORDED RESULTS' if final else 'IN PROGRESS — NOT A COMPLETION CLAIM';source=json.loads((BASE/'source/provenance.json').read_text());counttable='\n'.join(table_counts(runs,k) for k in ['main_reference','offline_search','matched_U','matched_P','matched_PU','fresh_live','numerical_confirmation','media'])
 texts={}
 texts['SOURCE_AND_CONTRACT_AUDIT.md']=f'''# Mission 13 — Source and contract audit

{status}

The supplied 21-page PDF was read in full, together with the attached mission text and the repository assignment. The assignment names a DOCX; the user supplied the same-title PDF. Its SHA-256 is `{source['report_pdf_sha256']}`. Extracted text and the pasted mission are retained in `source/`.

V6-REFERENCE is preserved: archive SHA-256 `{source['archive_sha256']}`, {source['verified_manifest_entries']} verified members. `source/preserved_files.json` records original code/config hashes. Missions 1–12 and the original v6 files were not edited. New original-controller replays are separately named `m13_v6_reference_replay` and `m13_v6_reference_no_aeb` under the old replica output directory.

The supplied v6 trace is a reconstruction, not source-vehicle telemetry. Its retrospective horizontal diagnostic finds −11.4499 m/s² braking, +5.6445 m/s² propulsion, 11.5514 m/s² combined acceleration, and 44/501 samples above the proposed combined cap. The original ten-second no-contact result is not an E13 witness. The new independent audit is in `source/recomputed_audit/`.

E13 is a new twenty-second contract with a checked final three-second continuation. The operational envelope is a simultaneous truncated circle: ax ≥ −9.80665, ax ≤ 4.903325, |ay| ≤ 9.80665, hypot(ax,ay) ≤ 9.80665 m/s². Acceleration is kinematic at the actor reference point in the local road plane, aligned to projected vehicle forward. Raw world vectors, full rotation, road pitch/bank/normal, exact basis, and timestamp-aligned finite differences remain in every trace. Standing gravity is not added to the planar budget.

Requested projection, applied pedals/steering, and measured feasibility are distinct. Original tire friction, mass and brake torque are retained and logged. The cheap model's force bound is a conservative modeling assumption, not a measured friction coefficient or a pure-tire-force estimate.

The frozen manifest contains 128 independent lineages (64/16/16/32 train/validation/calibration/test), 192 required worlds and six fixed references. Siblings, world branches, policies, prefixes and delay repeats remain in the same group. The reserved test conjunction is encoded before outcomes. No assigned test scene is replaced by outcome.

`freeze.json`, `search_freeze.json`, and the copied frozen code identify the contracts. A documented post-freeze setup amendment fixes an unscored spawn overlap in slow benign cases without changing their assigned scored poses/speeds/traffic laws. Four failed starts are retained and linked through `execution_aliases.json`. A visibility performance refactor produced byte-for-byte equal packets over 2,000 checked snapshots. Subsequent storage changes are lossless codec changes, not changed measurements.
'''
 texts['PHYSICS_QUALIFICATION.md']=f'''# Mission 13 — Physics qualification

{status}

CARLA 0.9.15, Town04, Tesla Model 3 ego, RTX 5090. Owned workers have separate RPC ports and user directories. The primary physics/control/sensor period is 20 ms, with 5 ms substeps. Fine-step checks use 10 ms physics while retaining 20 ms control/sensor scheduling. Native media uses Epic rendering; scored dynamics remain physical.

The isolated response sweeps retained all failures. Direct brake-force mapping failed: this vehicle has substantial zero-throttle engine braking, and low-speed brake locking produced large raw impulses. The calibrated tracker uses speed-dependent feedforward plus acceleration feedback, coupled request projection, a 0.6/s normalized steering rate, pedal slew limits and a low-speed coast-to-stop/hold regime. Positive restart authority is restricted below 3 m/s after a fine-step startup excursion. No measured state is clipped. No scored teleport, velocity reset, friction increase or brake-torque change is used.

The current qualification grid covers rest and 50/90/100/110/120 km/h straight holding, acceleration, braking and combined steering. `qualification_audit.json` retains raw peaks, contacts, actual road-wheel angle/rate and API-versus-FD discrepancies. API acceleration and finite differences agree closely because they derive from the same simulator velocities; this is a timestamp cross-check, not an independent sensor validation. The strongest isolated 110 km/h braking check remained inside 1g; the qualified anchor strongest-brake runs `q09_strong_anchor_20` and `_10` had margins about 0.233 and 0.267 m/s² respectively. These are runtime-scoped measurements.

The 0.15 m/s² acceptance guard is not permission to exceed a cap. Any raw negative envelope margin is a refutation at the declared runtime. Positive margins below the guard are unresolved. Low-speed restart showed greater step sensitivity, but its restricted response remained comfortably inside the caps. Finer-step confirmations and near-boundary disagreements are retained separately; they must not be converted into a universal continuous-time guarantee.

Traffic qualification repaired automatic-gear transients in the Lincoln/Audi A2 with fixed second gear and bounded the Patrol's positive actuator rebound. Original physical parameters remain in each run's `physics.json`. The original and repaired traffic are different conditions. Non-ego contacts, raw excursions and body proximity remain visible; post-ego-impact consequences are retained rather than deleted.

The cheap model fits a longitudinal actuator lag, speed/grade response and dynamic bicycle cornering stiffness from isolated data, with a low-speed fallback. Its held-out diagnostics are conditional one-step checks. The physical shortlist audit demonstrated substantial long-horizon false rejection/false acceptance, so it is qualified only as a ranking model. It never supplies reference labels. Two of eight offline shortlist positions are reserved for rejected/uncertain candidates.
'''
 texts['SCENARIO_AND_OBSERVATION_CONTRACT.md']=f'''# Mission 13 — Scenario and observation contract

{status}

All eleven NPCs persist: cutout lead, revealed slow sedan, left blocking SUV, right lead SUV, near-right sedan, distant left van, centre distant sedan, right distant sedan, left middle SUV, left far hatchback and left queue sedan. The five original left-lane vehicles remain distinct from the cutout lead. The slow sedan exists before reveal.

E13 retains the original actor blueprints and anchor initial gaps. Traffic repair version 10 preserves speed knots through ten seconds; the lead tracking preview is 0.80 s rather than the original 0.35 s to avoid an artificial lead/slow-car collision under the constrained tracker. Two distant actors slow for the actual mapped bend after ten seconds. Left-middle SUV following begins at the start; other NPC following starts after ten seconds. This NPC law excludes ego. Its mechanisms remain fixed across ego alternatives, although NPC trajectories may differ after impacts. The original choreography is not described as interactive ground-truth traffic.

The main variations are frozen independently of search. They include high-speed 90–120 km/h, approximately matched response slack, ample-gap, boundary and benign 50 km/h panels, small independently qualified hazard variations, and held-out speed/gap conjunctions. Benign cases can still deliver a braking cue; unnecessary response and progress are therefore reported. Three-world lineages share an explicit identical knot at 4 s and branch only in later SUV continuation. Common-history tolerances were fixed before comparison; no per-world hindsight policy selection is called robust.

The sensor is declared ideal structured 360° sensing within 150 m, with centroid/four-corner visibility rays blocked by every other opaque vehicle body. It is not image perception. Public tracks are assigned at first sight. Hidden tracks retain stale observations for at most four seconds and are not refreshed from ground truth. The policy uses only fresh relevant tracks. There is no four-object truncation: the learned encoder has eleven-object capacity with visible/stale/absent masks and shared physical scales.

The primary delivered cue is front-corridor TTC below 3.5 s, or visible braking below −2 m/s² sustained for 0.12 s within 100 m and near the approach lane. First visibility, cue, policy activation, queued request, actual applied command and measured response are distinct. The primary command budget is 0.20 s. The actual query-entry control is held during that window. Pre-decision and post-tick frames/timestamps are explicit. Public packets contain no role names, world/template IDs, future knots or evaluator labels.

Full approach, cue-origin response and physically executed committed successors are separate protocols. A successful earlier stop is legitimate; evasion is not mandatory. Supported recovery requires swept ego-body reserve ≥0.30 m against every participant, road reserve ≥0.05 m, measured envelope/stability, and final three-second supported spacing and lane stability or a protected hold. Primary clearance followed by a secondary collision fails. `semantic_checks`, all contacts and failed mutations are retained independently of ego policy success.
'''
 texts['SEARCH_RESULTS.md']=f'''# Mission 13 — Search results

{status}

Main reference outcomes currently present: **{summary['main_reference_outcomes']}/1152**. Unique physical attempt IDs recorded: **{summary['attempt_ids']}**, ceiling 12,000. The ceiling is not an instruction to exhaust calls.

| Execution kind | Recorded | Supported | Refuted | Unresolved | Invalid scene | No outcome |
|---|---:|---:|---:|---:|---:|---:|
{counttable}

The six complete feedback families are B, F, R, BR, L and RA. Strongest braking uses the maximum calibrated request through the same shared tracker. Reference descriptors are frozen across scenes; locally optimized entries are separately named and never relabeled as one cross-scene coordinate.

The offline optimizer is **iCEM-inspired**, not a full iCEM reproduction: 128 candidates per family per iteration, four iterations (3,072 cheap rollouts/history), correlated four-knot braking perturbations, within-family elites and memory, variance floors, and a fixed exploration share. Families are never averaged across left/right. A feasibility-first surrogate ranks proposals; reward cannot grant physical support. Physical shortlists contain six family winners plus two rejected/uncertain audits. All eight execute in every required world.

On the exposed anchor pilot, the first shortlist had one supported candidate out of eight, including a model-rejected candidate. After development-only ranking repair, the second shortlist had four supported candidates, including braking, following and staged brake-then-right. Raw cap excursions in other candidates remain refutations. The model's collision assumptions can reject physically supported stops. These failures are evidence against treating imagination as a certificate.

The complete-world archive currently contains {archive['counts']}. Missing/invalid/ambiguous worlds remain unknown unless another valid world supplies a policy counterexample. A single supported world is not robust support. Exhausting these finite descriptors or budgets is not proof of physical impossibility. Lower contact closing speed is retained only as mitigation evidence, not recovery or an injury claim.

See `all_runs.csv`, `DEMONSTRATION_ARCHIVE/parents_all.json`, per-run `outcome.json`, and full losslessly stored traces. Cost curves, actual executed selection, projection intervention, fallback use and seed variability are reported by the matched-comparison analysis when complete.
'''
 texts['LEARNED_PROPOSAL_RESULTS.md']=f'''# Mission 13 — Learned proposal results

{status}

Completed proposal checkpoints: **{summary['primary_checkpoints']}/3 primary seeds**, with at most six total fits permitted. No optional aggregation is claimed unless separately executed and recorded.

Training sources are independently checked complete-world TRAIN parents. The compact model uses shared object scaling and masked mean/max aggregation over all eleven possible actors at three history snapshots. It emits six separate maneuver heads and bounded feedback parameters. Role names, future actor knots, world identifiers and evaluator labels are not inputs. Incompatible left/right actions are not averaged into one trajectory.

The teacher archive includes independently checked optimizer candidates and its qualified fixed warm starts. For each supported family, one complete-world verified descriptor is retained as a mode target. Train/validation/calibration/test groups remain disjoint. There is no architecture sweep and no use of test optimized policies during fitting. `learning/training_sources.json`, seed checkpoints and fit ledgers identify actual data and updates.

U uses ordinary mode-separated search. P executes the learned proposal. P+U seeds no more than half the population from the learned heads and retains generic exploration. U and P+U share model rollout counts, physical verification budgets, sensor/actuator authority and timing. Proposal likelihood is not a support probability. Offline paused planning plus an injected delay is labeled as such; a fresh deadline overrun invokes the same named strongest-braking fallback and is not credited to neural selection.

The result is optimizer-to-policy distillation on one mechanism/site, not full APEX, DAgger aggregation, image perception, or a general autonomous-driving policy. The learned model may add no value or make search worse. Final comparison metrics and exact local blockers are taken from executed evidence, never assumed from fitting loss.
'''
 texts['RESEARCH_DECISION.md']=f'''# Mission 13 — Research decision

{status}

The original v6 no-contact reconstruction is outside the proposed new envelope and cannot serve directly as a constrained demonstration. The separately repaired E13 anchor supports a complete strongest-braking response at the delivered cue in the qualified primary/fine-step anchor runs. This is a measured finite-condition witness, not a statement about the real dashcam vehicle or all possible futures.

The study currently has {summary['main_reference_outcomes']}/1152 main reference outcomes and {summary['neural_fits']} completed neural fits. This document does not call the mission complete while mandatory executions or handback checks remain.

The central finding from qualification is that a projected request does not enforce a measured cap. Engine braking, low-speed static impulses, traffic gear transitions, road continuation and queued timing materially changed the outcome. The physical evaluator must stay independent of both the shared filter and the search surrogate.

Search produced distinct supported anchor behaviors in its development pilot, but it also favored trajectories that violated actual caps and rejected a physically supported candidate. A future recovery world model can fairly target action-conditioned complete recoverability under explicit information, timing, world and terminal contracts. It cannot fairly claim safety from a low surrogate loss, first-obstacle clearance, source-video similarity or a single-world score.

Whether a learned proposal improves ordinary search is left to the completed matched U/P/P+U evidence. Do not infer a learned improvement from the presence of checkpoints, filter intervention, fallback success, or the optimizer's hindsight best trajectory.
'''
 for name,text in texts.items():(BASE/name).write_text(text)
 print('REPORTS',status,summary['main_reference_outcomes'],summary['attempt_ids'],flush=True)
if __name__=='__main__':
 import sys
 reports('--final' in sys.argv)
