"""Reporting-only option-change and stratified analyses with frozen thresholds."""
import collections,json
import numpy as np
import torch
from .common import BASE,read,write
from .dataset import load_items
from .successor_data import load as successor_items
from .teachers import predictions
from .learning import load_model,ARMS
from .evaluate import bootstrap_pair,summarize

CLASSES=['gain','loss','stable_supported','stable_refuted']
def change(before,after):
 return ('stable_supported' if after else 'loss') if before else ('gain' if after else 'stable_refuted')

def confusion(rows):
 result={}
 for label in CLASSES:
  tp=sum(r['actual']==label and r['predicted']==label for r in rows)
  predicted=sum(r['predicted']==label for r in rows);actual=sum(r['actual']==label for r in rows)
  result[label]=dict(actual=actual,predicted=predicted,true_positive=tp,precision=tp/predicted if predicted else None,recall=tp/actual if actual else None)
 return dict(candidate_pairs=len(rows),classes=result,accuracy=sum(r['actual']==r['predicted'] for r in rows)/len(rows) if rows else None,false_changes=sum(r['actual'].startswith('stable') and r['predicted'] in ['gain','loss'] for r in rows))

def option_changes():
 main={x['id']:x for x in load_items(('TEST',))};successors=successor_items(['TEST']);cal=read(BASE/'calibration.json');initial={(p['system'],p['id']):p for p in read(BASE/'evaluation/predictions.json')};rows=[];excluded=[];query_rows=[]
 for arm in ARMS:
  for seed in [0,1,2]:
   name=arm+'_seed%d'%seed;xs=[x for x in successors if not arm.startswith('W') or x['world_model_supported']]
   model,_=load_model(BASE/'models'/name/'best.pt');prs=predictions(model,xs);threshold=cal[name]['0.9']['chosen']['threshold']
   for x,p in zip(xs,prs):
    pid=x['id'].split('_successor_')[0];original=main[pid];before=initial[name,pid]['score'];checked=np.flatnonzero(x['mask']).tolist();base=dict(system=name,query=x['id'],parent=pid,root_id=x['root_id'],family=x['parent']['family'],site=x['parent']['site_id'],query_time_s=x['query_time_s'],prefix_safe=x['prefix_safe'],compatible_worlds=x['matching_worlds'],threshold=threshold)
    for i in range(6):
     if i not in checked or original['statuses'][i] not in ['SUPPORTED','REFUTED'] or x['statuses'][i] not in ['SUPPORTED','REFUTED']:
      excluded.append(dict(**base,policy=i,initial=original['statuses'][i],successor=x['statuses'][i],reason='Unchecked or unresolved continuation'));continue
     actual_before=original['statuses'][i]=='SUPPORTED';actual_after=x['statuses'][i]=='SUPPORTED';pred_before=before[i]>=threshold;pred_after=p['score'][i]>=threshold
     for route,pb,pa in [('frozen_model',pred_before,pred_after),('predicted_initial_no_change',pred_before,pred_before),('privileged_reference_initial_no_change',actual_before,actual_before)]:
      rows.append(dict(**base,route=route,policy=i,actual=change(actual_before,actual_after),predicted=change(pb,pa),initial_score=before[i],successor_score=p['score'][i]))
    resolved=[i for i in checked if original['statuses'][i] in ['SUPPORTED','REFUTED'] and x['statuses'][i] in ['SUPPORTED','REFUTED']]
    query_rows.append(dict(**base,checked=checked,resolved=resolved,actual_checked_set_loss=bool(resolved) and any(original['statuses'][i]=='SUPPORTED' for i in resolved) and not any(x['statuses'][i]=='SUPPORTED' for i in resolved),predicted_checked_set_loss=bool(resolved) and any(before[i]>=threshold for i in resolved) and not any(p['score'][i]>=threshold for i in resolved)))
   unsupported=[x['id'] for x in successors if arm.startswith('W') and not x['world_model_supported']]
   excluded.extend(dict(system=name,query=q,reason='NOT_SUPPORTED cross-reveal U imagination') for q in unsupported)
 grouped=collections.defaultdict(list)
 for row in rows:
  grouped[row['system'],row['route'],'ALL'].append(row);grouped[row['system'],row['route'],row['family']].append(row)
 metrics=[dict(system=k[0],route=k[1],family=k[2],**confusion(v)) for k,v in sorted(grouped.items())]
 write(BASE/'evaluation/option_change_predictions.json',dict(rows=rows,excluded=excluded,query_rows=query_rows,metrics=metrics,scope='Frozen 90% calibration thresholds; independently replayed TEST successor histories. The stable classes are tested predictions, not copied labels, except the explicitly privileged reference-initial baseline. A loss of all four checked options is not six-policy library emptiness. Suffix gains after prefix failure do not repair the original maneuver. History compatibility may change at observation events.',window_location_error=dict(status='NOT_SUPPORTED',reason='No continuous switching-time estimator or dense independent time-grid target was defined. Sampled development timing intervals are retained separately.')))
 print('OPTION CHANGE METRICS',len(rows),flush=True)

def stratified_intervals():
 rows=read(BASE/'evaluation/decisions.json');out=[]
 for panel in sorted({r['panel'] for r in rows}):
  panel_rows=[r for r in rows if r['panel']==panel]
  strata=[('family',s) for s in sorted({r['family'] for r in panel_rows})]+[('site',s) for s in sorted({r['site'] for r in panel_rows})]
  for kind,value in strata:
   rs=[r for r in panel_rows if r[kind]==value]
   for seed in [0,1,2]:
    for a,b in [('K-C6','K-D6'),('C6','D6'),('W6-R','W6'),('W6-R','W6-R_head_only')]:
     an=a+'_seed%d'%seed;bn=b+'_seed%d'%seed
     ai={r['parent'] for r in rs if r['system']==an and r['outcome']!='NOT_SUPPORTED'};bi={r['parent'] for r in rs if r['system']==bn and r['outcome']!='NOT_SUPPORTED'}
     if ai&bi:out.append(dict(panel=panel,stratum=kind,value=value,**bootstrap_pair(rs,an,bn)))
 write(BASE/'evaluation/stratified_paired_intervals.json',dict(rows=out,scope='Descriptive paired root-cluster bootstrap within each family or physical site, separately for ordinary, boundary and each transfer panel. Few-root intervals can be degenerate; no multiplicity-adjusted superiority or population-of-sites claim.'))

def teacher_disagreement():
 data={n:read(BASE/'teachers'/(n+'.json')) for n in ['REFERENCE','DIRECT_CHECKED','COMPOSITIONAL_CHECKED']};items={x['id']:x for x in load_items(('TRAIN',))+successor_items(['TRAIN'])};conditions=[];pairs=[]
 for name,targets in data.items():
  counts=collections.Counter(i for r in targets.values() for i in r['targets']);advances=[max(items[q]['progress'][i]*100 for i in r['targets']) for q,r in targets.items() if r['status']=='VERIFIED_TARGET'];conditions.append(dict(teacher=name,histories=len(targets),target_action_counts=dict(counts),distinct_positive_actions=len([i for i in counts if i<6]),positive_histories=len(advances),mean_best_target_max_advance_m=float(np.mean(advances)) if advances else None))
 for i,a in enumerate(data):
  for b in list(data)[i+1:]:
   ids=sorted(set(data[a])&set(data[b]));pairs.append(dict(a=a,b=b,histories=len(ids),identical_sets=sum(set(data[a][q]['targets'])==set(data[b][q]['targets']) for q in ids),both_positive=sum(data[a][q]['status']=='VERIFIED_TARGET' and data[b][q]['status']=='VERIFIED_TARGET' for q in ids),disjoint_positive_sets=sum(data[a][q]['status']=='VERIFIED_TARGET' and data[b][q]['status']=='VERIFIED_TARGET' and not set(data[a][q]['targets'])&set(data[b][q]['targets']) for q in ids)))
 write(BASE/'evaluation/teacher_target_disagreement.json',dict(conditions=conditions,pairs=pairs,scope='Exact sets of structurally canonical complete controllers, including missing targets and shared negatives. Counts across set-valued targets are not sampled action frequencies. Progress is maximum advance, not route completion.'))

def deployment_input_audit():
 from .audit import compare_initial
 predicted={(r['system'],r['id']):r for r in read(BASE/'evaluation/predictions.json')};rows=[]
 for path in sorted((BASE/'live/one_shot').glob('*.json')):
  g=read(path)
  if not g.get('complete'):continue
  pid=g['parent']['id'];reference=read(BASE/'matrices'/(pid+'.json'));name=g['system']['name']
  for r in g['records']:
   baseline=next(x for x in reference['records'] if x['world']==r['world']);audit=compare_initial([baseline['run'],r['run']]);responses=read(r['run']+'/selector_responses.json');pr=predicted.get((name,pid));error=max(abs(a-b) for a,b in zip(pr['score'],responses[0]['result']['scores'])) if pr else None
   rows.append(dict(parent=pid,system=name,world=r['world'],attempt=r['attempt'],reference_attempt=baseline['attempt'],initial_audit=audit,maximum_initial_score_difference=error,score_agreement=None if error is None else error<1e-5))
 write(BASE/'evaluation/deployment_input_audit.json',dict(rows=rows,all_initial_histories_match=all(r['initial_audit']['match'] for r in rows),all_compared_critic_scores_agree=all(r['score_agreement'] is not False for r in rows),scope='New one-shot CARLA initial histories, queues and tracker state compared with their independently acquired same-world reference. Critic scores compare singleton live and batched offline inference, tolerance 1e-5; this is numerical interface agreement, not outcome certification.'))

def denominators():
 m=read(BASE/'acquisition_manifest.json');grouped=collections.defaultdict(list)
 for p in m['parents']+m['transfer']:grouped[p['family'],p['split'],p['panel']].append(p)
 panels=[]
 for key,ps in sorted(grouped.items()):
  records=[r for p in ps for r in read(BASE/'matrices'/(p['id']+'.json'))['records']]
  panels.append(dict(family=key[0],split=key[1],panel=key[2],parents=len(ps),lineage_roots=len({p['root_id'] for p in ps}),history_world_columns=sum(len(p['worlds']) for p in ps),distinct_candidates_per_parent=6,physical_executions=len(records),recorded_frames=sum(r['frames'] for r in records)))
 successors=[]
 for family in ['SF01','SF02','SF03','SF04']:
  ps=[read(p) for p in (BASE/'successors').glob('*.json') if read(p)['parent']['family']==family];queries=[x for x in successor_items(['TRAIN','VALIDATION','CALIBRATION','TEST']) if x['parent']['family']==family]
  successors.append(dict(family=family,parent_profiles=len(ps),lineage_roots=len({p['parent']['root_id'] for p in ps}),event_world_entries=sum(len(p['events']) for p in ps),qualified_history_queries=len(queries),physical_continuations=sum(len(e.get('records',[])) for p in ps for e in p['events'])))
 on=[read(p) for p in (BASE/'on_policy').glob('m06_*train*.json')];on=[x for x in on if x.get('complete')]
 write(BASE/'evaluation/denominators.json',dict(panels=panels,successors=successors,on_policy=dict(parents=len(on),lineage_roots=len({x['parent']['root_id'] for x in on}),note='The legacy summary key root_parents counts parent profiles, not distinct lineage roots.'),scope='Parent profiles, grouped lineage roots, compatible-world columns, controller executions and frames are different denominators. Optimization seeds are never counted as new roads.'))

def mechanism_examples():
 from .evidence_v2 import rescore
 from .evidence import aggregate
 physical=read(BASE/'evaluation/physical_audit.json');timing=[];sources=read(BASE/'development_timing_windows.json')+read(BASE/'development_merge_timing_window.json');groups=collections.defaultdict(list)
 for x in sources:groups[x['family'],x['delay_s']].append(x['result'])
 for (family,delay),records in sorted(groups.items()):
  p=read(records[0]['run']+'/request.json')['definition']['parent'];scored=[dict(rescore(r),acquisition_status_v1=r.get('acquisition_status_v1',r['status'])) for r in records];timing.append(dict(family=family,delay_s=delay,robust_status=aggregate(p['worlds'],scored),worlds=p['worlds'],records=scored))
 terminal_examples=collections.defaultdict(list)
 for line in (BASE/'evaluation/world_outcomes.jsonl').read_text().splitlines():
  r=json.loads(line)
  if r['events'].get('first_conflict_cleared') is not None and not r['terminal_pass'] and not r['contact'] and not r['first_violation']:terminal_examples[r['family']].append(r)
 secondary=[]
 for family in ['SF01','SF02','SF03','SF04']:
  xs=[r for r in physical['post_first_conflict_hard_failures'] if r['family']==family]
  if not xs and not terminal_examples[family]:secondary.append(dict(family=family,status='NOT_PRESENT',scope='No measured earliest hard violation or isolated terminal failure after first-conflict clearance in the acquired panel.'));continue
  example=sorted(xs or terminal_examples[family],key=lambda r:(r['parent'],r['attempt']))[0];g=read(BASE/'matrices'/(example['parent']+'.json'));records=[rescore(r) for r in g['records']];bad=next(r for r in records if r['attempt']==example['attempt']);witness=next((r for r in records if r['world']==bad['world'] and r['status']=='SUPPORTED'),None)
  secondary.append(dict(family=family,status='MEASURED_POST_CLEARANCE_HARD_FAILURE' if xs else 'MEASURED_POST_CLEARANCE_TERMINAL_FAILURE',counterexample=bad,same_world_supported_alternative=witness,clearance_event_s=bad['events']['first_conflict_cleared'],first_hard_failure_s=example.get('first_hard_violation_s'),scope='Full-trajectory failure after the measured first-clearance event. Terminal noncompletion is kept separate from physical failure. The label alone does not identify a secondary actor or establish a causal forecast-versus-readout attribution.'))
 write(BASE/'evaluation/mechanism_examples.json',dict(timing_sweeps=timing,secondary=secondary,scope='Illustrative retained evidence selected after evaluation for inspection; excluded from random performance claims. Timing sweeps were executed on development before test unlock and are rescored with the same frozen final-continuation contract. Finite sampled delays do not certify intervals between samples.'))

def on_policy_metrics():
 rows=read(BASE/'on_policy/evaluation.json')['rows'];table=[];intervals=[]
 for panel in sorted({r['panel'] for r in rows}):
  rs=[r for r in rows if r['panel']==panel]
  for name in sorted({r['system'] for r in rs}):table.append(dict(panel=panel,system=name,**summarize([r for r in rs if r['system']==name])))
  intervals.append(dict(panel=panel,**bootstrap_pair(rs,'student_REFERENCE_AGGREGATED_seed0','student_REFERENCE_BC_EXTRA_seed0')))
 write(BASE/'evaluation/on_policy_stratified.json',dict(metrics=table,paired_intervals=intervals,scope='One predeclared aggregation iteration, one optimization seed, matched 300 extra updates. Offline initial decisions only because the 28-system deployment cap is already full. Ordinary, boundary and each transfer panel remain separate; no pooled population-risk or repeated-seed benefit claim.'))

def main():
 assert read(BASE/'evaluation/audits_complete.json')['complete'];torch.set_num_threads(2);option_changes();stratified_intervals();teacher_disagreement();deployment_input_audit();denominators();mechanism_examples();on_policy_metrics();write(BASE/'evaluation/extended_metrics_complete.json',dict(complete=True))
if __name__=='__main__':main()
