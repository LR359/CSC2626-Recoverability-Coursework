"""Reconstruct final scientific audit tables from retained independent evidence."""
import json,csv,hashlib,collections,pickle,time,inspect
from pathlib import Path
import numpy as np
from .common import BASE,read,write,sha
from .evidence_v2 import rescore
from .dataset import load_items
from .audit import rows

def world_export():
 from .evidence import aggregate,library_status
 assert (BASE/'test_unlock.json').exists();dest=BASE/'evaluation/world_outcomes.jsonl';counts=collections.Counter();events=collections.Counter();secondary=[];invalid=[];changed=0;total=0;variants=collections.defaultdict(collections.Counter)
 with dest.open('w') as output:
  for path in sorted((BASE/'matrices').glob('*.json')):
   g=read(path);p=g['parent'];assert g['complete'];group_records=[]
   for record in g['records']:
    r=rescore(record);group_records.append(r);semantic=read(Path(r['run'])/'semantic_measured.json');construction=read(Path(r['run'])/'semantic_construction.json');changed+=r['status']!=r['acquisition_status_v1'];total+=1
    counts[(p['family'],p['panel'],p['split'],r['status'])]+=1
    for event in r['events']:
     if not event.startswith('terminal_'):events[(p['family'],p['variant'],event)]+=1
    hard=min(r['first_violation'].values()) if r['first_violation'] else None;cleared=r['events'].get('first_conflict_cleared')
    if hard is not None and cleared is not None and hard>cleared:secondary.append(dict(parent=p['id'],family=p['family'],variant=p['variant'],attempt=r['attempt'],first_conflict_cleared_s=cleared,first_hard_violation_s=hard,components=r['first_violation'],run=r['run']))
    if not r['valid'] or not construction['valid'] or not semantic['route_valid']:invalid.append(dict(parent=p['id'],attempt=r['attempt'],invalidity=r.get('invalidity'),construction=construction,semantic=semantic))
    row=dict(parent=p['id'],root_id=p['root_id'],family=p['family'],variant=p['variant'],split=p['split'],panel=p['panel'],regime=p['regime'],site=p['site_id'],policy=r['policy'],world=r['world'],attempt=r['attempt'],status=r['status'],acquisition_status_v1=r['acquisition_status_v1'],valid=r['valid'],complete=r['complete'],initial_match=g['initial_audit']['match'],minimum=r['minimum'],contact=r['contact'],terminal_pass=r['terminal_pass'],terminal_modes=r['terminal_modes'],first_violation=r['first_violation'],events=r['events'],progress_m=r['progress_m'],swept_uncertain=r['swept_uncertain'],canonical_margin=r['canonical_margin'],run=r['run'],semantic=semantic)
    output.write(json.dumps(row,allow_nan=False)+'\n')
   if p['panel'] in ['ordinary','boundary_challenge']:
    statuses=[aggregate(p['worlds'],[r for r in group_records if r['policy']==i]) for i in range(6)];v=variants[p['family'],p['variant']];v['queries']+=1;v['robust_hold_supported']+=statuses[0]=='SUPPORTED';v['any_refuted_policy']+='REFUTED' in statuses;v['library_empty']+=library_status(statuses)=='REFERENCE_LIBRARY_EMPTY';v['any_unresolved_policy']+='UNRESOLVED' in statuses
    maneuver=any(statuses[i]=='SUPPORTED' and all(any(mode in r['terminal_modes'] for mode in ['stable_lane_follow','cleared_conflict']) for r in group_records if r['policy']==i) for i in range(6));v['robust_maneuver_witness']+=maneuver;v['wait_and_maneuver_both_supported']+=maneuver and statuses[0]=='SUPPORTED'
 write(BASE/'evaluation/physical_audit.json',dict(world_executions=total,outcome_revision_changes=changed,invalid=invalid,counts=[dict(family=k[0],panel=k[1],split=k[2],status=k[3],count=v) for k,v in sorted(counts.items())],event_counts=[dict(family=k[0],variant=k[1],event=k[2],count=v) for k,v in sorted(events.items())],post_first_conflict_hard_failures=secondary,scope='Scene validity is independent of ego safety or completion. Post-first-conflict failures are measured; attributing them to a specific secondary actor requires the retained trace, not the variant name.'))
 write(BASE/'evaluation/variant_semantics.json',dict(rows=[dict(family=k[0],variant=k[1],**dict(v)) for k,v in sorted(variants.items())],scope='Descriptive semantic coverage of all 960 main parents, not held-out performance. A maneuver witness requires one common supported policy with completed-maneuver terminal modes in every required world. Variant names never assign these outcomes.'))

def history_audit():
 items=load_items(('TRAIN','VALIDATION','CALIBRATION','TEST'),include_transfer=True);signatures=collections.defaultdict(list);vectors=[]
 for x in items:
  f=x['features'];h=hashlib.sha256()
  for key in ['ego','objects','object_mask','lanes','lane_mask','context','candidates']:
   a=np.asarray(f[key]);h.update(key.encode()+str(a.shape).encode()+np.round(a.astype(float),6).tobytes())
  signatures[h.hexdigest()].append(x)
  mask=f['object_mask'][-1];objects=f['objects'][-1][mask];pool=np.concatenate([objects.mean(0),objects.max(0)]) if len(objects) else np.zeros(24);vectors.append(np.concatenate([f['ego'][-1],pool,f['lanes'].mean(0),f['lanes'].max(0),f['context'],f['candidates'].ravel()]))
 exact=[dict(ids=[x['id'] for x in xs],splits=sorted({x['parent']['split'] for x in xs}),panels=sorted({x['parent']['panel'] for x in xs}),roots=sorted({x['root_id'] for x in xs})) for xs in signatures.values() if len(xs)>1];v=np.stack(vectors);train=[i for i,x in enumerate(items) if x['parent']['split']=='TRAIN'];scale=v[train].std(0);scale[scale<1e-6]=1.;v=v/scale;nearest=[]
 for i,x in enumerate(items):
  if i in train:continue
  peers=[j for j in train if items[j]['parent']['family']==x['parent']['family']];distance=np.linalg.norm(v[peers]-v[i],axis=1);j=peers[int(distance.argmin())];nearest.append(dict(query=x['id'],split=x['parent']['split'],nearest_train=items[j]['id'],distance=float(distance.min()),same_root=x['root_id']==items[j]['root_id']))
 write(BASE/'evaluation/observed_history_audit.json',dict(exact_round6_duplicates=exact,cross_split_exact=[x for x in exact if len(x['splits'])>1],nearest_train=nearest,normalizer='Feature-audit standard deviation fitted on TRAIN only; this normalization is not used by the learner.',scope='Exact hash uses full permitted encoded history and public contract. Nearest-neighbor distance uses a declared compact current-state/track/map summary and is a diagnostic, not a proof of statistical independence. Split lineage remains the independent unit.'))

def live_audit():
 from .evidence import aggregate
 records=[];unsupported=[];latencies=[];failures=[]
 for protocol in ['one_shot','events','latency','on_policy_events']:
  for path in sorted((BASE/'live'/protocol).glob('*.json')):
   g=read(path)
   if g.get('status')=='NOT_SUPPORTED':unsupported.append(dict(protocol=protocol,**g));continue
   assert g['complete'];p=g['parent'];spec=g['system'];audit=g.get('initial_audit',{});status=g['robust_status'];decisions=0;switches=0;fallbacks=0;triggers=collections.Counter();world_rows=[]
   for r in g['records']:
    ds=read(Path(r['run'])/'decisions.json');answers=read(Path(r['run'])/'selector_responses.json');decisions+=len(ds);switches+=sum(a['choice']!=b['choice'] for a,b in zip(ds,ds[1:]));fallbacks+=sum(a['result']['action']=='DEFER_TO_FALLBACK' for a in answers);triggers.update(d['event'] for d in ds)
    for d in ds:latencies.append(dict(parent=p['id'],system=spec['name'],protocol=protocol,world=r['world'],event=d['event'],frame=d['frame'],inference_wall_s=d['inference_wall_s'],injected_delay_ticks=d['delay_ticks'],activate_frame=d['activate_frame'],sensor_delay_ticks=d['input']['public']['sensor_delay_ticks'],command_delay_ticks=d['input']['public']['command_delay_ticks']))
    if r['status']=='REFUTED':
     measured='contact' if r['contact'] else 'constraint_violation' if r['first_violation'] else 'terminal_noncompletion'
     failures.append(dict(parent=p['id'],system=spec['name'],protocol=protocol,world=r['world'],attempt=r['attempt'],first_violation=r['first_violation'],contact=r['contact'],terminal_pass=r['terminal_pass'],terminal_modes=r['terminal_modes'],progress_m=r['progress_m'],measured_failure=measured,underlying_cause='UNKNOWN',attribution_limit='The retained trajectory establishes the measured failure. It does not alone separate forecast, recovery readout, selection, imitation, information or event-switch causes.',last_decision={k:v for k,v in ds[-1].items() if k!='input'} if ds else None))
    public=read(Path(r['run'])/'request.json')['definition']['public']
    world_rows.append(dict(world=r['world'],attempt=r['attempt'],status=r['status'],valid=r['valid'],contact=r['contact'],progress_m=r['progress_m'],terminal_modes=r['terminal_modes'],maximum_planar_acceleration_mps2=public['operating_acceleration_mps2']-r['minimum']['operating'],maneuver_departure_time_s=r['events'].get('left_original_lane'),full_body_exit_event_s=r['events'].get('full_body_exit'),operating_reserve_failed=r['minimum']['operating']<0,physical_authority_failed=r['minimum']['authority']<0,clearance_reserve_failed=r['minimum']['clearance']<0,road_reserve_failed=r['minimum']['road']<0))
   records.append(dict(parent=p['id'],root_id=p['root_id'],family=p['family'],variant=p['variant'],regime=p['regime'],system=spec['name'],protocol=protocol,delay_ticks=g.get('delay_ticks',0),outcome=status,initial_match=audit.get('match',False),worlds=world_rows,decisions=decisions,switches=switches,fallbacks=fallbacks,triggers=dict(triggers),progress_m=min(r['progress_m'] for r in g['records'])))
 grouped=collections.defaultdict(list)
 for r in records:grouped[(r['protocol'],r['system'],r['delay_ticks'])].append(r)
 table=[]
 for key,xs in sorted(grouped.items()):
  c=collections.Counter(x['outcome'] for x in xs);table.append(dict(protocol=key[0],system=key[1],delay_ticks=key[2],parents=len(xs),supported=c['SUPPORTED'],refuted=c['REFUTED'],unresolved=c['UNRESOLVED'],mean_progress_m=float(np.mean([x['progress_m'] for x in xs])),decisions=sum(x['decisions'] for x in xs),switches=sum(x['switches'] for x in xs),fallbacks=sum(x['fallbacks'] for x in xs)))
 write(BASE/'evaluation/live_outcomes.json',dict(rows=records,unsupported=unsupported,metrics=table));write(BASE/'evaluation/latency_observations.json',dict(rows=latencies,scope='Wall-clock inference while synchronous CARLA is paused. Injected 0/4/10 ticks mean 0/0.2/0.5 simulation seconds of previous controls, in addition to the specified sensor and command queues. Neither is a production real-time claim.'));write(BASE/'evaluation/live_failures.json',failures)

def fit_audit():
 receipts={p.parent.name:read(p) for p in (BASE/'models').glob('*/complete.json')};pairs=[]
 for seed in [0,1,2]:
  for a,b in [('D6','C6'),('K-D6','K-C6'),('W6','W6-R'),('W6-R','W6-R_head_only')]:
   an=a+'_seed%d'%seed;bn=b+'_seed%d'%seed;ac={r['step']:r for r in read(BASE/'models'/an/'curve.json')};bc={r['step']:r for r in read(BASE/'models'/bn/'curve.json')};steps=sorted(set(ac)&set(bc));pairs.append(dict(a=an,b=bn,initial_weights_equal=receipts[an]['initial_weights_sha256']==receipts[bn]['initial_weights_sha256'],shared_checkpoints=steps,recovery_samples_equal=all(ac[s]['sample_stream_sha256']==bc[s]['sample_stream_sha256'] for s in steps),dynamics_samples_equal=all(ac[s]['dynamics_stream_sha256']==bc[s]['dynamics_stream_sha256'] for s in steps)))
 assert all(p['initial_weights_equal'] and p['recovery_samples_equal'] and p['dynamics_samples_equal'] for p in pairs)
 students={p.parent.name:read(p) for p in (BASE/'students').glob('*/complete.json')};write(BASE/'evaluation/fit_audit.json',dict(critic_receipts=receipts,student_receipts=students,matched_pairs=pairs,primary_fit_count=sum(not ('current' in k or 'head_only' in k or 'seed99' in k) for k in receipts),note='Development seed99 fits are historical prototypes and excluded from final scientific comparisons. Early stopping can change total updates; matching holds through every common checkpoint.'))

def operating_points():
 from .learning import rank
 items={x['id']:x for x in load_items(('TEST',),include_transfer=True)};predictions=read(BASE/'evaluation/predictions.json');cal=read(BASE/'calibration.json');groups=collections.defaultdict(list)
 for p in predictions:
  x=items[p['id']]
  for target in ['0.9','0.95']:
   chosen=rank(p['score'],p['progress'],cal[p['system']][target]['chosen']['threshold']);groups[p['system'],target,x['parent']['panel']].append('NO_SELECTION' if chosen is None else x['statuses'][chosen])
 table=[]
 for key,statuses in sorted(groups.items()):
  c=collections.Counter(statuses);selected=len(statuses)-c['NO_SELECTION'];resolved=c['SUPPORTED']+c['REFUTED'];table.append(dict(system=key[0],calibration_target=key[1],panel=key[2],applicable_queries=len(statuses),selected=selected,supported=c['SUPPORTED'],refuted=c['REFUTED'],unresolved=c['UNRESOLVED'],coverage=selected/len(statuses),verified_fraction_of_selected=c['SUPPORTED']/selected if selected else None,precision_on_resolved_selected=c['SUPPORTED']/resolved if resolved else None,threshold=cal[key[0]][key[1]]['chosen']['threshold']))
 write(BASE/'evaluation/test_operating_points.json',dict(rows=table,scope='Thresholds chosen on calibration only. Fractions are empirical finite-world support; no selected action means undefined precision. Scores are not joint safety probabilities.'))

def world_export_signature():
 h=hashlib.sha256(inspect.getsource(world_export).encode());h.update(sha('research_selection.engine/evidence_v2.py').encode())
 for path in sorted((BASE/'matrices').glob('*.json')):
  h.update(sha(path).encode())
  for r in read(path)['records']:
   for name in ['trace.jsonl.gz','request.json','semantic_measured.json','semantic_construction.json']:h.update(sha(Path(r['run'])/name).encode())
 return h.hexdigest()

def world_export_cached():
 receipt=BASE/'evaluation/world_export_verification.json';signature=world_export_signature();names=['world_outcomes.jsonl','physical_audit.json','variant_semantics.json']
 if receipt.exists():
  saved=read(receipt)
  if saved['input_sha256']==signature and all((BASE/'evaluation'/n).exists() and sha(BASE/'evaluation'/n)==saved['outputs'][n] for n in names):print('REUSED VERIFIED IMMUTABLE WORLD EXPORT',flush=True);return
 world_export();write(receipt,dict(input_sha256=signature,outputs={n:sha(BASE/'evaluation'/n) for n in names},time=time.time()))

def main():
 assert (BASE/'experiments_completed.json').exists();world_export_cached();history_audit();live_audit();fit_audit();operating_points();write(BASE/'evaluation/audits_complete.json',dict(time=time.time(),complete=True))
if __name__=='__main__':main()
