"""Replay the predictor's controller adapter on measured delivered observations."""
from pathlib import Path
from .common import BASE,read,write
from .features import context_from_run
from .forecast import initialize_policy
from .audit import rows
def check(record):
 context=context_from_run(record['run']);initial=read(Path(record['run'])/'initial.json');start=initial['frame'];pi=initialize_policy(context,record['policy']);trace=list(rows(record['run']));packets={t['frame']:t['observation'] for t in trace};pending=[dict(due=q['remaining_ticks'],control=q['control']) for q in context['queue']];applied=context['applied'];max_requested=0.;max_applied=0.;count=0
 for t in trace:
  if t['frame']<start:continue
  observation=packets[t['delivered_capture_frame']];u=pi.step(observation);k=t['frame']-start;pending.append(dict(due=k+context['public']['command_delay_ticks'],control=u));ready=[q for q in pending if q['due']<=k];pending=[q for q in pending if q['due']>k]
  if ready:applied=ready[-1]['control']
  max_requested=max(max_requested,max(abs(u[key]-t['requested'][key]) for key in ['throttle','brake','steer']));max_applied=max(max_applied,max(abs(applied[key]-t['applied'][key]) for key in ['throttle','brake','steer']));count+=1
 composition=None
 if start>40:
  g=read(BASE/'matrices'/(record['parent']+'.json'));reference=next(r for r in g['records'] if r['policy']==1 and r['world']==record['world']);qt=(start-40)*.05;prefix=[t for t in rows(reference['run']) if t['evidence'] and t['time_s']<qt];suffix=[t for t in trace if t['evidence'] and t['time_s']>=qt];whole=[t for t in trace if t['evidence']];errors={}
  for key in ['clearance','road','operating','authority']:
   combined=min(min(t['evidence']['margins'][key] for t in prefix),min(t['evidence']['margins'][key] for t in suffix));actual=min(t['evidence']['margins'][key] for t in whole);errors[key]=abs(combined-actual)
  composition=dict(reference_attempt=reference['attempt'],query_time_s=qt,absolute_component_errors=errors,passed=max(errors.values())<1e-5)
 return dict(attempt=record['attempt'],parent=record['parent'],policy=record['policy'],query_frame=start,frames=count,max_requested_error=max_requested,max_applied_error=max_applied,prefix_suffix_composition=composition,passed=max_requested<1e-6 and max_applied<1e-6 and (composition is None or composition['passed']))
def main():
 manifest=read(BASE/'acquisition_manifest.json');records=[]
 for family in ['SF01','SF02','SF03','SF04']:
  variant='D' if family=='SF03' else 'A';p=next(p for p in manifest['parents'] if p['family']==family and p['split']=='TRAIN' and p['variant']==variant);g=read(BASE/'matrices'/(p['id']+'.json'));records.extend(next(r for r in g['records'] if r['policy']==pi) for pi in [1,3])
  candidates=[]
  for path in sorted((BASE/'successors').glob('*.json')):
   d=read(path)
   if d['parent']['family']==family and d['parent']['split']=='TRAIN':candidates.extend(e for e in d['events'] if e.get('complete') and e['replay_audit']['match'])
  if candidates:records.extend(candidates[0]['records'][:2])
 checks=[check(r) for r in records];write(BASE/'runtime/controller_replay_audit.json',dict(checks=checks,passed=all(c['passed'] for c in checks),scope='The same predictor controller initializer and 20Hz state machine receive measured delivered observations. Actual pending actuator commands and query-relative clock are reproduced. This checks controller/queue semantics, not vehicle or actor prediction accuracy.'))
 assert all(c['passed'] for c in checks),checks
if __name__=='__main__':main()
