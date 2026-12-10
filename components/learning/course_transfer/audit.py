"""Per-family exposure, behavioral intervention and interface availability audit."""
import numpy as np
from .common import *
from .protocol import jobs
from course_comparison.data import descriptor

def main():
 old=read(ROOT/'configs/course_comparison/frozen_v1.json');data=read(SOURCE/'dataset_v1.json');rows=[]
 for family,param,unit in [('B','brake_g','g'),('R','duration','seconds'),('BR','stage','seconds')]:
  base=next(p for p in old['policies'] if p['family']==family);new=next(p for p in read(CONFIG)['policies'] if p['family']==family and p['id']!=family)
  support=sorted({p['parameters'][param] for p in old['policies'] if p['family']==family})
  records=[r for r in data['records'] if r['split']=='train' and r['policy']==family]
  rows.append(dict(family=family,parameter=param,units=unit,training_values_within_family=support,withheld_value=new['parameters'][param],training_label_records=sum(r['resolved'] for r in records),training_trajectory_records=len(records),training_successor_records=sum(r['query']!='cue' for r in records),withheld_descriptor=descriptor(new).tolist(),withheld_recovery_label_exposure=any(np.allclose(r['descriptor'],descriptor(new)) for r in data['records'] if r['split']=='train'),withheld_trajectory_exposure=False,transfer_type='Unobserved parameter perturbation from a singleton within-family support; not interpolation',physical_logic={'B':'Requested ax=-brake_g*9.80665 above .1 m/s; coupled envelope may cap it','R':'Quintic target lateral trajectory uses duration; braking ends at max(1,duration+.3)','BR':'Stage delays lateral onset; current implementation does NOT extend braking duration with stage'}[family]))
 effects=[]
 for corridor in ['occupied','intermediate','open']:
  for row in rows:
   base=next(j for j in jobs('development') if j['tag']=='td00_'+corridor+'_cue_'+row['family']);new=next(j for j in jobs('development') if j['tag'].startswith('td00_'+corridor+'_cue_'+row['family']+'_'))
   p=BASE/'runs'/base['tag'];q=BASE/'runs'/new['tag']
   if not (q/'reference.json').exists():continue
   a=trace(p);b=trace(q);request=controls=0.
   for x,y in zip(a,b):
    def req(r):
     z=r['control_info']['ego'];return z.get('raw_request') or (z['queue'][-1]['request'] if z['queue'] else z['request'])
    request=max(request,*[abs(req(x)[k]-req(y)[k]) for k in ['ax','target_d']])
    controls=max(controls,*[abs(x['applied']['ego'][k]-y['applied']['ego'][k]) for k in ['throttle','brake','steer']])
   effects.append(dict(base=base['tag'],changed=new['tag'],request_max_difference=request,applied_control_max_difference=controls,effective=request>1e-6 and controls>1e-6,scope='Actual executions; history matching is separately required for causal comparisons'))
 fields=[('speed, lateral offset, lateral velocity, measured acceleration, yaw rate','model features'),('absolute route position and ego yaw','query-time public value; integrate predictions afterward'),('road position, heading, grade, curvature lookahead','known static map evaluated at propagated route position'),('oriented actor footprints and extents','not in 99 features; query-known extent memory plus explicit road-aligned reconstruction; unknown geometry flagged'),('elapsed policy time, cue memory, tracking integral, filtered acceleration, pending queue','replayed from permitted pre-query history then propagated'),('cruise speed and ego physics steering curve','known controller/vehicle configuration'),('future native vehicle response','not supplied; model dynamics are the approximation')]
 write(BASE/'INTERFACE_AUDIT.json',dict(training_support=rows,measured_effects=effects,controller_fields=[dict(field=k,availability=v) for k,v in fields],training_scope='Only the course_comparison checkpoint training run; older project controller experiments are not training exposure for these frozen weights.',sources=read(BASE/'FREEZE.json')['sources']))
 print('Audit',len(rows),len(effects))
if __name__=='__main__':main()
