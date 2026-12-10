"""Reproducible contract diagnostics and deliberately broken monitor mutations."""
import json,gzip,copy,math
import numpy as np
from .common import open_trace,ROOT,BASE,G,write,digest
from .semantics import checks
from .envelope import permitted,components

def load(tag):
 p=BASE/'runs'/tag;return p,json.loads((p/'initial.json').read_text()),[json.loads(l) for l in open_trace(str(p/'trace.jsonl.gz'),'rt')]
def run():
 p,initial,rows=load('world_q10_1');execution=json.loads((p/'execution.json').read_text());base=checks(rows,initial,execution['query'],.2);mutations={}
 # Minimal copied records avoid changing source evidence. Each mutant is checked
 # against the same independent semantic/clock predicates as real episodes.
 for name,actor,field,value,check in [
  ('remove_left_intrusion','cutout_lead','d_m',0.,'lead_intrudes_left'),
  ('remove_right_braking','right_lead_suv','speed_mps',28.,'right_suv_brakes'),
  ('remove_left_slowing','left_queue_sedan','speed_mps',25.,'left_stream_slows')]:
  mutant=copy.deepcopy(rows)
  for r in mutant:r['actors'][actor][field]=value
  mutations[name]=not checks(mutant,initial,execution['query'],.2)[check]
 mutant=copy.deepcopy(rows)
 for r in mutant:
  if execution['query']<=r['pre_time_s']<execution['query']+.2:r['applied']['ego']['brake']=r['pre_time_s']
 mutations['break_held_command']=not checks(mutant,initial,execution['query'],.2)['held_actual_query_command']
 mutant=copy.deepcopy(rows);mutant[3]['post_frame']+=1;mutations['break_frame_alignment']=not checks(mutant,initial,execution['query'],.2)['clock_aligned']
 mutant=copy.deepcopy(rows)
 for r in mutant:del r['actors']['revealed_slow_sedan']
 missing_initial=copy.deepcopy(initial);del missing_initial['actors']['revealed_slow_sedan']
 mutations['remove_hidden_sedan']=not checks(mutant,missing_initial,execution['query'],.2)['all_actors']
 mutations['combined_cap']=not permitted(-.8*G,.8*G);mutations['propulsion_cap']=not permitted(.6*G,0.)
 assert all(base.values()) and all(mutations.values())
 calibration=[]
 for q in sorted(list((BASE/'runs').glob('q0[789]*'))+list((BASE/'runs').glob('steady_mapped_turn_*'))+list((BASE/'runs').glob('steer_authority_*'))):
  if not any(q.glob('trace.jsonl.*')):continue
  rr=[json.loads(l) for l in open_trace(str(q/'trace.jsonl.gz'),'rt')];a=np.array([r['actors']['ego']['road_acceleration'][:2] for r in rr]);fd=np.array([r['actors']['ego']['fd_road_acceleration'][:2] for r in rr]);angles=np.array([np.mean(r['actors']['ego'].get('physical_front_wheel_angles_deg') or [0.]) for r in rr])*math.pi/180.;dt=rr[0]['post_time_s'];calibration.append(dict(id=q.name,dt=dt,min_ax=float(a[:,0].min()),max_ax=float(a[:,0].max()),max_norm=float(np.linalg.norm(a,axis=1).max()),fd_error=float(abs(a-fd).max()),wheel_angle_abs_rad=float(abs(angles).max()),wheel_rate_abs_radps=float(abs(np.diff(angles)/dt).max()),contacts=len(json.loads((q/'contacts.json').read_text()))))
 common=[]
 for other in [0,2]:
  _,ii,rr=load('world_q10_%d'%other);position=0.;velocity=0.;command=0.
  for a,b in zip(rows[:200],rr[:200]):
   for n in a['actors']:
    position=max(position,float(max(abs(np.array(a['actors'][n]['position'])-b['actors'][n]['position']))));velocity=max(velocity,float(max(abs(np.array(a['actors'][n]['velocity'])-b['actors'][n]['velocity']))))
   command=max(command,max(abs(a['applied']['ego'][k]-b['applied']['ego'][k]) for k in ['throttle','brake','steer']))
  common.append(dict(world=other,prebranch_position_error_m=position,prebranch_velocity_error_mps=velocity,prebranch_control_error=command,pass_=position<=.005 and velocity<=.005 and command<=1e-6))
 # Public observations expose neither roles nor scripted future fields.
 forbidden={'role','world_id','template_id','speed_kmh','lane_change','label','outcome','scenario'}
 def keys(x):
  if isinstance(x,dict):return set(x)|set().union(*(keys(v) for v in x.values()))
  if isinstance(x,list):return set().union(*(keys(v) for v in x)) if x else set()
  return set()
 leak=any(forbidden & keys(r['observation']) for r in rows if r['observation'])
 capacity=max(len(r['observation'].get('memory',[])) for r in rows if r['observation']);assert not leak
 # Rotation invariance and bank/grade tangent orthogonality.
 transforms=[]
 for yaw in [0.,.7,2.1]:
  f=np.array([math.cos(yaw),math.sin(yaw),.05]);f/=np.linalg.norm(f);n=np.array([-.05*math.cos(yaw),-.05*math.sin(yaw),1.]);n/=np.linalg.norm(n);transforms.append(np.allclose(components(3*f,f,n),[3,0,0],atol=1e-10))
 out=dict(semantic_checks=base,mutation_sensitivity=mutations,calibration=calibration,common_history=common,public_input_leak=leak,observed_memory_max=capacity,capacity_limit='No object truncation; learned encoder capacity 11',rotation_grade_checks=[bool(x) for x in transforms],raw_peaks_retained=True,passed=all(mutations.values()) and all(x['pass_'] for x in common) and not leak)
 write(BASE/'qualification_audit.json',out);print('AUDIT',out['passed'],len(calibration),'calibration runs',flush=True)
if __name__=='__main__':run()
