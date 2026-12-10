"""Prospective settings; never modify a frozen protocol to obtain a contrast."""
import copy,datetime,subprocess
from .common import *
from course_comparison.data import descriptor

def jobs(stage):
 c=read(CONFIG);out=[]
 for g in c['groups']:
  if g['split']!=stage:continue
  for p in c['policies']:
   spec=copy.deepcopy(c['base_spec'])
   for a in spec['actors']:
    if a['role']=='right_rear_sedan':a['s_offset_m']+=g['right_rear_delta_m']
    if a['role']=='right_lead_suv':a['s_offset_m']+=g['right_lead_delta_m']
   j=dict(tag=g['id']+'_cue_'+p['id'],kind='COURSE_POLICY_TRANSFER',spec=spec,duration=28.,dt=.02,ego_speed_kmh=g['ego_speed_kmh'],capture=False,npc_actuator_v2=True,origin='cue',observation_delay=0.,command_delay=.65,traffic_parameters=dict(right_brake_phase_s=g['right_brake_phase_s']),policy=p,course_group=dict(id=g['base_group'],context=g['id'],split=stage),course_query='cue')
   out.append(j)
   if (g['id'],p['id']) in [('td00_open','R'),('td00_open','R_duration22'),('td00_occupied','BR'),('td00_occupied','BR_stage07')]:
    for h in c['imagination_horizons_s']:
     child=copy.deepcopy(j);child['tag']=g['id']+'_after'+str(h)+'_'+p['id'];child['course_query']='after'+str(h)
     cont=copy.deepcopy(p);cont['parameters']['relative_lateral_start']=True
     child.update(continuation_policy=cont,successor_event='query_elapsed',successor_after_s=h);out.append(child)
 return out

def main():
 assert not CONFIG.exists(),'Protocol already exists'
 old=read(ROOT/'configs/course_comparison/frozen_v1.json')
 policies=copy.deepcopy(old['policies'])
 for original,name,key,value in [('B','B_brake07','brake_g',.7),('R','R_duration22','duration',2.2),('BR','BR_stage07','stage',.7)]:
  p=copy.deepcopy(next(p for p in policies if p['id']==original));p['id']=name;p['parameters'][key]=value;policies.append(p)
 groups=[]
 for name,split,v,phase in [('td00','development',99.,-.1),('tf00','confirmation',99.3,-.08),('tf01','confirmation',99.8,.08),('tf02','confirmation',100.4,-.02),('tf03','confirmation',100.9,.12)]:
  for corridor,rear,lead in [('occupied',0.,0.),('intermediate',-17.5,10.),('open',-35.,20.)]:
   groups.append(dict(id=name+'_'+corridor,base_group=name,split=split,ego_speed_kmh=v,right_brake_phase_s=phase,right_rear_delta_m=rear,right_lead_delta_m=lead,queries=['cue']))
 c=dict(version=1,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),policies=policies,groups=groups,base_spec=old['base_spec'],profile_match_tolerance=old['profile_match_tolerance'],imagination_horizons_s=[.5,1.,2.],seeds=[17,29,43],clip=[-2.,2.],acceptance_threshold=0.,regression=dict(method='standardized ridge with unpenalized intercept',alpha=1.,selection='fixed prospectively; TRAIN only; no new outcome fitting'),adapter=dict(request_tolerance=1e-9,control_tolerance=1e-9,decoder='v1: public query geometry memory; integrate ego yaw/s from predicted yaw-rate/speed; road from fixed map; known track extents retained; newly predicted unknown-size tracks cause unsupported-geometry flag; rectangular bodies use road-aligned orientation for future tracks',intermediate_feedback='0.1s neural prediction; 20ms controller uses constant-velocity public-state propagation within each action interval; no future recorded values',qualification='Exact request/queue/control replay required. Approximate predicted geometry is reported separately, never called native actuator physics.'),confirmation_rule='After development request and control replay pass, retain all 72 assigned confirmation outcomes. No weights, thresholds or parameter retuning.',scope='Single-valued within-family training support: unobserved parameter perturbation, not demonstrated interpolation or new composition. td00 reproduces c00 TRAIN settings. Four confirmation groups are new combinations within one template.',full_horizon_s=28.)
 write(CONFIG,c)
 models={str(p.relative_to(ROOT)):sha(p) for p in sorted((SOURCE/'models').glob('*/model.pt'))}
 frozen={str(p.relative_to(ROOT)):sha(p) for folder in ['base_scenes','motorway_recovery_search','course_comparison','course_dynamics_repair'] for p in (ROOT/folder).glob('*.py')}
 write(BASE/'FREEZE.json',dict(protocol_sha256=sha(CONFIG),models=models,sources=frozen,dataset_sha256=sha(SOURCE/'dataset_v1.npz'),development_jobs=len(jobs('development')),confirmation_jobs=len(jobs('confirmation')),created_utc=c['created_utc']))
 print('Frozen',len(jobs('development')),len(jobs('confirmation')))
if __name__=='__main__':main()
