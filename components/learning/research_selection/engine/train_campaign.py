"""All declared fits and validation-only teacher selection; test remains sealed."""
import pickle,json,time
from .common import BASE,read,write,sha,snapshot
from .dataset import load_items
from .successor_data import load as load_successors
from .learning import fit,ARMS,load_model,freeze_protocol
from .teachers import build as build_teachers,predictions,target
from .students import fit as fit_student
from .calibration import calibrate

def run():
 freeze_protocol();train=load_items(('TRAIN',))+load_successors(['TRAIN']);val=load_items(('VALIDATION',))+load_successors(['VALIDATION']);cal=load_items(('CALIBRATION',))+load_successors(['CALIBRATION']);dyn=[]
 for p in sorted((BASE/'dynamics_data').glob('*train*.pkl')):dyn+=pickle.load(open(p,'rb'))
 temporal=pickle.load(open(BASE/'successor_learning/temporal.pkl','rb'));write(BASE/'training_input_manifest.json',dict(train=[x['id'] for x in train],validation=[x['id'] for x in val],calibration=[x['id'] for x in cal],dynamics_runs=[x['run'] for x in dyn],temporal_parents=[x['source_parent'] for x in temporal],files={str(p):sha(p) for folder in ['learning_data','successor_learning','dynamics_data'] for p in (BASE/folder).glob('*.pkl') if any('_'+s+'_' in p.name for s in ['train','validation','calibration'])},test_opened=False))
 for arm in ARMS:
  for seed in [0,1,2]:fit(arm,seed,train,val,dynamics=dyn,temporal=temporal)
 for arm in ['D6','C6']:
  for seed in [0,1,2]:fit(arm,seed,train,val,current_only=True,kind='ablation')
 for seed in [0,1,2]:fit('W6-R',seed,train,val,dynamics=dyn,temporal=temporal,kind='ablation',temporal_head_only=True)
 calibration={}
 for arm in ARMS:
  for seed in [0,1,2]:
   name='%s_seed%d'%(arm,seed);model,_=load_model(BASE/'models'/name/'best.pt');items=[x for x in cal if not arm.startswith('W') or x['world_model_supported']];pr=predictions(model,items);calibration[name]={str(t):calibrate(items,pr,t) for t in [.9,.95]}
 for arm in ['D6','C6']:
  for seed in [0,1,2]:
   name='%s_current_seed%d'%(arm,seed);model,_=load_model(BASE/'models'/name/'best.pt');pr=predictions(model,cal,current_only=True);calibration[name]={str(t):calibrate(cal,pr,t) for t in [.9,.95]}
 for seed in [0,1,2]:
  name='W6-R_head_only_seed%d'%seed;model,_=load_model(BASE/'models'/name/'best.pt');xs=[x for x in cal if x['world_model_supported']];pr=predictions(model,xs);calibration[name]={str(t):calibrate(xs,pr,t) for t in [.9,.95]}
 write(BASE/'calibration.json',calibration);equivalence=build_teachers(train,val);validation_targets={}
 selection=read(BASE/'teacher_selection.json')
 for condition,canonical in equivalence.items():
  if canonical!=condition:continue
  if condition=='REFERENCE':vts={x['id']:target(x,list(range(6)),6) for x in val}
  else:
   direct=selection['selected_direct'];arm=direct['arm'] if condition=='DIRECT_CHECKED' else selection['matched_compositional'];model,_=load_model(BASE/'models'/('%s_seed%d'%(arm,direct['seed']))/'best.pt');pr=predictions(model,val);vts={x['id']:target(x,sorted(range(6),key=lambda i:-p['score'][i]),2) for x,p in zip(val,pr)}
  validation_targets[condition]=vts;write(BASE/'teachers'/(condition+'_validation.json'),vts);ts=read(BASE/'teachers'/(condition+'.json'))
  for seed in [0,1,2]:fit_student(condition,seed,train,ts,val,vts)
 write(BASE/'training_completed.json',dict(time=time.time(),primary_models=18,additional_ablation_models=9,student_conditions=equivalence,source_revision=snapshot('trained_pretest'),test_unlocked=False));live_plan(equivalence,calibration)

def live_plan(equivalence,calibration):
 m=read(BASE/'acquisition_manifest.json');systems=[]
 for arm in ARMS:
  for seed in [0,1,2]:
   name='%s_seed%d'%(arm,seed);systems.append(dict(name=name,kind='critic',checkpoint=str(BASE/'models'/name/'best.pt'),threshold=calibration[name]['0.9']['chosen']['threshold'],K_only=arm.startswith('W')))
 for cond in sorted(set(equivalence.values())):
  for seed in [0,1,2]:systems.append(dict(name='student_%s_seed%d'%(cond,seed),kind='student',checkpoint=str(BASE/'students'/('%s_seed%d'%(cond,seed))/'best.pt')))
 systems.append(dict(name='RULE_PHYSICS',kind='physical'));parents={p['id']:p for p in m['parents']};event_ids=[pid for pid in m['live'] if parents[pid]['variant'] in 'BDE'];event_ids=list(dict.fromkeys(event_ids))
 event_ids=[next(pid for pid in event_ids if parents[pid]['family']==family and parents[pid]['variant']==variant) for family in ['SF01','SF02','SF03','SF04'] for variant in 'BDE'];event_systems=[s for s in systems if s['name'] in ['K-D6_seed0','K-C6_seed0','W6_seed0','W6-R_seed0','RULE_PHYSICS'] or (s['kind']=='student' and s['name'].endswith('seed0'))]
 write(BASE/'live_plan.json',dict(parents=m['live'],systems=systems,event_parents=event_ids,event_systems=event_systems,delay_parents=[event_ids[0],event_ids[6],event_ids[9]],guard_protocol='LiveEvents: observed track-set or coverage changes (including re-occlusion), approach/commit/stabilization; one-second hysteresis, two evidence events maximum.',parent_selection='Frozen acquisition live parents; event strata B/D/E chosen before predictions, no outcome-based substitution.'))
if __name__=='__main__':run()
