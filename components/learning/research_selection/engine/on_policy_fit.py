"""One TRAIN-only aggregation iteration and its equal-update optimization control."""
import torch
from .common import BASE,read,write,sha
from .dataset import load_items
from .successor_data import load as successors
from .on_policy import build
from .students import fit
from .models import ImitationPolicy
from .features import collate
from .evaluate import decision,summarize

def main():
 assert (BASE/'test_unlock.json').exists();extra,extra_targets=build();train=load_items(('TRAIN',))+successors(['TRAIN']);val=load_items(('VALIDATION',))+successors(['VALIDATION']);targets=read(BASE/'teachers/REFERENCE.json');vt=read(BASE/'teachers/REFERENCE_validation.json');initial=BASE/'students/REFERENCE_seed0/best.pt'
 updates=read(BASE/'evaluation_diagnostic_freeze.json')['on_policy_extra_updates'];names=['REFERENCE_AGGREGATED','REFERENCE_BC_EXTRA'];receipts=[]
 for name,items,labels in [(names[0],train+extra,dict(targets,**extra_targets)),(names[1],train,targets)]:receipts.append(fit(name,0,items,labels,val,vt,kind='on_policy',extra_steps=updates,initial=initial))
 test=load_items(('TEST',),include_transfer=True);rows=[];torch.set_num_threads(2)
 for name in names:
  model=ImitationPolicy();model.load_state_dict(torch.load(BASE/'students'/(name+'_seed0')/'final.pt',map_location='cpu',weights_only=False)['state_dict']);model.eval()
  with torch.no_grad():
   for start in range(0,len(test),16):
    xs=test[start:start+16];logits=model(collate([x['features'] for x in xs]))
    for x,values in zip(xs,logits):
     a=int(values.argmax());rows.append(decision(x,'student_'+name+'_seed0',None if a==6 else a,values.tolist()))
 write(BASE/'on_policy/evaluation.json',dict(rows=rows,metrics={n:summarize([r for r in rows if r['system']=='student_'+n+'_seed0']) for n in names},scope='Single-seed TRAIN-only aggregation diagnostic. Both conditions start at the same reference checkpoint and execute exactly 300 additional updates, using final checkpoints.'))
 plan=read(BASE/'live_plan.json');permitted=len(plan['systems'])+2<=28;specs=[dict(name='student_'+n+'_seed0',kind='student',checkpoint=str(BASE/'students'/(n+'_seed0')/'final.pt')) for n in names]
 write(BASE/'on_policy/live_plan.json',dict(eligible=permitted,reason='Prospective maximum 28 distinct deployed systems including versions.',systems=specs if permitted else [],parents=plan['event_parents'],total_distinct_systems=len(plan['systems'])+(2 if permitted else 0)))
 write(BASE/'on_policy/fitting_complete.json',dict(fits=receipts,initial_checkpoint_sha256=sha(initial),extra_updates_each=updates,live_eligible=permitted))
if __name__=='__main__':main()
