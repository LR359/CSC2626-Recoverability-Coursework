"""History-conditioned successor groups and independent temporal supervision."""
import copy,pickle
import numpy as np
from .common import BASE,read,write
from .audit import compare_initial,rows
from .dataset import prepare_group
from .evidence_v2 import rescore

def build():
 out=BASE/'successor_learning';out.mkdir(exist_ok=True);temporal=[];count=0
 for path in sorted((BASE/'successors').glob('*.json')):
  data=read(path);p=data['parent'];clusters=[]
  for entry in data['events']:
   if not entry.get('complete') or not entry['replay_audit']['match']:continue
   placed=False
   for cluster in clusters:
    if compare_initial([cluster[0]['records'][0]['run'],entry['records'][0]['run']])['match']:cluster.append(entry);placed=True;break
   if not placed:clusters.append([entry])
  for number,entries in enumerate(clusters):
   pp=copy.deepcopy(p);pp['id']=p['id']+'_successor_%02d'%number;pp['worlds']=[e['world'] for e in entries];records=[r for e in entries for r in e['records']];qt=(entries[0]['event']['frame']-40)*.05;g=dict(parent=pp,records=records,valid=all(r['valid'] for r in records));item=prepare_group(g,query_time=qt,suffix=True)
   composite=[rescore(r) for r in records]
   item['composite_statuses']={str(r['policy'])+'_'+r['world']:r['status'] for r in composite}
   item['prefix_safe']=all(not any(t<qt for t in r['first_violation'].values()) for r in composite)
   item['query_time_s']=qt;item['matching_worlds']=pp['worlds'];item['reference_events']=[e['event'] for e in entries]
   with (out/(pp['id']+'.pkl')).open('wb') as f:pickle.dump(item,f,protocol=4)
   count+=1
   if p['split']=='TRAIN' and p['regime']=='K' and 0<qt<=4 and item['mask'].any():
    original=pickle.load(open(BASE/'learning_data'/(p['id']+'.pkl'),'rb'));prefix=read(BASE/'matrices'/(p['id']+'.json'));reference=next(r for r in prefix['records'] if r['policy']==1 and r['world']==entries[0]['world']);tr={t['frame']:t for t in rows(reference['run'])};steps=int(round(qt/.2));controls=np.zeros((6,20,3),np.float32)
    for k in range(steps):
     fs=range(41+4*k,45+4*k);controls[:,k]=[np.mean([tr[ff]['actual_previous_control'][key] for ff in fs]) for key in ['throttle','brake','steer']]
    temporal.append(dict(initial=original,successor=item,controls=controls,length=steps,source_parent=p['id'],scope='Recorded-prefix conditioned temporal training only; deployment never receives these future actions.'))
 with (out/'temporal.pkl').open('wb') as f:pickle.dump(temporal,f,protocol=4)
 write(out/'manifest.json',dict(queries=count,temporal_train_pairs=len(temporal),scope='Suffix recovery and original-prefix composite outcomes stored separately. Positives require every history-compatible replayed world. Distinguishable histories form separate queries.',test_outcomes_inspected=False))
 return count

def load(splits):
 xs=[]
 for p in sorted((BASE/'successor_learning').glob('*_successor_*.pkl')):
  # Use the filename's inherited split before opening query labels.
  if not any('_'+s.lower()+'_' in p.name for s in splits):continue
  with p.open('rb') as f:xs.append(pickle.load(f))
 return xs
if __name__=='__main__':build()
