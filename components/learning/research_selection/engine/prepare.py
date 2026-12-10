"""Incremental evidence encoding while acquisition proceeds; no test metrics emitted."""
import time,pickle,copy
from .common import BASE,read,write,sha
from .dataset import prepare_group,dynamics_examples

def once():
 m=read(BASE/'acquisition_manifest.json');out=BASE/'learning_data';out.mkdir(exist_ok=True);dyn=BASE/'dynamics_data';dyn.mkdir(exist_ok=True);count=0
 for p in m['parents']+m['transfer']:
  path=out/(p['id']+'.pkl');gp=BASE/'matrices'/(p['id']+'.json')
  if path.exists() or not gp.exists():continue
  group=read(gp)
  if not group.get('complete'):continue
  item=prepare_group(group);tmp=path.with_suffix('.tmp')
  with tmp.open('wb') as f:pickle.dump(item,f,protocol=4)
  tmp.replace(path);count+=1
  if p['split'] in ['TRAIN','VALIDATION'] and p['regime']=='K' and p['panel'] in ['ordinary','boundary_challenge']:
   g=copy.copy(group);pi=int(sha(gp)[:6],16)%6;g['records']=[r for r in group['records'] if r['policy']==pi];examples=dynamics_examples(g)
   with (dyn/(p['id']+'.pkl')).open('wb') as f:pickle.dump(examples,f,protocol=4)
  print('ENCODED',p['id'],flush=True)
 return count
if __name__=='__main__':
 import sys,fcntl
 lock=(BASE/'encoding.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if '--watch' in sys.argv:
  while True:
   once();n=len(list((BASE/'learning_data').glob('*.pkl')))
   if n>=1200:break
   time.sleep(10)
 else:once()
