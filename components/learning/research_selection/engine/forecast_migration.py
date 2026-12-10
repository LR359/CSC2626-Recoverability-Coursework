"""Preserve pre-training encodings and rebuild only causal forecast-derived fields."""
import time,pickle,fcntl,copy
import numpy as np
from .common import BASE,read,write,sha
from .features import context_from_run,encode
from .forecast import predict,VERSION
def main():
 lock=(BASE/'encoding.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 source=BASE/'learning_data_forecast_v1';destination=BASE/'learning_data'
 if not source.exists():destination.rename(source);destination.mkdir()
 count=0
 for path in sorted(source.glob('*.pkl')):
  target=destination/path.name
  if target.exists():continue
  x=pickle.load(open(path,'rb'));g=read(BASE/'matrices'/(x['id']+'.json'));context=context_from_run(g['records'][0]['run']);features=encode(context)
  assert all(np.array_equal(features[k],x['features'][k]) for k in features),'Observed learning features must remain unchanged'
  x['context']=context;future=[];controls=[]
  for i in range(6):
   f,tr=predict(context,i);future.append(encode(f));controls.append([[t['control'][k] for k in ['throttle','brake','steer']] for t in tr])
  x['forecasts']=future;x['forecast_controls']=np.array(controls,np.float32);x['forecast_version']=VERSION
  temp=target.with_suffix('.tmp')
  with temp.open('wb') as f:pickle.dump(x,f,protocol=4)
  temp.replace(target);count+=1
  if count%25==0:print('FORECAST MIGRATED',count,flush=True)
 write(BASE/'forecast_adapter_freeze.json',dict(time=time.time(),version=VERSION,source_hashes={name:sha('research_selection.engine/'+name+'.py') for name in ['forecast','features','live','dataset']},primary_started=False,test_unlocked=False,observed_features_unchanged=True,raw_evidence_unchanged=True,old_directory=str(source),scope='20Hz shared policy clock; original query time, known tracker state and pending actuator commands retained. Undelivered sensor packets estimated solely from last permitted state/velocity. Future visibility and queue-actor motion remain approximate.'))
 from .prepare import once
 while True:
  once()
  if len(list(destination.glob('*.pkl')))>=1200:break
  time.sleep(10)
 print('ALL 1200 FORECAST V2 ITEMS COMPLETE',flush=True)
if __name__=='__main__':main()
