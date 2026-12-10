"""Wait for complete evidence, release unneeded servers, then fit without test access."""
import time,subprocess,sys,pickle
from .common import BASE,read,write,sha
def main():
 while not (BASE/'post_acquisition_completed.json').exists():time.sleep(10)
 assert not read(BASE/'post_acquisition_completed.json')['failures']
 while len(list((BASE/'learning_data').glob('*.pkl')))<1200:time.sleep(10)
 assert len(list((BASE/'successors').glob('*.json')))==120
 for p in (BASE/'successors').glob('*.json'):assert read(p)['complete']
 for worker in [0,1,2,3]:
  with (BASE/'runtime'/('release_transfer_worker%d.log'%worker)).open('a') as log:
   result=subprocess.run(['.venv/bin/python','-m','research_selection.engine.runtime','stop',str(worker)],stdout=log,stderr=subprocess.STDOUT);assert result.returncode==0
 from .successor_data import build
 build()
 from .features import candidate_token
 import numpy as np
 from .forecast import VERSION
 for path in (BASE/'learning_data').glob('*.pkl'):
  x=pickle.load(open(path,'rb'));assert x['schema']=='final-continuation-v3';assert x['forecast_version']==VERSION;assert np.allclose(x['features']['candidates'],np.array([candidate_token(c,x['context']['public']) for c in x['context']['candidates']]))
 write(BASE/'training_readiness.json',dict(time=time.time(),main_parents=960,transfer_parents=240,successor_roots=120,feature_file=sha('research_selection.engine/features.py'),label_file=sha('research_selection.engine/evidence_v2.py'),design=sha(BASE/'model_design_freeze_with_attribution.json'),additional_ablation=sha(BASE/'ablation_addendum_freeze.json'),test_unlocked=False))
 from .train_campaign import run
 run()
 print('PRIMARY TRAINING, CALIBRATION AND STUDENTS COMPLETE',flush=True)
if __name__=='__main__':main()
