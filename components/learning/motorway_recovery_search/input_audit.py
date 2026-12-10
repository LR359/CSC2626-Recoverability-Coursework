"""Check that provenance and public track names cannot become neural features."""
import copy,json
import numpy as np
from .common import BASE,write
from .proposal import load,predict,features
from .search import history

def run():
 import torch
 torch.set_num_threads(2)
 source=json.loads((BASE/'learning/training_sources.json').read_text())['sources'][0]['input_run'];h=history(source);m=copy.deepcopy(h)
 m.update(source_run='unrelated_world_role_future_999',world_id='oracle_world',future_knots=[[99,0]],outcome='REFUTED')
 for p in m['packets']:
  for key in ['objects','memory']:
   for a in p[key]:a['track']=a['track']*31+777;a.update(role='DO_NOT_USE',future_speed=999.)
 a,b=features(h);c,d=features(m);assert np.array_equal(a,c) and np.array_equal(b,d)
 shuffled=copy.deepcopy(m)
 for p in shuffled['packets']:
  p['objects'].reverse();p['memory'].reverse()
 results=[]
 for seed in [0,1,2]:
  model=load(seed,'cpu');x=predict(model,h,'cpu');y=predict(model,shuffled,'cpu');error=max(float(np.max(np.abs(np.array(x[k])-y[k]))) for k in ['probabilities','means']);assert error<1e-5,error;results.append(dict(seed=seed,metadata_track_rename_and_permutation_max_output_error=error))
 write(BASE/'learning/input_isolation_audit.json',dict(passed=True,source_split='train',input_run=source,features_identical_under_unused_metadata_and_track_rename=True,object_permutation_results=results,scope='Provenance is stored beside histories for audit but is not encoded into neural tensors. Shared object pooling is permutation invariant within numerical precision. This is an implementation isolation check, not a test of visual perception.'))
 print('INPUT_ISOLATION',results,flush=True)

if __name__=='__main__':run()
