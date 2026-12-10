"""Frozen provenance and independent CPU prediction replay; raw replay is separate."""
import argparse
import numpy as np
import torch
from .common import *
from course_dynamics_repair.model import WorldModel


def cpu_replay(stages):
 torch.set_num_threads(2);worst=0.;count=0
 for stage in stages:
  d=read(BASE/(stage+'_PREDICTIONS.json'));arrays=np.load(str(BASE/(stage+'_data.npz')))
  for p in sorted((SOURCE/'models').glob('*/model.pt')):
   c=torch.load(p,map_location='cpu',weights_only=False);m=WorldModel(99,8,64);m.load_state_dict(c['state_dict']);m.eval();cache={}
   with torch.no_grad():
    for r in d['predictions']:
     if r['model']!=p.parent.name:continue
     key=(r['anchor'],r['anchor_index'])
     if key not in cache:
      tag,qi=key;cache[key]=m.encode(torch.tensor(arrays[tag+'_obs'][:qi+1][None]),torch.tensor(arrays[tag+'_action'][:qi][None]))[:,-1]
     v=float(m.margin(cache[key],torch.tensor([r['descriptor']])).item());worst=max(worst,abs(v-r['prediction']));count+=1
 assert worst<=1e-5,(worst,'Original export tolerance exceeded')
 return dict(predictions=count,maximum_absolute_error=worst,tolerance=1e-5)

def main():
 p=argparse.ArgumentParser();p.add_argument('--development-only',action='store_true');a=p.parse_args()
 stages=['development'] if a.development_only else ['development','confirmation']
 f=read(BASE/'FREEZE.json');assert sha(CONFIG)==f['protocol_sha256'];assert sha(SOURCE/'dataset_v1.npz')==f['dataset_sha256']
 for key in ['models','sources']:
  for name,digest in f[key].items():assert sha(ROOT/name)==digest,name
 c=read(BASE/'CONFIRMATION_FREEZE.json')
 amend=read(BASE/'NUMERICAL_AMENDMENT.json')['changed_source_sha256'] if (BASE/'NUMERICAL_AMENDMENT.json').exists() else {}
 if (BASE/'SAMPLING_AMENDMENT.json').exists():amend.update(read(BASE/'SAMPLING_AMENDMENT.json')['changed_source_sha256'])
 for name,digest in c['code'].items():assert sha(ROOT/name)==amend.get(name,digest),name
 r=cpu_replay(stages)
 for stage in stages:
  replay=read(BASE/('ADAPTER_'+stage.upper()+'.json'));assert replay['request_gate_pass'] and replay['control_gate_pass']
 meta=read(SOURCE/'dataset_v1.json');assert all(r['split']!='confirmation' for r in meta['records'])
 out=dict(status='PASS',source_and_model_freezes_valid=True,cpu_prediction_replay=r,stages=stages,scope='Original weights, training data and simulation sources unchanged; CPU replays common-history predictions. Physical/raw replays are separately recorded in ADAPTER receipts. Native road geometry is not re-simulated by this script.')
 write(BASE/('VERIFICATION_DEVELOPMENT.json' if a.development_only else 'VERIFICATION.json'),out);print(out)
if __name__=='__main__':main()
