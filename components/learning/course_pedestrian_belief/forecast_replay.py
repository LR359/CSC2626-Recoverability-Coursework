"""Replay every distinct prospective request against its frozen checkpoint on CUDA."""
import time
import numpy as np
from .common import *

def main():
    import torch
    from .model import Predictor
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    freeze=read(BASE/'MODEL_FREEZE.json');models=[]
    for item in freeze['fits']:
        path=ROOT/item['checkpoint'];assert sha(path)==item['sha256']
        ck=torch.load(path,map_location='cuda',weights_only=False)
        model=Predictor(ck['arm'],ck['mean'],ck['scale']).cuda();model.load_state_dict(ck['state_dict']);model.eval();models.append((item,model))
    keys=set()
    for j in read(CONFIG/'confirmation_v1.json')['jobs']:
        for phase in ['cue','query']:keys.add(read(BASE/'B04/runs'/j['tag']/('forecast_'+phase+'.json'))['request_key'])
    records=[];started=time.time()
    for index,key in enumerate(sorted(keys)):
        r=read(SSD/'inference'/(key+'.json'));v=np.load(SSD/'inference'/(key+'.npz'));original=read(SSD/'inference'/(key+'.reply.json'))
        x=torch.tensor(v['x'][None],device='cuda');a=torch.tensor(v['action'][None],device='cuda');c=torch.tensor(v['context'][None],device='cuda');matches=[]
        with torch.no_grad():
            for item,model in models:
                if r['phase']=='cue':
                    pred=model.forecast(x,a,c,torch.tensor([r['cue_index']],device='cuda'),torch.tensor([r['steps']],device='cuda'),samples=64 if model.stochastic else 1,noise_seed=item['seed']+18000)
                    pred={k:q.cpu().tolist() for k,q in pred.items()}
                else:
                    h=model.encode(x,a,c)[:,-1]
                    if model.arm=='scalar':pred={'scalar_logit':model.scalar(torch.cat([h,c],-1)).flatten().cpu().tolist()}
                    else:
                        torch.manual_seed(item['seed']+19000);n=64 if model.stochastic else 1
                        hh=h.expand(n,-1);cc=c.expand(n,-1);z,_,_=model.latent(hh,x[:,-1].expand(n,-1))
                        pred={k:q[None].cpu().tolist() for k,q in model.head(hh,z,cc).items()}
                expected=next(o['prediction'] for o in original['outputs'] if o['arm']==item['arm'] and o['seed']==item['seed'])
                matches.append(dict(arm=item['arm'],seed=item['seed'],exact=pred==expected,
                    maximum_absolute_difference=max(float(np.max(np.abs(np.array(pred[k])-np.array(expected[k])))) for k in pred)))
        records.append(dict(key=key,phase=r['phase'],matches=matches,pass_all=all(v['exact'] for v in matches)))
        if index%20==0:print('Replayed',index+1,'/',len(keys),flush=True)
    out=dict(pass_all=all(r['pass_all'] for r in records),unique_requests=len(keys),model_request_replays=len(keys)*len(models),
        model_freeze_sha256=sha(BASE/'MODEL_FREEZE.json'),seconds=time.time()-started,records=records,
        scope='Exact nested-array equality for all saved recovery heads, latent samples and decoded public observations on the same RTX 5090/software environment; no trajectory rerun or cross-platform bitwise guarantee.')
    write(BASE/'FORECAST_REPLAY_VERIFICATION.json',out);print('Prospective forecast replay',out['pass_all'],out['model_request_replays'],flush=True)
    assert out['pass_all']

if __name__=='__main__':main()
