"""Public-input-only prospective requests; inference completes before physics advances."""
import copy
import hashlib
import time
import numpy as np
from .common import *
from .encoding import encode

def encode_request(rows,spec,phase):
    local=list(rows);last=copy.deepcopy(local[-1]);local[-1]=last
    # Mark the final available sample as the encoding endpoint only; never invent observations.
    for row in local[:-1]:
        assert not row['public_policy']['new_query']
    last['public_policy']['new_query']=True
    e=encode(local,spec,dict(contacts=[]))
    extra=np.array([[local[i]['actors']['ego']['s_m']/200.,float(local[i]['public_policy']['red_light_observed'])]
                    for i in e['indices']],np.float32)
    x=np.concatenate([e['obs'],extra],1).astype(np.float32)
    a=e['action'].astype(np.float32)
    c=np.array([spec['timing']['observation_delay_s']/3.,float(spec['belief']['prefix']=='pulse'),spec['belief']['query_offset_s']/3.],np.float32)
    cue=e['original_query_index']
    header=dict(phase=phase,cue_index=cue,query_index=len(x)-1,steps=round(spec['belief']['query_offset_s']/.1))
    return x,a,c,header

def submit(rows,spec,out,phase):
    x,a,c,header=encode_request(rows,spec,phase)
    key=hashlib.sha256(x.tobytes()+a.tobytes()+c.tobytes()+json.dumps(header,sort_keys=True).encode()).hexdigest()
    queue=SSD/'inference';queue.mkdir(exist_ok=True,parents=True)
    request=queue/f'{key}.json';reply=queue/f'{key}.reply.json'
    if not request.exists():
        lock=queue/f'{key}.lock'
        try:
            lock.mkdir();owner=True
        except FileExistsError:
            owner=False
        if owner:
            array=queue/f'{key}.npz';tmp=queue/f'{key}.{out.name}.tmp.npz'
            np.savez(tmp,x=x,action=a,context=c);tmp.replace(array)
            tmpj=queue/f'{key}.{out.name}.tmp.json';write(tmpj,dict(header,array=str(array),key=key,
                submitted_unix=time.time(),sample_time_s=rows[-1]['time_s'],pre_frame=rows[-1]['pre_frame']));tmpj.replace(request)
    deadline=time.time()+900
    while not reply.exists():
        if time.time()>deadline:raise TimeoutError('Prospective inference did not complete: '+key)
        time.sleep(.1)
    result=read(reply);assert 'error' not in result,result.get('error')
    immutable(out/f'forecast_{phase}.json',dict(request_key=key,array_sha256=sha(queue/f'{key}.npz'),
              inference=result,recorded_unix=time.time(),sample_time_s=rows[-1]['time_s'],pre_frame=rows[-1]['pre_frame'],
              scope='Saved before physics advances from this observation; no continuation outcome is available.'))

def serve():
    import torch
    from .model import Predictor
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    freeze=read(BASE/'MODEL_FREEZE.json');models=[]
    for item in freeze['fits']:
        path=ROOT/item['checkpoint'];assert sha(path)==item['sha256']
        ck=torch.load(path,map_location='cuda',weights_only=False)
        model=Predictor(ck['arm'],ck['mean'],ck['scale']).cuda();model.load_state_dict(ck['state_dict']);model.eval()
        models.append((item,model))
    queue=SSD/'inference';queue.mkdir(exist_ok=True,parents=True);write(queue/'READY.json',dict(models=len(models),freeze_sha256=sha(BASE/'MODEL_FREEZE.json')))
    while not (queue/'STOP').exists():
        pending=[p for p in queue.glob('*.json') if len(p.stem)==64 and not (queue/(p.stem+'.reply.json')).exists()]
        if not pending:time.sleep(.1);continue
        for path in sorted(pending):
            started=time.time();torch.cuda.reset_peak_memory_stats()
            r=read(path);v=np.load(r['array']);x=torch.tensor(v['x'][None],device='cuda');a=torch.tensor(v['action'][None],device='cuda');c=torch.tensor(v['context'][None],device='cuda')
            outputs=[]
            with torch.no_grad():
                for item,model in models:
                    torch.cuda.synchronize();model_started=time.perf_counter()
                    if r['phase']=='cue':
                        pred=model.forecast(x,a,c,torch.tensor([r['cue_index']],device='cuda'),torch.tensor([r['steps']],device='cuda'),samples=64 if model.stochastic else 1,noise_seed=item['seed']+18000)
                        pred={k:q.cpu().tolist() for k,q in pred.items()}
                    else:
                        h=model.encode(x,a,c)[:,-1]
                        if model.arm=='scalar':
                            pred={'scalar_logit':model.scalar(torch.cat([h,c],-1)).flatten().cpu().tolist()}
                        else:
                            torch.manual_seed(item['seed']+19000)
                            n=64 if model.stochastic else 1
                            hh=h.expand(n,-1);cc=c.expand(n,-1);z,_,_=model.latent(hh,x[:,-1].expand(n,-1))
                            pred={k:q[None].cpu().tolist() for k,q in model.head(hh,z,cc).items()}
                    torch.cuda.synchronize()
                    outputs.append(dict(arm=item['arm'],seed=item['seed'],prediction=pred,
                        inference_seconds=time.perf_counter()-model_started))
            tmp=queue/(path.stem+'.reply.tmp')
            write(tmp,dict(freeze_sha256=sha(BASE/'MODEL_FREEZE.json'),outputs=outputs,
                started_unix=started,ended_unix=time.time(),seconds=time.time()-started,
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()))
            tmp.replace(queue/(path.stem+'.reply.json'))

if __name__=='__main__':serve()
