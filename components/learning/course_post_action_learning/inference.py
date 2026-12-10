"""Freeze predictions while CARLA is paused before any continuation outcome."""
import argparse,copy
import numpy as np
import torch
from .common import ROOT,BASE,CONFIG,read,write,sha
from .learning import load,predictions
from .data import student_history
from .students import probabilities
from course_post_action.interface import snapshot
from course_successor_learning.audit import history_view
from course_comparison.data import descriptor

def query_batch(payload,device='cuda'):
    job=payload['job'];rows=payload['rows'];q=payload['query'];cfg=read(CONFIG)
    view,qi=history_view(rows,q,q)
    horizon=1. if job['timing_condition']=='early' else (1.1 if job['mission17']['plan_index']==0 else 1.6)
    start=round(q/.02);end=round((q+horizon)/.02)
    indices=sorted(set(range(0,end+1,5))|{start,end});at=indices.index(start)
    intervals=[b-a for a,b in zip(indices[at:],indices[at+1:])]
    length=len(view['obs'])+len(intervals);obs=np.zeros((1,length,99),np.float32);obs[0,:len(view['obs'])]=view['obs']
    action=np.zeros((1,length-1,30),np.float32);action[0,:len(view['action'])]=view['action']
    ds=[];lookup={p['id']:p for p in cfg['library']}
    for a in cfg['actions']:
        p=copy.deepcopy(lookup[a]);p['parameters']['relative_lateral_start']=True;ds.append(descriptor(p,True).tolist())
    tensor=lambda x:torch.as_tensor(x,device=device)
    pi=job['mission17']['plan_index']
    return dict(obs=tensor(obs),action=tensor(action),query=tensor([qi]),end=tensor([length-1]),
        descriptors=tensor(np.asarray([ds],np.float32)),context=tensor(np.asarray([[float(pi==0),float(pi==1),horizon/2]],np.float32)),
        intervals=[intervals],snapshots=[snapshot(job,payload['physics'],rows,q)],packets=[rows[-1]['observation']],profiles=[{'id':job['mission17']['profile']}])

def freeze_input(path,stage):
    torch.set_num_threads(4);cfg=read(CONFIG);freeze=read(BASE/'CONFIRMATION_FREEZE.json')
    for name,digest in freeze['checkpoints'].items():assert sha(BASE/name)==digest,name
    payload=read(path);job=payload['job'];output=path.parent/(stage+'_predictions.json');assert not output.exists()
    if stage=='cue':
        b=query_batch(payload);result={}
        with torch.no_grad():
            for arm in cfg['learning']['arms']:
                for seed in cfg['learning']['seeds']:
                    model=load(arm,seed);pred=predictions(model,b,diagnostics=False)['forecast']
                    result['%s_seed%d'%(arm,seed)]={k:v[0].tolist() for k,v in pred.items()}
        write(output,dict(profile=job['mission17']['profile'],models=result,input_sha256=sha(path),before_suffix=True,checkpoint_freeze_sha256=sha(BASE/'CONFIRMATION_FREEZE.json')))
    else:
        xx=student_history(payload['rows'],payload['query'],payload['end'],job['mission17']['plan_index']);result={}
        for teacher in cfg['student']['teachers']:
            for seed in cfg['student']['seeds']:
                name='%s_seed%d'%(teacher,seed);result[name]=probabilities(BASE/'students'/name/'student_numpy.npz',xx).tolist()
        write(output,dict(profile=job['mission17']['profile'],students=result,input_sha256=sha(path),before_suffix=True,checkpoint_freeze_sha256=sha(BASE/'CONFIRMATION_FREEZE.json')))

if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--stage',choices=['cue','decision'],required=True);a=p.parse_args();freeze_input(a.input,a.stage)
