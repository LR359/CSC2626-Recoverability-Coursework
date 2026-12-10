"""Registered fitting and checkpoint freeze; callable per seed for CUDA parallelism."""
import argparse
import time
import numpy as np
import torch
from .common import *
from .learning import Data,fit,evaluate
from .model import ARMS

LEARNING_FILES=('model.py','learning.py','encoding.py','dataset.py','train_main.py','online.py')

def register():
    cfg=read(CONFIG/'study_v1.json');data=Data('development')
    assert data.meta['summary']['completed']==720
    assert all(r['split'] in ('train','validation') for r in data.records)
    groups=sorted({r['group'] for r in data.records if r['split']=='train' and (any(
        m and abs(x-y)>1e-8 for m,x,y in zip(r['mask'],r['targets'],r['no_terminal_targets'])) or any(
        m and p['terminal_target_changed'] for m,p in zip(r['physical_mask'],r['physical'])))})
    arms=list(ARMS)+(['no_terminal'] if len(groups)>=2 else [])
    # Freeze the simple teacher's actual candidate list before fitting/confirmation.
    from .analysis import select
    training=[p for p in data.records if p['split']=='train' and p['horizon']=='later']
    alternatives=[]
    for alt in (1,2):
        choices=[select(p,[0,alt]) for p in training]
        progress=[p['progress'][c] for p,c in zip(training,choices) if c is not None]
        alternatives.append(dict(action=OPTIONS[alt],supported=sum(c is not None for c in choices),
            mean_supported_progress=float(np.mean(progress)) if progress else -1e9))
    selected=sorted(alternatives,key=lambda p:(-p['supported'],-p['mean_supported_progress'],p['action']))[0]['action']
    scope={str((ROOT/'course_pedestrian_belief'/n).relative_to(ROOT)):sha(ROOT/'course_pedestrian_belief'/n) for n in LEARNING_FILES}
    immutable(BASE/'LEARNING_REGISTRATION.json',dict(protocol_sha256=sha(CONFIG/'study_v1.json'),
        data_sha256=sha(BASE/'development_data.npz'),metadata_sha256=sha(BASE/'development_data.json'),
        sources=scope,arms=arms,seeds=[17,29,43],settings=cfg['settings'],
        terminal_changed_training_groups=groups,terminal_identifiable=len(groups)>=2,
        fixed_shortlist=['immediate',selected],fixed_shortlist_training_scores=alternatives,
        mode_mixture=[.5,.5],checkpoint_selection='Fixed final update; validation diagnostics only'))
    print('Learning registered',len(arms)*3,'fits; terminal-sensitive TRAIN groups',groups)

def verify():
    r=read(BASE/'LEARNING_REGISTRATION.json')
    assert sha(CONFIG/'study_v1.json')==r['protocol_sha256']
    assert sha(BASE/'development_data.npz')==r['data_sha256']
    assert sha(BASE/'development_data.json')==r['metadata_sha256']
    for p,h in r['sources'].items():assert sha(ROOT/p)==h,p
    return r

def train(seed):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available();r=verify();data=Data('development')
    for arm in r['arms']:
        path=BASE/'models'/f'{arm}_{seed}'
        if (path/'receipt.json').exists():
            saved=read(path/'receipt.json')
            assert saved['registration_sha256']==sha(BASE/'LEARNING_REGISTRATION.json')
            assert saved['checkpoint_sha256']==sha(path/'model.pt')
            continue
        path.mkdir(exist_ok=True,parents=True)
        assert not (path/'model.pt').exists(),'Unreceipted checkpoint requires explicit recovery'
        model,receipt=fit(data,arm,seed,r['settings']);state={k:v.detach().cpu() for k,v in model.state_dict().items()}
        checkpoint=dict(arm=arm,seed=seed,state_dict=state,mean=model.mean.cpu().numpy(),scale=model.scale.cpu().numpy(),registration_sha256=sha(BASE/'LEARNING_REGISTRATION.json'))
        torch.save(checkpoint,path/'model.pt')
        outputs=evaluate(model,data,data.records,seed+18000)
        write(path/'development_predictions.json',outputs)
        # Reloaded frozen state must reproduce all prospective development predictions.
        from .model import Predictor
        replay=Predictor(arm,checkpoint['mean'],checkpoint['scale']).cuda();replay.load_state_dict(state)
        reproduced=evaluate(replay,data,data.records,seed+18000)
        assert outputs==reproduced,'Checkpoint reload differs'
        receipt.update(checkpoint_sha256=sha(path/'model.pt'),registration_sha256=sha(BASE/'LEARNING_REGISTRATION.json'),
                       checkpoint_reload_exact=True,gpu=torch.cuda.get_device_name(),predictions=len(outputs))
        write(path/'receipt.json',receipt);print('FIT COMPLETE',arm,seed,flush=True)
        del model,replay;torch.cuda.empty_cache()

def freeze():
    r=verify();fits=[]
    for arm in r['arms']:
        for seed in r['seeds']:
            path=BASE/'models'/f'{arm}_{seed}';receipt=read(path/'receipt.json')
            assert receipt['registration_sha256']==sha(BASE/'LEARNING_REGISTRATION.json')
            assert receipt['updates']==r['settings']['updates']
            assert sha(path/'model.pt')==receipt['checkpoint_sha256']
            fits.append(dict(arm=arm,seed=seed,checkpoint=str((path/'model.pt').relative_to(ROOT)),sha256=receipt['checkpoint_sha256']))
    if (BASE/'MODEL_FREEZE.json').exists():
        old=read(BASE/'MODEL_FREEZE.json');assert old['fits']==fits
        assert old['learning_registration_sha256']==sha(BASE/'LEARNING_REGISTRATION.json')
        return old
    immutable(BASE/'MODEL_FREEZE.json',dict(fits=fits,learning_registration_sha256=sha(BASE/'LEARNING_REGISTRATION.json'),
        online_source_sha256=sha(ROOT/'course_pedestrian_belief/online.py'),frozen_time_unix=time.time()))
    print('FROZEN',len(fits),'models before any confirmation suffix')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--freeze',action='store_true');p.add_argument('--seed',type=int)
    a=p.parse_args()
    if a.register:register()
    elif a.freeze:freeze()
    else:train(a.seed)
