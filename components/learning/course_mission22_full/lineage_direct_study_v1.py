"""Fresh repaired direct fits; original budgets and extension rule preserved."""
import argparse
import collections
from dataclasses import asdict
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from .common import ROOT, BULK, REPORT, dump, sha
from .lineage_repair_reader_v1 import RepairedProfileCache, PROFILES
from .lineage_direct_runtime_v1 import predict_profiles, validation_mae
OUT=BULK/'lineage_direct_archive_v1'
from .direct_archive_runtime import TrainStep
from .networks import ModelConfig, RecoveryNetwork
from .benchmark_networks import gpu_status

CONFIG=ROOT/'configs/mission22_full/direct_archive_v1.json'
REG=REPORT/'LINEAGE_DIRECT_ARCHIVE_REGISTRATION_V1.json'
CAMPAIGN=REPORT/'LINEAGE_DIRECT_ARCHIVE_CAMPAIGN_V1.json'


def dependencies():
    qualification=REPORT/'LINEAGE_DIRECT_FIT_QUALIFICATION_V1.json'
    q=json.loads(qualification.read_text())
    assert q['status']=='PASS_FOUR_REPAIRED_CUDA_FITS_AND_ISOLATED_CHECKPOINT_SELECTION'
    for path,digest in q['sources'].items():assert sha(path)==digest,path
    files=[CONFIG,qualification,PROFILES/'archive/RECEIPT.json',
           REPORT/'LINEAGE_SCHEDULES_V1.json',REPORT/'LINEAGE_SCHEDULE_VERIFICATION_V1.json',
           REPORT/'DIRECT_ARCHIVE_REGISTRATION_V1.json']
    deps=dict(q['sources'])
    for path in files:deps[str(path)]=sha(path)
    return deps


def register():
    if REG.exists():raise FileExistsError('Preserve registration')
    original=json.loads((REPORT/'DIRECT_ARCHIVE_REGISTRATION_V1.json').read_text())
    schedules=json.loads((REPORT/'LINEAGE_SCHEDULES_V1.json').read_text())
    verification=json.loads((REPORT/'LINEAGE_SCHEDULE_VERIFICATION_V1.json').read_text())
    assert verification['status']=='PASS_ALL_SAVED_REPAIRED_SCHEDULES'
    assert verification['registration_sha256']==sha(REPORT/'LINEAGE_SCHEDULES_V1.json')
    config=json.loads(CONFIG.read_text());assert config==original['config']
    registration={'status':'REGISTERED_BEFORE_REPAIRED_SUBSTANTIVE_DIRECT_FITS',
        'config':config,'configurations':original['configurations'],
        'created_unix':time.time(),'dependencies':dependencies(),
        'training_fixed_anchors':original['training_fixed_anchors'],
        'initial_profile_draws':original['initial_profile_draws'],
        'maximum_profile_draws':original['maximum_profile_draws'],
        'actual_repaired_training_fixed_anchors':schedules['protocols']['archive']['fixed_anchors'],
        'exposure_unit':'Historical 302222-anchor budget unit retained for exact original absolute draw counts; not a claim of current population size.',
        'extension':'Re-evaluate the unchanged paired validation rule on repaired fits. Original extension decision is not reused. All 20 share the resulting budget.',
        'initialization':'Fresh seeded weights only; no old archive checkpoint or optimizer state is allowed.',
        'qualification_scope':'Corrected native initial-query archive direct fitting and validation selection only. Other archive blocks remain held until separately qualified.',
        'evaluation_release':'Freeze all 20 selected checkpoints before retrospective evaluation. Repaired non-neural controls and evaluator still required; training completion alone earns zero scientific fit credit.',
        'prior_information':'Original retrospective results and tuning history are known. Repaired archive test is not new blind confirmation. No new hyperparameter trial is introduced.',
        'gpu':gpu_status(),'torch':torch.__version__,'cuda':torch.version.cuda}
    assert registration['maximum_profile_draws']==schedules['maximum_profile_draws']
    dump(REG,registration)
    print(json.dumps({k:registration[k] for k in ['status','initial_profile_draws','maximum_profile_draws']}),flush=True)


def verify():
    reg=json.loads(REG.read_text())
    assert reg['dependencies']==dependencies(),'Registered source/input changed'
    return reg


def learning_rate(draws,initial_draws,settings):
    fraction=draws/initial_draws
    warm=settings['warmup_fraction_initial_budget']
    if fraction<warm:return settings['lr']*max(fraction/warm,1e-3)
    phase=min(1.,max(0.,(fraction-warm)/(1-warm)))
    return settings['minimum_lr']+(settings['lr']-settings['minimum_lr'])*.5*(1+math.cos(math.pi*phase))


def extension_required(curves,arms,seeds):
    details={}
    for arm in arms:
        changes=[]
        for seed in seeds:
            curve=curves[f'{arm}_{seed}']
            before=min(x['validation_component_mae'] for x in curve if 25<=x['pass']<=27)
            after=min(x['validation_component_mae'] for x in curve if 28<=x['pass']<=30)
            changes.append((before-after)/max(abs(before),1e-12))
        details[arm]={'relative_changes':changes,'median':float(np.median(changes))}
    return any(v['median']>=.01 for v in details.values()),details


def draw_schedule(cache,seed,reg):
    folder=BULK/'lineage_schedules_v1'/f'seed_{seed}'
    receipt=json.loads((folder/'SCHEDULE.json').read_text())
    schedule=np.load(folder/'profiles.npy',mmap_mode='r',allow_pickle=False)
    assert sha(folder/'profiles.npy')==receipt['artifacts']['profiles.npy']
    assert len(schedule)==reg['maximum_profile_draws'] and cache.train[schedule].all()
    return schedule


def save_checkpoint(path,model,step,metadata):
    # Use an atomic replacement; retain selected best and resumable last, not every epoch.
    def cpu(value):
        if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
        if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
        if isinstance(value,list):return [cpu(v) for v in value]
        return value
    payload={'model':cpu(model.state_dict()),'optimizer':cpu(step.optimizer.state_dict()),**metadata}
    temporary=path.with_suffix('.writing');torch.save(payload,temporary);temporary.replace(path)


def train_fit(cache,reg,arm,seed,passes):
    config=reg['config'];folder=OUT/'fits'/f'{arm}_{seed}';folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/'FIT.json';last=folder/'last.pt';best=folder/'best.pt'
    if receipt.exists():
        previous=json.loads(receipt.read_text())
        assert previous['registration_sha256']==sha(REG)
        if previous['completed_passes']>=passes:return previous
    schedule=draw_schedule(cache,seed,reg)
    torch.manual_seed(seed);model=RecoveryNetwork(ModelConfig(**reg['configurations'][arm]['config'])).cuda().train()
    size=config['batch_size'];step=TrainStep(model,cache.training_batch(schedule[:size],arm))
    curve=[];draws=0;best_score=math.inf;best_pass=None;completed_pass=0
    if last.exists():
        checkpoint=torch.load(last,weights_only=False,map_location='cpu')
        assert checkpoint['registration_sha256']==sha(REG)
        step.restore(checkpoint);curve=checkpoint['curve'];draws=checkpoint['draws'];completed_pass=checkpoint['completed_passes']
        best_score=checkpoint['best_score'];best_pass=checkpoint['best_pass']
        # Best may have been saved after last in an interrupted attempt. Restore
        # its validation-selected metadata and retain the original file.
        if best.exists():
            selected=torch.load(best,weights_only=False,map_location='cpu')
            if selected['best_score']<best_score:best_score=selected['best_score'];best_pass=selected['best_pass']
            del selected
        del checkpoint
    start=time.monotonic();starting_draws=draws
    for number in range(completed_pass+1,passes+1):
        end=math.ceil(reg['training_fixed_anchors']*number/config['trajectory_anchor_to_profile_exposure_ratio'])
        while draws<end:
            stop=min(draws+size,end);n=stop-draws
            ids=np.asarray(schedule[draws:stop])
            if n<size:ids=np.pad(ids,(0,size-n),mode='edge')
            valid=torch.arange(size,device='cuda')<n
            lr=learning_rate(draws+1,reg['initial_profile_draws'],config['optimizer'])
            step.step(cache.training_batch(ids,arm),lr=lr,valid=valid)
            draws=stop
        torch.cuda.synchronize()
        if not torch.isfinite(step.loss).item() or not torch.isfinite(step.norm).item():
            dump(folder/'FAILED.json',{'reason':'Nonfinite optimization','pass':number,'draws':draws,'registration_sha256':sha(REG)})
            raise RuntimeError('Nonfinite optimization; preserved failure')
        score=validation_mae(model,cache,config)
        entry={'pass':number,'draws':draws,'validation_component_mae':score,'last_batch_loss':float(step.loss.detach()),
               'last_batch_unclipped_gradient_norm':float(step.norm.detach()),'learning_rate':lr,
               'elapsed_invocation_seconds':time.monotonic()-start,'gpu':gpu_status()}
        curve.append(entry)
        metadata={'registration_sha256':sha(REG),'config':asdict(model.config),'seed':seed,'arm':arm,
                  'completed_passes':number,'draws':draws,'curve':curve}
        if score<best_score:
            best_score=score;best_pass=number
            save_checkpoint(best,model,step,{**metadata,'best_score':best_score,'best_pass':best_pass})
        save_checkpoint(last,model,step,{**metadata,'best_score':best_score,'best_pass':best_pass})
        result={**metadata,'status':'TARGET_BUDGET_COMPLETE' if number>=passes else 'RUNNING',
                'best_score':best_score,'best_pass':best_pass,'best_sha256':sha(best),'last_sha256':sha(last),
                'schedule_sha256':sha(BULK/'lineage_schedules_v1'/f'seed_{seed}'/'profiles.npy'),
                'invocation_profiles_per_second':(draws-starting_draws)/(time.monotonic()-start),
                'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30}
        dump(receipt,result)
        print(json.dumps({'arm':arm,'seed':seed,**entry}),flush=True)
    del step,model;gc.collect();torch.cuda.empty_cache()
    return result


def run():
    torch.set_num_threads(4);torch.set_float32_matmul_precision('high');torch.backends.mha.set_fastpath_enabled(False)
    reg=verify();config=reg['config'];cache=RepairedProfileCache('archive',device='cuda')
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state={'status':'TRAINING','registration_sha256':sha(REG),'pid':os.getpid(),'started_unix':time.time(),'completed_initial':[]}
        curves={}
        for seed in config['seeds']:
            for arm in config['arms']:
                state['active']={'arm':arm,'seed':seed,'passes':30};dump(CAMPAIGN,state)
                result=train_fit(cache,reg,arm,seed,30);curves[f'{arm}_{seed}']=result['curve']
                state['completed_initial'].append(f'{arm}_{seed}');dump(CAMPAIGN,state)
        decision_path=OUT/'BUDGET_DECISION.json'
        extend,details=extension_required(curves,config['arms'],config['seeds'])
        decision={'extend_all_to_100':extend,'details':details,'registration_sha256':sha(REG),'test_opened':False}
        if decision_path.exists():assert json.loads(decision_path.read_text())==decision
        else:dump(decision_path,decision)
        state['budget_decision']=decision;state['completed_final']=[]
        target=100 if extend else 30
        final={}
        for seed in config['seeds']:
            for arm in config['arms']:
                state['active']={'arm':arm,'seed':seed,'passes':target};dump(CAMPAIGN,state)
                result=train_fit(cache,reg,arm,seed,target)
                key=f'{arm}_{seed}';final[key]={'best_sha256':result['best_sha256'],'best_pass':result['best_pass'],
                    'draws':result['draws'],'completed_passes':result['completed_passes'],'fit_receipt_sha256':sha(OUT/'fits'/key/'FIT.json')}
                state['completed_final'].append(key);dump(CAMPAIGN,state)
        freeze={'registration_sha256':sha(REG),'budget_decision_sha256':sha(decision_path),'models':final,'status':'FROZEN_BEFORE_TEST'}
        path=OUT/'CHECKPOINT_FREEZE.json'
        if path.exists():assert json.loads(path.read_text())==freeze
        else:dump(path,freeze)
        state.update(status='CHECKPOINTS_FROZEN_READY_FOR_EVALUATION',finished_unix=time.time());state.pop('active',None)
        dump(CAMPAIGN,state)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['register','run']);args=parser.parse_args()
    try:
        register() if args.phase=='register' else run()
    except BaseException as exc:
        if args.phase=='run':dump(OUT/'FAILED.json',{'error':repr(exc),'pid':os.getpid(),'registration_sha256':sha(REG)})
        raise
