"""Versioned learning amendment over unchanged Stage 2 physical assignments."""
import argparse
import copy
import datetime
import os
from pathlib import Path
import subprocess
import sys
from .common import ROOT, read, write, sha
from . import stage2_protocol as original

BASE=ROOT/'reports/course_successor_stage2_v2'
CONFIG=ROOT/'configs/course_successor_learning/stage2_v2.json'
FREEZE=BASE/'REGISTRATION.json'


def register():
    original.verify()
    assert not CONFIG.exists() and not FREEZE.exists(), 'Preserve registration'
    assert not list((original.BASE/'runs').glob('s2cf*/command_barrier.json')), 'Confirmation already exposed'
    audit=original.BASE/'PREFIX_VALIDITY_REVIEW.json';assert read(audit)['pass_']
    cuda=BASE/'CUDA_PREFIT_CHECK.json';assert read(cuda)['pass_'] and read(cuda)['optimizer_updates']==0
    assert read(cuda)['loss_source_sha256']==sha(ROOT/'course_successor_learning/learning_v2.py')
    for split in ['train','validation']:
        assert read(original.BASE/(split+'_QUALIFICATION.json'))['pass_']
        assert read(audit)['splits'][split]['data_sha256']==sha(original.BASE/(split+'_data.json'))
    cfg=copy.deepcopy(read(original.CONFIG))
    cfg.update(version=2,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        amendment='Imagined-margin and imagined-profile losses include only positive-horizon profiles/pairs. Physical assignments and all-query checkpoint selection population unchanged.',
        parent_physical_protocol_sha256=sha(original.CONFIG),
        old_fit_disposition='17 complete v1 fits and one partial retained without modification; all 21 v2 fits rerun. No confirmation collected or evaluated before this amendment.',
        dynamics_validity='Exact prefix-interval audit finds zero retained invalid transitions in 48 TRAIN and 16 validation profiles; unchanged arrays reused. No whole-episode discard for later violations.')
    cfg['learning']['selection']='Lowest validation macro-base-group actual-history resolved-label MAE over ALL query profiles, including zero horizon. Fixed cadence and earliest tie, same for all arms.'
    cfg['learning']['imagined_eligibility']='end > query; mean over resolved eligible entries/pairs only. Zero-horizon ordinary losses retained.'
    BASE.mkdir(exist_ok=True)
    for name in ['runs']+[s+'_'+suffix for s in ['train','validation'] for suffix in ['data.json','data.npz','controllers.pkl','QUALIFICATION.json']]:
        target=BASE/name
        assert not target.exists() and not target.is_symlink()
        target.symlink_to(original.BASE/name)
    write(CONFIG,cfg)
    sources=dict(read(original.FREEZE)['sources'])
    for name in ['course_successor_learning/learning_v2.py','course_successor_learning/campaign_v2.py',
                 'course_successor_learning/prefix_validity.py','course_successor_learning/analysis.py',
                 'tests/test_course_successor_learning_v2.py','tests/test_course_successor_analysis.py']:
        sources[name]=sha(ROOT/name)
    inputs={str((original.BASE/name).relative_to(ROOT)):sha(original.BASE/name)
            for name in ['PREFIX_VALIDITY_REVIEW.json','REVIEW_HOLD_20261117.json']+
            [s+'_'+suffix for s in ['train','validation'] for suffix in ['data.json','data.npz','controllers.pkl','QUALIFICATION.json']]}
    inputs[str(cuda.relative_to(ROOT))]=sha(cuda)
    write(FREEZE,dict(protocol_sha256=sha(CONFIG),sources=sources,data_inputs=inputs,
        parent_registration_sha256=sha(original.FREEZE),counts=read(original.FREEZE)['counts']))
    print('Registered learning v2; physical evidence reused unchanged.',flush=True)


def verify():
    original.verify();f=read(FREEZE);assert sha(CONFIG)==f['protocol_sha256']
    assert sha(original.FREEZE)==f['parent_registration_sha256']
    for name,value in dict(f['sources'],**f['data_inputs']).items():assert sha(ROOT/name)==value,name
    return f


def selected_freeze():
    verify();f=read(BASE/'SELECTED_CHECKPOINTS.json');assert f['protocol_sha256']==sha(CONFIG)
    cfg=read(CONFIG)['learning']
    expected={'models/%s_seed%d/model.pt'%(a,s) for a in cfg['arms'] for s in cfg['seeds']}
    assert set(f['checkpoints'])==expected
    for name,value in f['checkpoints'].items():assert sha(BASE/name)==value,name
    return f


def train():
    import torch
    from .dataset import Dataset
    from .learning_v2 import fit
    verify();cfg=read(CONFIG)['learning']
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available()
    training=Dataset(BASE,'train');validation=Dataset(BASE,'validation')
    if not (BASE/'DEVICE.json').exists():
        write(BASE/'DEVICE.json',dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),protocol_sha256=sha(CONFIG)))
    for seed in cfg['seeds']:
        for arm in cfg['arms']:
            path=BASE/'models'/('%s_seed%d'%(arm,seed))
            if (path/'results.json').exists():
                assert sha(path/'model.pt')==read(path/'results.json')['checkpoint_sha256'];continue
            fit(BASE,training,validation,arm,seed,cfg)
    checkpoints={str(p.relative_to(BASE)):sha(p) for p in (BASE/'models').glob('*/model.pt')}
    assert len(checkpoints)==21
    assert not (BASE/'SELECTED_CHECKPOINTS.json').exists()
    write(BASE/'SELECTED_CHECKPOINTS.json',dict(checkpoints=checkpoints,protocol_sha256=sha(CONFIG),
        train_sha256=sha(BASE/'train_data.json'),validation_sha256=sha(BASE/'validation_data.json'),confirmation_access=False))


def configure(worker):
    from .run import configure as configure_runtime
    rt=configure_runtime(worker);rt.LOGBASE=BASE/'runtime'/str(rt.PORT);return rt


def collect(args):
    from . import pilot_v2
    rt=configure(args.worker)
    if args.runtime=='stop':rt.stop();return
    selected_freeze()
    if args.runtime=='start':rt.start();return
    jobs=[j for j in read(original.CONFIG)['jobs'] if j['course_group']['split']=='confirmation']
    if args.one:
        import shutil
        assert shutil.disk_usage(BASE/'runs').free>read(CONFIG)['storage']['evidence_floor_gib']*1024**3
        pilot_v2.BASE=original.BASE;pilot_v2.CONFIG=original.CONFIG;pilot_v2.FREEZE=original.FREEZE
        pilot_v2.execute(next(j for j in jobs if j['tag']==args.one));return
    (BASE/'logs').mkdir(exist_ok=True)
    command=[str(ROOT/'.venv/bin/python'),'-u','-m','course_successor_learning.campaign_v2','--collect','--worker',str(args.worker)]
    try:
        for offset in range(0,len(jobs),6):
            if (offset//6)%2!=args.worker:continue
            batch=jobs[offset:offset+6]
            if all((BASE/'runs'/j['tag']/'command_barrier.json').exists() for j in batch):continue
            with (BASE/'logs'/('runtime_worker%d.log'%args.worker)).open('a') as log:
                for operation in ['stop','start']:
                    subprocess.run(command+['--runtime',operation],stdout=log,stderr=subprocess.STDOUT,check=True)
            for j in batch:
                if (BASE/'runs'/j['tag']/'command_barrier.json').exists():continue
                with (BASE/'logs'/(j['tag']+'.log')).open('a') as log:
                    subprocess.run(command+['--one',j['tag']],stdout=log,stderr=subprocess.STDOUT,check=True)
                print('COMPLETE confirmation',j['tag'],flush=True)
    finally:
        rt.stop()


def pack():
    # Reuse the unchanged, registered physical parser. Its metadata deliberately
    # identifies the original physical protocol, not the amended learning loss.
    from . import campaign
    selected_freeze();campaign.BASE=BASE;campaign.CONFIG=original.CONFIG
    campaign.verify=verify;campaign.selected_freeze=selected_freeze
    campaign.pack('confirmation')


def evaluate():
    from . import campaign
    selected_freeze();campaign.BASE=BASE;campaign.CONFIG=original.CONFIG
    campaign.verify=verify;campaign.selected_freeze=selected_freeze
    campaign.evaluate_confirmation()


def pipeline():
    (BASE/'logs').mkdir(exist_ok=True)
    def run(label,args):
        print(label,flush=True)
        with (BASE/'logs'/(label+'.log')).open('a') as log:
            subprocess.run([str(ROOT/'.venv-m07/bin/python'),'-u','-m','course_successor_learning.campaign_v2']+args,stdout=log,stderr=subprocess.STDOUT,check=True)
    run('learning',['--train'])
    print('COLLECT confirmation',flush=True);handles=[];processes=[]
    try:
        for worker in [0,1]:
            log=(BASE/'logs'/('confirmation_worker%d.log'%worker)).open('a');handles.append(log)
            processes.append(subprocess.Popen([str(ROOT/'.venv/bin/python'),'-u','-m','course_successor_learning.campaign_v2','--collect','--worker',str(worker)],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT))
        codes=[p.wait() for p in processes];assert all(c==0 for c in codes),codes
    finally:
        for f in handles:f.close()
    run('confirmation_pack',['--pack']);run('confirmation_evaluation',['--evaluate'])
    from .prefix_validity import audit
    write(BASE/'CONFIRMATION_PREFIX_VALIDITY.json',audit(BASE,['confirmation']))
    from .analysis import build
    result=build(BASE,ROOT,CONFIG)
    assert not (BASE/'CONFIRMATION_ANALYSIS.json').exists();write(BASE/'CONFIRMATION_ANALYSIS.json',result)
    print('COMPLETE Stage 2 v2 matrix. Teacher/student execution remains separate.',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--train',action='store_true')
    p.add_argument('--collect',action='store_true');p.add_argument('--pack',action='store_true');p.add_argument('--evaluate',action='store_true')
    p.add_argument('--pipeline',action='store_true');p.add_argument('--worker',type=int,choices=[0,1],default=0)
    p.add_argument('--runtime',choices=['start','stop']);p.add_argument('--one');args=p.parse_args()
    if args.register:register()
    elif args.train:train()
    elif args.collect:collect(args)
    elif args.pack:pack()
    elif args.evaluate:evaluate()
    elif args.pipeline:pipeline()
    else:verify()


if __name__=='__main__':
    main();sys.stdout.flush();sys.stderr.flush();os._exit(0)
