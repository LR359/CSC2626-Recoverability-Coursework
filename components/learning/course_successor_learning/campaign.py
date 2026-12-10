"""Append-only main collection, matched fitting and frozen confirmation access."""
import argparse
import os
import shutil
import subprocess
import sys
from .common import ROOT, read, write, sha
from .stage2_protocol import BASE, CONFIG, FREEZE, verify


def selected_freeze():
    receipt=read(BASE/'SELECTED_CHECKPOINTS.json')
    assert receipt['protocol_sha256']==sha(CONFIG)
    for name,value in receipt['checkpoints'].items():assert sha(BASE/name)==value,name
    return receipt


def configure(worker):
    from . import pilot_v2
    pilot_v2.BASE=BASE;pilot_v2.CONFIG=CONFIG;pilot_v2.FREEZE=FREEZE
    return pilot_v2.configure(worker)


def collect(args):
    from . import pilot_v2
    rt=configure(args.worker)
    if args.runtime=='stop':rt.stop();return
    verify()
    if args.runtime=='start':rt.start();return
    if args.stage=='confirmation':selected_freeze()
    jobs=[j for j in read(CONFIG)['jobs'] if j['course_group']['split']==args.stage]
    if args.one:
        assert shutil.disk_usage(str(BASE/'runs')).free>read(CONFIG)['storage']['evidence_floor_gib']*1024**3
        pilot_v2.execute(next(j for j in jobs if j['tag']==args.one));return
    (BASE/'logs').mkdir(parents=True,exist_ok=True)
    command=[str(ROOT/'.venv/bin/python'),'-m','course_successor_learning.campaign',
        '--stage',args.stage,'--worker',str(args.worker)]
    try:
        for offset in range(0,len(jobs),6):
            if (offset//6)%2!=args.worker:continue
            batch=jobs[offset:offset+6]
            if all((BASE/'runs'/j['tag']/'command_barrier.json').exists() for j in batch):continue
            with (BASE/'logs'/('runtime_worker'+str(args.worker)+'.log')).open('a') as log:
                for operation in ['stop','start']:
                    subprocess.run(command+['--runtime',operation],stdout=log,stderr=subprocess.STDOUT,check=True)
            for job in batch:
                if (BASE/'runs'/job['tag']/'command_barrier.json').exists():continue
                with (BASE/'logs'/(job['tag']+'.log')).open('a') as log:
                    subprocess.run(command+['--one',job['tag']],stdout=log,stderr=subprocess.STDOUT,check=True)
                print('COMPLETE',args.stage,job['tag'],flush=True)
    finally:
        with (BASE/'logs'/('runtime_worker'+str(args.worker)+'.log')).open('a') as log:
            subprocess.run(command+['--runtime','stop'],stdout=log,stderr=subprocess.STDOUT,check=True)


def pack(stage):
    import numpy as np
    from .dataset import pack as build
    verify()
    if stage=='confirmation':selected_freeze()
    build(BASE,CONFIG,stage)
    meta=read(BASE/(stage+'_data.json'));records=meta['records'];cfg=read(CONFIG)
    maximum=max(max(float(np.linalg.norm(a['road_acceleration'])) for a in read(BASE/'runs'/r['tag']/'initial.json')['actors'].values()) for r in records)
    gates=dict(complete_queries=not meta['missing_queries'],all_episodes_complete=all(r['complete'] for r in records),
        physical_qualification=sum(r['physical_resolved'] for r in records)/len(records)>=cfg['gate']['min_physical_qualification'],
        matching=sum(r['alignment']['matched'] for r in records)/len(records)>=cfg['gate']['min_history_match'],
        initial_acceleration=maximum<=cfg['gate']['initial_acceleration_norm_max_mps2'])
    write(BASE/(stage+'_QUALIFICATION.json'),dict(gates=gates,pass_=all(gates.values()),
        assigned=len(records),resolved=meta['qualified'],maximum_initial_acceleration_norm=maximum,
        replayed_frames=sum(r['control_replay']['frames'] for r in records),dataset_sha256=sha(BASE/(stage+'_data.json'))))
    print(stage,gates,flush=True)


def train():
    import torch
    from .dataset import Dataset
    from .learning import fit
    verify();cfg=read(CONFIG)['learning']
    for split in ['train','validation']:assert read(BASE/(split+'_QUALIFICATION.json'))['pass_'],split
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available()
    training=Dataset(BASE,'train');validation=Dataset(BASE,'validation')
    write(BASE/'DEVICE.json',dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),protocol_sha256=sha(CONFIG)))
    for seed in cfg['seeds']:
        for arm in cfg['arms']:
            path=BASE/'models'/('%s_seed%d'%(arm,seed))
            if (path/'results.json').exists():
                assert sha(path/'model.pt')==read(path/'results.json')['checkpoint_sha256'];continue
            fit(BASE,training,validation,arm,seed,cfg)
    checkpoints={str(p.relative_to(BASE)):sha(p) for p in (BASE/'models').glob('*/model.pt')}
    assert len(checkpoints)==len(cfg['arms'])*len(cfg['seeds'])
    write(BASE/'SELECTED_CHECKPOINTS.json',dict(checkpoints=checkpoints,protocol_sha256=sha(CONFIG),
        train_sha256=sha(BASE/'train_data.json'),validation_sha256=sha(BASE/'validation_data.json'),confirmation_access=False))
    print('FROZEN',len(checkpoints),'selected checkpoints before confirmation',flush=True)


def evaluate_confirmation():
    import torch
    from course_dynamics_repair.model import WorldModel
    from .dataset import Dataset
    from .learning import evaluate,summary
    verify();selected_freeze()
    assert (BASE/'confirmation_QUALIFICATION.json').exists()
    # Even a failed confirmation qualification is reported; never delete it or
    # change checkpoints to obtain a more convenient confirmation population.
    data=Dataset(BASE,'confirmation');cfg=read(CONFIG)['learning']
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    for seed in cfg['seeds']:
        for arm in cfg['arms']:
            path=BASE/'models'/('%s_seed%d'%(arm,seed));output=path/'confirmation.json'
            assert not output.exists(), 'Preserve confirmation evaluations'
            model=WorldModel(99,8,cfg['hidden']).cuda()
            model.load_state_dict(torch.load(path/'model.pt',map_location='cuda',weights_only=False)['state_dict'])
            rows=evaluate(model,data,arm)
            modes=sorted({key for row in rows for key in row['predictions']})
            write(output,dict(profiles=rows,summary={mode:summary(rows,mode) for mode in modes},
                checkpoint_sha256=sha(path/'model.pt'),data_sha256=sha(BASE/'confirmation_data.json')))


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['train','validation','confirmation'],default='train')
    p.add_argument('--worker',type=int,choices=[0,1],default=0);p.add_argument('--one')
    p.add_argument('--runtime',choices=['start','stop']);p.add_argument('--pack',action='store_true')
    p.add_argument('--train',action='store_true');p.add_argument('--evaluate',action='store_true');args=p.parse_args()
    if args.pack:pack(args.stage)
    elif args.train:train()
    elif args.evaluate:evaluate_confirmation()
    else:collect(args)


if __name__=='__main__':
    main();sys.stdout.flush();sys.stderr.flush();os._exit(0)
