"""Registered rerun of ALL 44 pilot assignments after command synchronization."""
import argparse
import copy
import datetime
import os
import subprocess
import sys
from .common import ROOT, read, write, sha, verify as verify_v1

BASE = ROOT / 'reports/course_successor_learning_v2'
CONFIG = ROOT / 'configs/course_successor_learning/pilot_v2.json'
FREEZE = BASE / 'PILOT_REGISTRATION.json'


def register():
    verify_v1()
    assert not CONFIG.exists() and not FREEZE.exists(), 'Preserve registration'
    original = ROOT / 'configs/course_successor_learning/pilot_v1.json'
    cfg = copy.deepcopy(read(original))
    cfg.update(version=2, created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        amendment='All 44 original assignments rerun, with checked synchronous physical-command batches before every explicit tick. No extra ticks, policy changes, threshold changes or selective repeats.',
        diagnosis=dict(source_audit_sha256=sha(ROOT/'reports/course_successor_learning_v1/PILOT_AUDIT.json'),
            failed_repeat='s2p00_occupied_prefix_BR_h1p0_B_repeat1',
            initial_left_queue_longitudinal_acceleration_mps2=205.48588110607898,
            mechanism='Setup velocity-jump acceleration leaked into initial tracker input. Async command delivery is the tested cause, not an established conclusion.'),
        parent_protocol_sha256=sha(original))
    cfg['gate']['initial_acceleration_norm_max_mps2'] = 20.
    write(CONFIG, cfg)
    sources = dict(read(ROOT/'reports/course_successor_learning_v1/PILOT_REGISTRATION.json')['physical_sources'])
    for name in ['course_successor_learning/synchronized.py', 'course_successor_learning/pilot_v2.py',
                 'tests/test_course_successor_synchronized.py']:
        sources[name] = sha(ROOT/name)
    write(FREEZE, dict(protocol_sha256=sha(CONFIG), physical_sources=sources, assigned_jobs=44,
        scope='Engineering-only; excluded from main learning and confirmation'))
    print('Registered all 44 assignments for synchronized-command pilot v2', flush=True)


def verify():
    verify_v1()
    f = read(FREEZE)
    assert sha(CONFIG) == f['protocol_sha256']
    for name, digest in f['physical_sources'].items():
        assert sha(ROOT/name) == digest, name


def configure(worker):
    from .run import configure as old_configure
    rt = old_configure(worker)
    rt.LOGBASE = BASE/'runtime'/str(rt.PORT)
    return rt


def execute(job):
    from base_scenes import runner, runtime
    from course_dynamics_repair import run
    from .synchronized import Client
    old_connect = runner.connect
    client = Client(runtime.connect())
    runner.connect = lambda: client
    run.BASE = BASE
    run.CONFIG = CONFIG
    try:
        run.execute(job)
    finally:
        runner.connect = old_connect
    write(BASE/'runs'/job['tag']/'command_barrier.json', dict(
        batches=client.batch_count, commands=client.command_count, pending=len(client.pending),
        extra_simulation_ticks=0, registration_sha256=sha(FREEZE),
        overlay_sha256=sha(ROOT/'course_successor_learning/synchronized.py')))


def audit():
    import numpy as np
    from . import audit as original
    original.BASE = BASE
    original.CONFIG = CONFIG
    original.jobs = lambda: read(CONFIG)['jobs']
    original.verify = verify
    original.main()
    result = read(BASE/'PILOT_AUDIT.json')
    maxima = {}
    for job in read(CONFIG)['jobs']:
        initial = read(BASE/'runs'/job['tag']/'initial.json')['actors']
        maxima[job['tag']] = max(float(np.linalg.norm(a['road_acceleration'])) for a in initial.values())
    # Supplement, never replace, the original eight gates and all raw outcomes.
    result['initial_acceleration_norm_max_mps2'] = maxima
    result['gates']['initial_setup_acceleration'] = max(maxima.values()) <= read(CONFIG)['gate']['initial_acceleration_norm_max_mps2']
    result['pass_'] = all(result['gates'].values())
    write(BASE/'PILOT_V2_AUDIT.json', result)
    print('V2 GATES', result['gates'], flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--register',action='store_true');p.add_argument('--audit',action='store_true')
    p.add_argument('--worker',type=int,choices=[0,1],default=0)
    p.add_argument('--one');p.add_argument('--runtime',choices=['start','stop']);args=p.parse_args()
    if args.register:register();return
    if args.audit:audit();return
    rt=configure(args.worker)
    if args.runtime=='stop':rt.stop();return
    verify()
    if args.runtime=='start':rt.start();return
    assigned=read(CONFIG)['jobs']
    if args.one:execute(next(j for j in assigned if j['tag']==args.one));return
    (BASE/'logs').mkdir(parents=True,exist_ok=True)
    command=[str(ROOT/'.venv/bin/python'),'-m','course_successor_learning.pilot_v2','--worker',str(args.worker)]
    try:
        for index in range(0,len(assigned),6):
            if (index//6)%2!=args.worker:continue
            batch=assigned[index:index+6]
            if all((BASE/'runs'/j['tag']/'command_barrier.json').exists() for j in batch):continue
            with (BASE/'logs'/('worker'+str(args.worker)+'.log')).open('a') as log:
                for operation in ['stop','start']:
                    subprocess.run(command+['--runtime',operation],stdout=log,stderr=subprocess.STDOUT,check=True)
            for job in batch:
                if (BASE/'runs'/job['tag']/'command_barrier.json').exists():continue
                with (BASE/'logs'/(job['tag']+'.log')).open('a') as log:
                    subprocess.run(command+['--one',job['tag']],stdout=log,stderr=subprocess.STDOUT,check=True)
                print('COMPLETE',job['tag'],flush=True)
    finally:
        with (BASE/'logs'/('worker'+str(args.worker)+'.log')).open('a') as log:
            subprocess.run(command+['--runtime','stop'],stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':
    main();sys.stdout.flush();sys.stderr.flush();os._exit(0)
