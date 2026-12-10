"""Supervised execution of the authorized study; fixed four-server memory limit."""
import subprocess
import time
from .common import *

def status(stage,**extra):
    done=sum((BASE/'B04/runs'/j['tag']/'command_barrier.json').exists() for j in read(CONFIG/'study_v1.json')['jobs'])
    write(BASE/'STATUS.json',dict(mission=18,status=stage,main_reference_executions=done,
        main_fits=len(list((BASE/'models').glob('*/receipt.json'))),main_complete=False,
        updated_unix=time.time(),**extra))
    print(stage,done,extra,flush=True)

def run(module,*args,learning=False):
    executable=ROOT/('.venv-m07/bin/python' if learning else '.venv/bin/python')
    subprocess.run([str(executable),'-m',module,*args],cwd=str(ROOT),check=True)

def active(unit):
    return subprocess.run(['systemctl','--user','is-active','--quiet',unit]).returncode==0

def launch(unit,worker,workers,manifest):
    log=SSD/'logs'/(unit+'.log')
    subprocess.run(['systemd-run','--user','--unit='+unit,'--collect',
        '--property=WorkingDirectory='+str(ROOT),'--property=StandardOutput=append:'+str(log),
        '--property=StandardError=append:'+str(log),str(ROOT/'.venv/bin/python'),'-m',
        'course_pedestrian_belief.campaign_main','--worker',str(worker),'--workers',str(workers),
        '--manifest',str(manifest)],check=True)

def wait_units(units,jobs,stage):
    last=-1
    while True:
        done=sum((BASE/'B04/runs'/j['tag']/'command_barrier.json').exists() for j in jobs)
        if done!=last:status(stage,phase_completed=done,phase_assigned=len(jobs));last=done
        if not any(active(u) for u in units):
            assert done==len(jobs),f'{stage}: workers exited with {done}/{len(jobs)} complete; inspect preserved logs'
            return
        time.sleep(10)

def main():
    development=read(CONFIG/'development_v1.json')['jobs']
    first=[j for i,j in enumerate(development) if i%8<4]
    wait_units([f'course-m18-development-w{i}.service' for i in range(4)],first,'development_first_partition')
    remaining=[j for i,j in enumerate(development) if i%8>=4]
    units=[]
    for i in range(4,8):
        unit=f'course-m18-development-second-w{i}';launch(unit,i,8,CONFIG/'development_v1.json');units.append(unit+'.service')
        time.sleep(3)
    wait_units(units,remaining,'development_second_partition')
    status('development_data_audit')
    run('course_pedestrian_belief.dataset','--manifest',str(CONFIG/'development_v1.json'),'--stage','development')
    run('course_pedestrian_belief.train_main','--register',learning=True)
    status('cuda_training')
    processes=[];files=[]
    for seed in (17,29,43):
        f=(SSD/'logs'/f'train_seed{seed}.log').open('a');files.append(f)
        processes.append(subprocess.Popen([str(ROOT/'.venv-m07/bin/python'),'-m','course_pedestrian_belief.train_main','--seed',str(seed)],cwd=str(ROOT),stdout=f,stderr=subprocess.STDOUT))
    codes=[p.wait() for p in processes]
    for f in files:f.close()
    assert codes==[0,0,0],f'Fitting failed: {codes}; no confirmation started'
    run('course_pedestrian_belief.train_main','--freeze',learning=True)
    status('starting_prospective_inference')
    inference_unit='course-m18-inference.service'
    log=SSD/'logs/inference_service.log'
    subprocess.run(['systemd-run','--user','--unit=course-m18-inference','--collect',
        '--property=WorkingDirectory='+str(ROOT),'--property=StandardOutput=append:'+str(log),
        '--property=StandardError=append:'+str(log),str(ROOT/'.venv-m07/bin/python'),'-m',
        'course_pedestrian_belief.online'],check=True)
    try:
        ready=SSD/'inference/READY.json'
        while not ready.exists():
            assert active(inference_unit),'Inference service exited before ready'
            time.sleep(1)
        assert read(ready)['freeze_sha256']==sha(BASE/'MODEL_FREEZE.json')
        units=[]
        for i in range(4):
            unit=f'course-m18-confirmation-w{i}';launch(unit,i,4,CONFIG/'confirmation_v1.json');units.append(unit+'.service')
            time.sleep(3)
        wait_units(units,read(CONFIG/'confirmation_v1.json')['jobs'],'fresh_confirmation')
        run('course_pedestrian_belief.dataset','--manifest',str(CONFIG/'confirmation_v1.json'),'--stage','confirmation')
        run('course_pedestrian_belief.analysis',learning=True)
        status('analysis_complete_delivery_pending')
    finally:
        # Keep the service alive if confirmation workers still need it after an infrastructure exception.
        if not any(active(f'course-m18-confirmation-w{i}.service') for i in range(4)):
            (SSD/'inference/STOP').touch()

if __name__=='__main__':
    try:main()
    except Exception as exc:
        status('attention_required',error=str(exc));raise
