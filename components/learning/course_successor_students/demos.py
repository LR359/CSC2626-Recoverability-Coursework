"""Predetermined native-camera demonstrations, separate from scored assignments."""
import argparse
import copy
import os
import subprocess
import sys
from course_successor_learning.common import ROOT,read,write,sha,trace
from .core_data import BASE
from .core_execute import configure


def register():
    choices=[]
    for corridor in ['occupied','open']:
        for name in ['equal_label_causal_seed17','reference_seed17','always_B']:
            choices.append('core_v2_student_cf00_'+corridor+'_'+name)
    out=BASE/'DEMO_REGISTRATION.json'
    value=dict(source_sha256=sha(__file__),source_tags=choices,seed_policy='Seed 17 and first registered group, fixed for illustration; no best-seed selection.',
        capture='Native CARLA Epic, 1920x1080, dashcam/overhead/conflict views, 25 fps; complete 28-second execution.',
        role='Illustrations only, excluded from the registered 156/108/324/216 execution denominators.',
        checks='Replay every controller tick; separately compare full observed trajectory, outcome status and margin to the original source.')
    if out.exists():assert read(out)==value
    else:write(out,value)
    return value


def execute(source):
    from .physical_v2 import verify,execute as run
    from course_transfer import data as matching
    verify('core');assert source in register()['source_tags']
    parent=BASE/'runs'/source
    assert (parent/'student_provenance.json').exists()
    job=copy.deepcopy(read(parent/'job.json')['job']);job['capture']=True;job['tag']='demo_'+source
    job['demonstration']=dict(source_tag=source,source_reference_sha256=sha(parent/'reference.json'),scored=False)
    out=BASE/'runs'/job['tag']
    if (out/'DEMO_VERIFICATION.json').exists():return
    run(job)
    matching.CONFIG=ROOT/'configs/course_successor_learning/stage2_v1.json'
    alignment=matching.match(trace(out),trace(parent),27.98)
    reference=read(out/'reference.json');original=read(parent/'reference.json')
    media={}
    for view in ['dashcam','overhead','conflict']:
        path=out/(view+'.mp4')
        info=__import__('json').loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
            '-show_entries','stream=width,height,nb_frames,r_frame_rate:format=duration','-of','json',str(path)],text=True))
        s=info['streams'][0];assert (s['width'],s['height'])==(1920,1080)
        assert int(s['nb_frames'])==700 and abs(float(info['format']['duration'])-28.)<.05
        media[view]=dict(sha256=sha(path),metadata=info)
    write(out/'DEMO_VERIFICATION.json',dict(source=source,alignment=alignment,
        same_status=reference['status']==original['status'],margin_difference=abs(reference['margin']-original['margin']),
        repeat_pass=bool(alignment['matched'] and reference['status']==original['status'] and abs(reference['margin']-original['margin'])<=.02),
        media=media,scope='Demonstration rerun, excluded from scientific outcome counts.'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--one')
    p.add_argument('--runtime',choices=['start','stop']);a=p.parse_args()
    if a.register:register();return
    rt=configure(2)
    if a.runtime=='stop':rt.stop();return
    # This slot is reserved for the independent TRAIN collector until it exits.
    assert (BASE/'ACQUISITION_EXTRA_COMPLETE.json').exists()
    if a.runtime=='start':rt.start();return
    if a.one:execute(a.one);return
    command=[str(ROOT/'.venv/bin/python'),'-u','-m','course_successor_students.demos']
    log=BASE/'DEMO_CAPTURE.log'
    try:
        for source in register()['source_tags']:
            if (BASE/'runs'/('demo_'+source)/'DEMO_VERIFICATION.json').exists():continue
            with log.open('a') as f:
                for operation in ['stop','start']:
                    subprocess.run(command+['--runtime',operation],stdout=f,stderr=subprocess.STDOUT,check=True)
                subprocess.run(command+['--one',source],stdout=f,stderr=subprocess.STDOUT,check=True)
            print('CAPTURED',source,flush=True)
    finally:rt.stop()


if __name__=='__main__':
    main();sys.stdout.flush();sys.stderr.flush();os._exit(0)
