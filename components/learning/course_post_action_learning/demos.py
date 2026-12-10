"""Six predetermined native 1080p illustrations, excluded from scored counts."""
import copy,json,subprocess
import numpy as np
from .common import ROOT,BASE,CONFIG,read,write,sha,trace,immutable

def plan():
    cfg=read(CONFIG);group=next(g['base_group'] for g in cfg['groups'] if g['split']=='confirmation');sources=[]
    for corridor in ['occupied','open']:
        state=group+'_'+corridor+'_p0_post_action'
        sources += ['student_'+state+'_equal_label_causal_seed17_'+mode for mode in ['raw','checked']]
        sources += ['baseline_'+state+'_always_B']
    immutable(BASE/'DEMO_PLAN.json',dict(sources=sources,initial_plan='cue/BR',selection='First assigned confirmation group, seed 17, occupied/open, unswitched initial plan; no result-based selection.',
        capture='Native CARLA Epic 1920x1080, 25fps, three cameras, all 28 seconds; retain failures.',scored=False))

def assign():
    plan();sources=read(BASE/'DEMO_PLAN.json')['sources'];lookup={j['tag']:j for j in read(BASE/'STUDENTS_JOBS.json')};jobs=[]
    for source in sources:
        j=copy.deepcopy(lookup[source]);j.update(tag='demo_'+source,capture=True,demonstration=dict(source_tag=source,scored=False));jobs.append(j)
    immutable(BASE/'DEMOS_JOBS.json',jobs)

def verify():
    receipts=[]
    for j in read(BASE/'DEMOS_JOBS.json'):
        path=BASE/'runs'/j['tag'];parent=BASE/'runs'/j['demonstration']['source_tag'];rows=trace(path);old=trace(parent)
        assert len(rows)==len(old)==1400
        position=speed=control=0.
        for a,b in zip(rows,old):
            for name,x in a['actors'].items():
                y=b['actors'][name];position=max(position,float(np.linalg.norm(np.asarray(x['position'])-y['position'])));speed=max(speed,abs(x['speed_mps']-y['speed_mps']))
            control=max(control,*[abs(a['applied']['ego'][k]-b['applied']['ego'][k]) for k in ['throttle','brake','steer']])
        ref=read(path/'reference.json');origin=read(parent/'reference.json');media={}
        for view in ['dashcam','overhead','conflict']:
            video=path/(view+'.mp4');info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames:format=duration','-of','json',str(video)],text=True))
            stream=info['streams'][0];assert (stream['width'],stream['height'],int(stream['nb_frames']))==(1920,1080,700)
            assert abs(float(info['format']['duration'])-28.)<.05
            subprocess.run(['ffmpeg','-v','error','-i',str(video),'-f','null','-'],check=True)
            media[view]=dict(sha256=sha(video),metadata=info)
        receipt=dict(tag=j['tag'],source=j['demonstration']['source_tag'],position_max_m=position,speed_max_mps=speed,applied_control_max=control,
            same_status=ref['status']==origin['status'],margin_difference=abs(ref['margin']-origin['margin']),media=media,
            repeat_pass=position<=.05 and speed<=.05 and control<=1e-6 and ref['status']==origin['status'] and abs(ref['margin']-origin['margin'])<=.02)
        write(path/'DEMO_VERIFICATION.json',receipt);receipts.append(receipt)
    immutable(BASE/'DEMO_VERIFICATION.json',dict(complete=True,receipts=receipts,all_repeat_pass=all(r['repeat_pass'] for r in receipts)))
if __name__=='__main__':
    import sys
    {'plan':plan,'assign':assign,'verify':verify}[sys.argv[1]]()
