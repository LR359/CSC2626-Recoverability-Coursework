"""Prospective preparation assignments; main registration follows its audit."""
import copy
from .common import *


def prepare():
    old = read(ROOT/'configs/course_pedestrian_timing/qualification_v1.json')
    base = read(ROOT/'configs/course_pedestrian_timing/cross_then_pause_early.json')
    groups = [dict(id='m18_p00', split='preparation', speed=9.6, release=4.2),
              dict(id='m18_p01', split='preparation', speed=10.4, release=4.6)]
    jobs=[]
    for g in groups:
        for mode in MODES:
            for delay in (0.,2.,3.):
                for prefix in ('nominal','pulse'):
                    for horizon,offset in [('early',1.),('later',3.)]:
                        s=copy.deepcopy(base);s['actors'][0]['speed']=g['speed']
                        s['walker_crossing']['speed_mps']=1.6 if mode=='cross_then_pause' else 0.
                        key=f"{g['id']}_{mode}_d{int(delay)}_{prefix}_{horizon}"
                        s['timing'].update(group=g['id'],lineage=g['id'],split=g['split'],
                            mode=mode,condition=f'd{int(delay)}',query=horizon,
                            observation_delay_s=delay,release_s=g['release'],gate_s_m=90.)
                        s['belief']=dict(prefix=prefix,query_offset_s=offset,
                            pulse_start_s=0.,pulse_end_s=.4,pulse_ax_mps2=-3.)
                        p=CONFIG/'preparation'/f'{key}.json';immutable(p,s)
                        for action in OPTIONS:
                            jobs.append(dict(tag=f'{key}_{action}',group=g['id'],split=g['split'],
                                mode=mode,delay=delay,prefix=prefix,horizon=horizon,response=action,
                                config=str(p.relative_to(ROOT)),sha256=sha(p)))
    p=CONFIG/'preparation_v1.json'
    immutable(p,dict(schema='mission18_preparation_v1',groups=groups,jobs=jobs,
                     qualification=old['qualification'],source_sha256=sources(),
                     scope='Two preparation-only groups, 144 complete counterfactual executions; excluded from fitting and confirmation.'))
    print(p,len(jobs))

if __name__=='__main__':prepare()
