"""One prospectively fixed crossed-timing pilot; no outcome-driven resampling."""
import copy
import subprocess
from datetime import datetime,timezone
import numpy as np
from course_successor_students.core_execute import base_job
from .pilot_common import ROOT,BASE,CONFIG,read,write,sha

def main():
    target=read(ROOT/'reports/course_structured_targets_v1/RESULTS.json')
    assert target['decision']=='GO_FRESH_HEADROOM_PILOT'
    assert not (BASE/'REGISTRATION.json').exists()
    old=read(ROOT/'configs/course_decision_value/pilot_v1.json');rng=np.random.default_rng(200020)
    groups=[]
    for split,n in [('train',4),('validation',2)]:
        values={}
        for name,lo,hi in [('ego_speed_kmh',94.,104.),('right_brake_phase_s',-.65,.45),('right_rear_delta_m',-35.,-5.),('right_lead_delta_m',-6.,20.)]:
            values[name]=lo+(hi-lo)*(rng.permutation(n)+rng.random(n))/n
        for i in range(n):
            ident='m20_'+split[:2]+str(i).zfill(2)
            groups.append(dict(id=ident,base_group=ident,split=split,**{k:round(float(v[i]),6) for k,v in values.items()}))
    old_vectors={tuple(g[k] for k in values) for g in old['groups']}
    assert all(tuple(g[k] for k in values) not in old_vectors for g in groups)
    cfg=dict(mission=20,stage='FRESH_DEVELOPMENT_HEADROOM',created_utc=datetime.now(timezone.utc).isoformat(),sampling_seed=200020,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),groups=groups,library=old['library'],actions=old['actions'],plans=[old['plans'][0]],
        sensor_delays_s=[0.,.2],feedback_intervals_s=[.4,.8],duration=28.,dt=.02,delay=.65,assigned=288,
        primary_gate=dict(old['primary_gate'],technical_completion=288),
        inputs='Original-cue public observation, known initial plan and declared query horizon, plus declared sensor delay. Same inputs for all controls; no future observations or scenario roles.',
        rationale='Independently sampled receiving-lane front/rear gaps break the previous occupied/intermediate/open correlation. Cross sensor delivery delay with post-action feedback duration to vary information and physical response timing. One fixed pilot, no retries selected for scientific outcomes.',
        split_policy='4 TRAIN and 2 fresh development-validation groups; four timing siblings per group. These are development data, not confirmation.',
        gate_note='Same 2m each-group and >=4 state regret thresholds against EVERY baseline as Mission 19. All eight validation profiles must be complete/recoverable and every baseline supported. Any failed gate stops conditional learning.',
        source_target_audit_sha256=sha(ROOT/'reports/course_structured_targets_v1/RESULTS.json'),
        original_safety_reference='Unmodified full-executed-horizon course_dynamics_repair.reference; no future-only admission.',
        cost='12 exhaustive checks, 3 per baseline including B, complete TRAIN labels shared equally. No real-time claim.')
    jobs=[]
    for group in groups:
        for delay in cfg['sensor_delays_s']:
            for feedback in cfg['feedback_intervals_s']:
                profile=group['id']+'_d'+str(round(delay*100))+'_h'+str(round(feedback*100))
                for action in ['B']+[a for a in cfg['actions'] if a!='B']:
                    job=base_job(group);plan=cfg['plans'][0]
                    job.update(tag='pilot_'+profile+'_'+action,observation_delay=delay,timing_condition='post_action',post_action_observation_s=feedback,
                        policy=dict(id='mission20_fixed_prefix',family='TWO_DECISION',parameters=dict(selected=plan,continuation_override=action,library=copy.deepcopy(cfg['library']))),
                        timing_pilot=dict(plan=plan,plan_index=0,action=action),
                        mission20=dict(profile=profile,plan=plan,plan_index=0,corridor='continuous_gaps',split=group['split'],action=action))
                    jobs.append(job)
    assert len(jobs)==288
    BASE.mkdir(exist_ok=True);(BASE/'logs').mkdir(exist_ok=True)
    write(CONFIG,cfg);write(BASE/'JOBS.json',jobs)
    sources=dict(read(ROOT/'reports/course_decision_value_v1/REGISTRATION.json')['sources'])
    for p in (ROOT/'course_structured_targets').glob('*.py'):sources[str(p.relative_to(ROOT))]=sha(p)
    write(BASE/'REGISTRATION.json',dict(created_utc=cfg['created_utc'],config_sha256=sha(CONFIG),jobs_sha256=sha(BASE/'JOBS.json'),sources=sources,assigned=288,confirmation_access='NONE'))
    print('FROZEN',len(jobs))

if __name__=='__main__':main()
