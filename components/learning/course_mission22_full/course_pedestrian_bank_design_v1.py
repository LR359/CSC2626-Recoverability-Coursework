"""Fixed-physics paired evidence-delay bank with three declared actor modes."""
import copy
import random
from .course_pedestrian_policy_v1 import libraries


def design():
    rng=random.Random(22062);splits=['train']*8+['development']*8+['confirmation']*16;rng.shuffle(splits)
    groups=[dict(id='m22ped%02d'%i,split=s,ego_speed_mps=round(rng.uniform(9.8,10.2),6),
        release_s=round(rng.uniform(4.2,4.45),6),gate_s_m=90.) for i,s in enumerate(splits)]
    return dict(version='pedestrian_common_bank_v1',seed=22062,groups=groups,libraries=libraries(),
        worlds=[dict(id='cross_then_pause',speed_mps=1.6),dict(id='cross_fast',speed_mps=2.1),dict(id='wait_on_sidewalk',speed_mps=0.)],
        conditions=[dict(id='early',delay_s=0.),dict(id='late',delay_s=2.)],
        prefix=dict(prefix='pulse',query_offset_s=1.,pulse_start_s=0.,pulse_end_s=.4,pulse_ax_mps2=-3.),
        executions=dict(train=576,development=576,confirmation=1152,total=2304),
        independent_base_groups=32,extra_initial_executions=1152,
        expansion_reason='Paired delivered-evidence timing intervention for every fixed physical construction.',
        reference_rule='Declare compatible worlds only after delivered histories match. Unknown/mismatched references are not robust positive labels.',
        timing_rule='Verify equal physical ego/action prefixes between early/late conditions; otherwise mark intervention unmatched, never an isolated information effect.',
        candidate_rule='Retain ordinary following, common stopping and every failed/unknown policy; no outcome-selected redraw.',
        confirmation_locked=True,evidence_budget_gib=10.,scientific_fit_credit=0)


def assignments(cfg):
    jobs=[]
    for group in cfg['groups']:
        key='held_parameter' if group['split']=='confirmation' else 'training'
        for condition in cfg['conditions']:
            for world in cfg['worlds']:
                for policy in cfg['libraries']['common']+cfg['libraries'][key]:
                    jobs.append(dict(tag='_'.join([group['id'],condition['id'],world['id'],policy['id']]),
                        group=copy.deepcopy(group),condition=copy.deepcopy(condition),world=copy.deepcopy(world),
                        policy=copy.deepcopy(policy),role=group['split'],policy_role='common' if policy in cfg['libraries']['common'] else key))
    return jobs


def scenario(template,cfg,job):
    spec=copy.deepcopy(template);g=job['group'];c=job['condition'];w=job['world']
    spec['actors'][0]['speed']=g['ego_speed_mps'];spec['walker_crossing']['speed_mps']=w['speed_mps']
    spec['timing'].update(group=g['id'],lineage=g['id'],split=g['split'],mode=w['id'],condition=c['id'],
        query='post_pulse',observation_delay_s=c['delay_s'],release_s=g['release_s'],gate_s_m=g['gate_s_m'])
    spec['belief']=dict(cfg['prefix'],mission22_policy=copy.deepcopy(job['policy']))
    spec['mission18_confirmation']=False
    spec['mission22']=dict(collection='pedestrian_common_bank',role=job['role'],policy_role=job['policy_role'])
    return spec
