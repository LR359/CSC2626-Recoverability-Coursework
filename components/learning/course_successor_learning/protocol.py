"""An engineering-only pilot; no fits, main/test assignments or outcome selection."""
import copy
import datetime
import subprocess
from .common import ROOT, BASE, CONFIG, FREEZE, read, write, sha


def jobs():
    return read(CONFIG)['jobs']


def build_jobs(old):
    policies = {p['id']: p for p in old['policies']}
    result = []
    for corridor, rear, lead in [('occupied', 0., 0.), ('open', -35., 20.)]:
        spec = copy.deepcopy(old['base_spec'])
        for actor in spec['actors']:
            if actor['role'] == 'right_rear_sedan': actor['s_offset_m'] += rear
            if actor['role'] == 'right_lead_suv': actor['s_offset_m'] += lead
        for prefix in ['R', 'BR']:
            stem = 's2p00_' + corridor + '_prefix_' + prefix
            anchor = dict(tag=stem+'_anchor', kind='COURSE_SUCCESSOR_PILOT_V1', spec=spec,
                duration=28., dt=.02, ego_speed_kmh=99., capture=False, npc_actuator_v2=True,
                origin='cue', observation_delay=0., command_delay=.65,
                traffic_parameters=dict(right_brake_phase_s=-.1), policy=copy.deepcopy(policies[prefix]),
                course_group=dict(id='s2p00',context='s2p00_'+corridor,split='pilot'),
                course_query='cue',prefix_id=prefix,successor_horizon_s=0.,anchor_tag=stem+'_anchor')
            result.append(anchor)
            for horizon in [.5,1.,2.]:
                for continuation in ['B','R','BR']:
                    child=copy.deepcopy(anchor)
                    policy=copy.deepcopy(policies[continuation])
                    policy['parameters']['relative_lateral_start']=True
                    child.update(tag=stem+'_h'+str(horizon).replace('.','p')+'_'+continuation,
                        continuation_policy=policy,successor_event='query_elapsed',successor_after_s=horizon,
                        successor_horizon_s=horizon,course_query='successor')
                    result.append(child)
    # Fixed repeats chosen for engineering coverage, not from observed outcomes.
    lookup={j['tag']:j for j in result}
    for tag in ['s2p00_occupied_prefix_BR_h1p0_B','s2p00_open_prefix_R_h2p0_BR']:
        for i in [1,2]:
            child=copy.deepcopy(lookup[tag]);child.update(tag=tag+'_repeat'+str(i),repeat_of=tag)
            result.append(child)
    return result


def main():
    assert not CONFIG.exists() and not FREEZE.exists(), 'Preserve registration'
    old=read(ROOT/'configs/course_comparison/frozen_v1.json')
    assigned=build_jobs(old)
    assert len(assigned)==44 and len({j['tag'] for j in assigned})==44
    cfg=dict(version=1,status='REGISTERED_ENGINEERING_PILOT_ONLY',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),jobs=assigned,
        counts=dict(prefix_anchors=4,independent_continuations=36,repeats=4,total=44),
        groups='One previously exposed TRAIN/pilot base setting, two corridor siblings; never a fresh confirmation population.',
        full_horizon_s=28.,successor_horizons_s=[.5,1.,2.],
        controller_contract='Physical prefix followed by newly initialized relative-start continuation, nearest-lane hold, unchanged 0.65s command delay and pending queue. No state teleport or horizon reset.',
        profile_match_tolerance=old['profile_match_tolerance'],
        gate=dict(min_physical_qualification=.9,min_prefix_match=.9,request_tolerance=1e-9,control_tolerance=1e-9,
                  repeat_clipped_margin_tolerance=.02,all_episodes_complete=True,all_successor_times_exact=True),
        masking='Retain every assigned outcome. Physical qualification, pre-query impact, common-history matching and prediction masks are separate fields. A previously violated prefix is not erased by continuation.',
        learning='No fitting, hyperparameter selection, confirmation access or scientific promotion in this engineering pilot.',
        stopping='Fix concrete engineering defects with preserved attempts and explicit amendments. A negative learning result is not a reason to cancel Stage 2.',
        storage=dict(main_floor_gib=21,pilot_estimate_gib=1.2))
    write(CONFIG,cfg)
    sources={str(p.relative_to(ROOT)):sha(p) for folder in ['base_scenes','motorway_recovery_search','course_dynamics_repair','course_comparison','course_transfer','course_successor_learning'] for p in (ROOT/folder).glob('*.py')}
    for name in ['configs/mission13/route.json','configs/course_comparison/frozen_v1.json','tests/test_course_successor_learning.py']:
        sources[name]=sha(ROOT/name)
    write(FREEZE,dict(created_utc=cfg['created_utc'],protocol_sha256=sha(CONFIG),physical_sources=sources,assigned_jobs=44))
    print('Registered Stage 2 engineering pilot: 44 physical executions; no fits or confirmation access')


if __name__=='__main__':main()
