"""Main successor experiment; registration requires the amended pilot to pass."""
import copy
import datetime
from .common import ROOT, read, write, sha
from .learning import ARMS

BASE=ROOT/'reports/course_successor_stage2_v1'
CONFIG=ROOT/'configs/course_successor_learning/stage2_v1.json'
FREEZE=BASE/'REGISTRATION.json'


def definitions():
    old=read(ROOT/'configs/course_parameter_learning/protocol_v1.json')
    groups=[]
    for g in old['groups']:
        if g['split'] in ['train','validation'] and not g['id'].endswith('_intermediate'):
            item=copy.deepcopy(g);item['id']='s2'+g['id'];item['base_group']='s2'+g['base_group'];groups.append(item)
    # Fresh speeds, checked against every historical coursework job at registration.
    for i,(speed,phase) in enumerate([(99.32,.06),(99.62,-.06),(99.92,0.),(100.32,-.06),(100.72,0.),(101.02,.06)]):
        for corridor,rear,lead in [('occupied',0.,0.),('intermediate',-17.5,10.),('open',-35.,20.)]:
            groups.append(dict(id='s2cf%02d_'%i+corridor,base_group='s2cf%02d'%i,split='confirmation',
                ego_speed_kmh=speed,right_brake_phase_s=phase,right_rear_delta_m=rear,right_lead_delta_m=lead))
    keep=['B_g06','B','R_d16','R','BR_s02_d18','BR','B_g09','R_d20','BR_s03_d18']
    policies=[copy.deepcopy(next(p for p in old['policies'] if p['id']==name)) for name in keep]
    return groups,policies,old


def build_jobs(groups,policies,old):
    result=[];lookup={p['id']:p for p in policies}
    for group in groups:
        selected=policies if group['split']=='confirmation' else policies[:6]
        spec=copy.deepcopy(old['base_spec'])
        for actor in spec['actors']:
            if actor['role']=='right_rear_sedan':actor['s_offset_m']+=group['right_rear_delta_m']
            if actor['role']=='right_lead_suv':actor['s_offset_m']+=group['right_lead_delta_m']
        common=dict(kind='COURSE_SUCCESSOR_STAGE2_V1',spec=spec,duration=28.,dt=.02,
            ego_speed_kmh=group['ego_speed_kmh'],capture=False,npc_actuator_v2=True,origin='cue',
            observation_delay=0.,command_delay=.65,traffic_parameters=dict(right_brake_phase_s=group['right_brake_phase_s']),
            course_group=dict(id=group['base_group'],context=group['id'],split=group['split']))
        for policy in selected:
            result.append(dict(copy.deepcopy(common),tag=group['id']+'_cue_'+policy['id'],policy=copy.deepcopy(policy),
                course_query='cue',prefix_id='initial',successor_horizon_s=0.,anchor_tag=group['id']+'_cue_BR',
                profile_id=group['id']+'_initial'))
        for prefix in (['BR','R'] if group['split']=='confirmation' else ['BR']):
            for horizon in [.5,1.,2.]:
                stem=group['id']+'_prefix_'+prefix+'_h'+str(horizon).replace('.','p')
                for continuation in selected:
                    policy=copy.deepcopy(continuation);policy['parameters']['relative_lateral_start']=True
                    result.append(dict(copy.deepcopy(common),tag=stem+'_'+policy['id'],policy=copy.deepcopy(lookup[prefix]),
                        continuation_policy=policy,successor_event='query_elapsed',successor_after_s=horizon,
                        successor_horizon_s=horizon,course_query='successor',prefix_id=prefix,
                        anchor_tag=group['id']+'_cue_'+prefix,profile_id=stem))
    return result


def register():
    from .pilot_v2 import verify as verify_pilot
    verify_pilot()
    pilot=ROOT/'reports/course_successor_learning_v2/PILOT_V2_AUDIT.json'
    assert read(pilot)['pass_'], 'Engineering qualification must pass before scaling'
    integration=ROOT/'reports/course_successor_learning_v2/LEARNING_INTEGRATION_CHECK.json'
    assert read(integration)['pass_'] and read(integration)['optimizer_updates']==0
    assert not CONFIG.exists() and not FREEZE.exists(), 'Preserve registration'
    groups,policies,old=definitions();assigned=build_jobs(groups,policies,old)
    exposure={}
    for path in sorted((ROOT/'reports').glob('course*/runs/*/job.json')):
        j=read(path).get('job',{});v=j.get('ego_speed_kmh')
        if isinstance(v,(int,float)):exposure.setdefault(float(v),str(path.relative_to(ROOT)))
    assert all(g['ego_speed_kmh'] not in exposure for g in groups if g['split']=='confirmation'), 'Confirmation exposure; do not silently substitute'
    cfg=dict(version=1,stage='successor_profile_learning',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        groups=groups,policies=policies,jobs=assigned,profile_match_tolerance=old['profile_match_tolerance'],
        independent_unit='Base scene group. All corridor, prefix, horizon and continuation siblings share one split.',
        exposure='TRAIN/validation base parameters reused from Stage 1, with new synchronized physical executions. All confirmation speeds absent from historical executed jobs at registration.',
        confirmation_compositions='R prefix at nonzero horizons and intermediate corridor are withheld from fitting; R initial action and its initial-query outcome are seen. Three additional continuation parameters withheld.',
        masks='Physical qualification, matching and prefix ego impact are separate; unknowns are not negative labels. All assigned attempts remain in primary coverage and outcomes.',
        horizon='Original full 28 seconds, including prefix violations and terminal continuation checks. No resetting the safety horizon.',
        learning=dict(arms=list(ARMS),seeds=[17,29,43],updates=600,batch_size=24,hidden=64,learning_rate=.002,
            validation_every=50,weights=dict(actual_margin=1.,prediction=1.,rollout=1.,imagined_margin=.3,actual_pair=.1,imagined_pair=.1,variance=.01),
            selection='Lowest validation macro-base-group actual-successor resolved-label MAE; fixed cadence; earliest tie. Same criterion across all arms. No confirmation access.',
            sampling='Same minibatch stream per seed and per-update prediction samples across arms. Same candidate labels for all supervised arms.',
            architecture='Deterministic GRU residual baseline. Stochastic latent model remains a separately evaluated proposal commitment; this experiment does not claim to implement it.',
            gradients='Causal policy and physical tracker evaluated on detached predicted feedback. Gradients propagate through neural dynamics/readout at every neural step; no derivative through physical action selection.'),
        metrics=dict(primary=['macro-base-group margin MAE by actual/no-propagation/recorded-controls/policy-driven mode',
            'false admission count and denominator','missed support count and denominator','exact complete option-set agreement',
            'unknown admission and all-assigned coverage','paired full-minus-equal-label differences across seeds and scene groups'],
            breakdowns=['horizon','corridor','prefix composition','continuation parameter exposure'],
            diagnostics=['geometry reconstruction','state prediction error','initially correct subset with coverage','teacher check budget and end-to-end latency'],
            uncertainty='Report paired independent-base-group bootstrap intervals (2000 resamples, seed2026) and all three seeds; siblings are not independent samples.'),
        gate=dict(min_physical_qualification=.9,min_history_match=.9,control_tolerance=1e-9,initial_acceleration_norm_max_mps2=20.),
        storage=dict(main_floor_gib=21,evidence_floor_gib=8,estimated_raw_gib=31,main_models_estimated_gib=1),
        downstream='Freeze all selected checkpoints before confirmation. Checked teacher/student and one learner-state aggregation round are separate required execution, not completed by this matrix.',
        stopping='Complete assigned fits and evaluations regardless of positive/negative objective result. Engineering failures require preserved attempts and versioned repairs, not label/threshold relaxation.')
    write(CONFIG,cfg)
    sources=dict(read(ROOT/'reports/course_successor_learning_v2/PILOT_REGISTRATION.json')['physical_sources'])
    for path in (ROOT/'course_successor_learning').glob('*.py'):sources[str(path.relative_to(ROOT))]=sha(path)
    for path in (ROOT/'tests').glob('test_course_successor*.py'):sources[str(path.relative_to(ROOT))]=sha(path)
    write(FREEZE,dict(protocol_sha256=sha(CONFIG),sources=sources,pilot_audit_sha256=sha(pilot),integration_check_sha256=sha(integration),
        counts={split:sum(j['course_group']['split']==split for j in assigned) for split in ['train','validation','confirmation']},
        historical_speed_inventory=[dict(speed_kmh=k,example=v) for k,v in sorted(exposure.items())]))
    print('Registered',read(FREEZE)['counts'],flush=True)


def verify():
    frozen=read(FREEZE)
    assert sha(CONFIG)==frozen['protocol_sha256']
    for name,value in frozen['sources'].items():assert sha(ROOT/name)==value,name
    return frozen


if __name__=='__main__':register()
