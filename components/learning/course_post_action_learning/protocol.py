"""Freeze physical assignments and learning rules before collecting outcomes."""
import copy,json,subprocess
from datetime import datetime,timezone
import numpy as np
from .common import ROOT,BASE,CONFIG,SSD,read,write,sha
from course_successor_students.core_execute import base_job

def main():
    assert not (BASE/'REGISTRATION.json').exists()
    design=read(ROOT/'research/specifications/17_post_action_learning/DESIGN.json')
    prior=read(ROOT/'configs/course_successor_students/study_v1.json')
    old=read(ROOT/'configs/course_successor_learning/stage2_v2.json')
    # Independent stratification within each split, fixed before all new outcomes.
    rng=np.random.default_rng(170017);groups=[]
    for split,n in [('train',6),('validation',2),('confirmation',6)]:
        speed=99.12+1.90*(rng.permutation(n)+rng.random(n))/n
        phase=-.12+.24*(rng.permutation(n)+rng.random(n))/n
        for i,(v,p) in enumerate(zip(speed,phase)):
            base='m17_'+split[:2]+str(i).zfill(2)
            for corridor,rear,lead in [('occupied',0.,0.),('intermediate',-17.5,10.),('open',-35.,20.)]:
                groups.append(dict(id=base+'_'+corridor,base_group=base,split=split,corridor=corridor,
                    ego_speed_kmh=round(float(v),6),right_brake_phase_s=round(float(p),6),right_rear_delta_m=rear,right_lead_delta_m=lead))
    # Check actual joint vectors, not identifier novelty, against every versioned config.
    keys=['ego_speed_kmh','right_brake_phase_s','right_rear_delta_m','right_lead_delta_m']
    historical=set();paths=[]
    def visit(x):
        if isinstance(x,dict):
            if all(k in x for k in keys):historical.add(tuple(round(float(x[k]),6) for k in keys))
            for v in x.values():visit(v)
        elif isinstance(x,list):
            for v in x:visit(v)
    for path in sorted((ROOT/'configs').glob('course*/*.json')):
        if path==CONFIG:continue
        visit(read(path));paths.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path)))
    assert all(tuple(g[k] for k in keys) not in historical for g in groups)
    assert len({tuple(g[k] for k in keys) for g in groups})==42
    cfg=dict(version=1,created_utc=datetime.now(timezone.utc).isoformat(),design=design,groups=groups,
        library=prior['library'],actions=design['continuations'],plans=design['initial_plans'],
        reference_timings=design['reference_timings'],sampling_seed=170017,
        sampling='Split-specific Independent jittered Latin strata; speed [99.12,101.02], brake phase [-.12,.12]; paired occupied/midpoint/open offsets. No outcome-guided redraw.',
        historical_parameter_audit=dict(configs=paths,joint_vectors=len(historical),novel_joint_vectors=42),
        physical=dict(duration=28.,dt=.02,delay=.65,observation_seconds=.4,clock='Current uninterrupted active interval; scheduled switch first; early cue+1.0'),
        learning=dict(hidden=64,updates=600,batch_size=24,learning_rate=.002,seeds=[17,29,43],checkpoint='fixed_endpoint',
            arms=design['prediction_arms'],weights=dict(old['learning']['weights'],progress=1.),
            normalization='TRAIN unique profile history frames; std floor .01; binary known/visible unchanged; observation transform only inside encoder; physical observation skip retains original units.',
            context='Two known-plan one-hot values plus horizon/2.0, appended to every margin/progress readout; no scene labels.',
            progress='SmoothL1 of full-horizon progress/500, weight 1.0 for each supervised readout; qualified labels only.',
            direct='Original cue history plus plan/horizon/continuation; same recurrent encoder and two readouts; forecasting losses only.',
            simple='Constant-velocity public-state update, own recurrent encoder/readouts trained on synthetic history; no residual prior/decoder.',
            causal='Full causal controller generated actions; stop gradient through controller; learned residual state transitions.',
            no_terminal='Remove terminal_spacing and terminal_stability from min-component margin target before clipping [-2,2]; unchanged physical qualification masks and complete terminal evaluation.',
            sampling='Identical seed/update minibatch stream across all arms; both timing horizons. No winning checkpoint or seed.'),
        student=dict(teachers=design['student_teachers'],updates=600,hidden=64,learning_rate=.002,seeds=[17,29,43],
            inputs='100 public observation/activation features + 2 prescribed-plan one-hot + elapsed-since-cue/2; same TRAIN frame normalization across teachers; no privileged role IDs.',
            checkpoint='fixed_endpoint',objective='Full-batch cross entropy over own positive post-action TRAIN teacher targets; no labels for unresolved/no-supported-target states.',
            export='Explicit NumPy normalization; probabilities within 1e-5 and identical argmax on all assigned development histories.'),
        teacher=dict(checks=3,mandatory='B',rule='Predicted-supported nonB sorted progress then actionID; fill two slots by margin then ID; verify two+B; supported maximum progress, within .1m prefer B then ID.',
            fixed='Enumerate 10 nonB pairs on post-action TRAIN; maximize supported coverage, then mean supported selected progress, then IDs.',frozen_pilot=['B','B_g06','R_d16']),
        reporting=dict(independent_unit='base_group',bootstrap_seed=170018,bootstrap_samples=10000,interval=.95,
            primary=['equal_label_causal-direct_conditioned','equal_label_causal-trained_cv_clock'],
            secondary=['full_profile_causal-equal_label_causal','equal_label_no_terminal-equal_label_causal'],
            masks='All assigned coverage. Invalid prefixes cannot produce positive supervision; unresolved labels masked. Seeds and sibling states stay in each bootstrap group.',
            transition='Both support endpoints correct, gains/losses and unchanged pairs, signed margin-change error; empty subsets not estimable.'),
        confirmation='Freeze all 15 predictor and 12 student checkpoints, inference rules and analysis source before outcomes. First assigned reference at each state pauses at cue for forecasts, and at decision for student probabilities, before suffix. All hooks causal.',
        budget=dict(reference=1008,student=864,baseline=72,scored_total=1944,demos=6),
        resource_plan=dict(raw_reference_estimate_gib=30,all_scored_estimate_gib=60,media_estimate_gib=4,ssd_floor_gib=10,main_floor_gib=21,workers=4,training_gpu='RTX 5090 CUDA',physical_runtime='Prior pilot ~18 seconds execution per run plus fresh-server startup/replay; measure preflight throughput before projection.'),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    write(CONFIG,cfg);jobs=[]
    for g in groups:
        for pi,plan in enumerate(cfg['plans']):
            for timing in cfg['reference_timings']:
                profile=g['id']+'_p'+str(pi)+'_'+timing
                # First B reference provides a prospective input hook in confirmation.
                for action in ['B']+[a for a in cfg['actions'] if a!='B']:
                    j=base_job(g);j.update(tag='ref_'+profile+'_'+action,timing_condition=timing,post_action_observation_s=.4,
                        policy=dict(id='mission17_fixed_prefix',family='TWO_DECISION',parameters=dict(selected=plan,continuation_override=action,library=copy.deepcopy(cfg['library']))),
                        timing_pilot=dict(plan=plan,plan_index=pi,action=action),
                        mission17=dict(profile=profile,plan=plan,plan_index=pi,corridor=g['corridor'],stage='reference',split=g['split'],action=action,prospective_hook=g['split']=='confirmation' and action=='B'))
                    jobs.append(j)
    assert len(jobs)==1008
    write(BASE/'JOBS.json',jobs)
    folders=['course_post_action_learning','course_post_action','course_successor_students','course_successor_learning',
        'course_dynamics_repair','course_transfer','course_comparison','course_selector','course_imitation','course_interface',
        'base_scenes','motorway_recovery_search','video_replica_1034','research_selection/engine']
    paths=[p for f in folders for p in (ROOT/f).glob('*.py')
           if f!='course_post_action_learning' or p.name in ['__init__.py','common.py','protocol.py','runtime.py','hooks.py','physical.py']]
    paths += [ROOT/'configs/mission13/route.json',ROOT/'configs/course_parameter_learning/protocol_v1.json']
    write(BASE/'REGISTRATION.json',dict(protocol_sha256=sha(CONFIG),jobs_sha256=sha(BASE/'JOBS.json'),
        created_utc=cfg['created_utc'],physical_sources={str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)},
        assigned=1008,learning_rule_freeze='Full rules frozen in protocol. Implementation additions must be hash-frozen before fitting; semantic changes need an append-only amendment before outcomes are used.'))
    print('FROZEN',len(jobs),'reference assignments',flush=True)
if __name__=='__main__':main()
