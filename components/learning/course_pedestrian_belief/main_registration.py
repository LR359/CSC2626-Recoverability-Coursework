"""Freeze main assignments only after the complete synchronized preparation gate."""
import copy
from .common import *

PARAMETERS=[('train',9.1,4.1),('train',9.4,4.5),('train',9.8,3.9),('train',10.1,4.3),
            ('train',10.5,4.7),('train',10.8,4.2),('train',9.7,4.8),('train',10.3,4.0),
            ('validation',9.5,4.6),('validation',10.6,4.4),
            ('confirmation',9.25,4.25),('confirmation',9.65,4.55),('confirmation',10.05,4.15),
            ('confirmation',10.45,4.65),('confirmation',9.85,4.35),('confirmation',10.65,4.05)]

def register():
    gate=read(BASE/'PREPARATION_GATE.json');assert gate['pass_all'],gate
    original=read(CONFIG/'preparation_vehicle_v1.json')
    base=read(ROOT/'configs/course_pedestrian_timing/cross_then_pause_early.json')
    jobs=[];groups=[]
    for i,(split,speed,release) in enumerate(PARAMETERS):
        group=f'm18_g{i:02d}';groups.append(dict(id=group,split=split,speed=speed,release=release))
        for mode in MODES:
            for delay in (0.,2.,3.):
                for prefix in ('nominal','pulse'):
                    for horizon,offset in [('early',1.),('later',3.)]:
                        s=copy.deepcopy(base);s['actors'][0]['speed']=speed
                        s['walker_crossing']['speed_mps']=1.6 if mode=='cross_then_pause' else 0.
                        key=f'{group}_{mode}_d{int(delay)}_{prefix}_{horizon}'
                        s['timing'].update(group=group,lineage=group,split=split,mode=mode,
                            condition=f'd{int(delay)}',query=horizon,observation_delay_s=delay,release_s=release,gate_s_m=90.)
                        s['belief']=dict(prefix=prefix,query_offset_s=offset,pulse_start_s=0.,pulse_end_s=.4,pulse_ax_mps2=-3.)
                        s['mission18_confirmation']=split=='confirmation'
                        p=CONFIG/'main'/f'{key}.json';immutable(p,s)
                        for action in OPTIONS:
                            jobs.append(dict(tag=f'{key}_{action}',group=group,split=split,mode=mode,
                                delay=delay,prefix=prefix,horizon=horizon,response=action,
                                config=str(p.relative_to(ROOT)),sha256=sha(p)))
    physical_names={'common.py','control.py','runner.py','runner_main.py','audit.py','terminal_review.py',
                    'campaign.py','campaign_main.py','synchronized_vehicle.py'}
    physical={p:h for p,h in sources().items() if not p.startswith('course_pedestrian_belief/') or Path(p).name in physical_names}
    physical['course_successor_learning/synchronized.py']=sha(ROOT/'course_successor_learning/synchronized.py')
    cfg=dict(schema='mission18_main_v1',groups=groups,jobs=jobs,qualification=original['qualification'],
        source_sha256=physical,preparation_gate_sha256=sha(BASE/'PREPARATION_GATE.json'),
        settings=dict(learning_rate=.002,updates=600,batch_size=24,kl_weight=.01,profile_weight=.1,
                      training_release_values=[r[2] for r in PARAMETERS if r[0]=='train'],
                      prior_samples_train=4,prior_samples_evaluation=64,seeds=[17,29,43],
                      checkpoint_rule='Fixed final update; no validation selection',
                      likelihood='Gaussian observation and recovery mixture likelihood; Bernoulli support; posterior-prior KL warmup 100 updates',
                      recovery_heads='Separate robust compatible-mode and realized-physical-mode margin, support and progress targets. All profile arms receive both with equal weights; scalar receives robust nominal only.',
                      profile_scope='Observed-successor posterior profile-distance term, weight 0.1; no confirmation tuning'),
        decision=dict(admission_probability=.95,margin_lower_quantile=.05,classification_probability=.5,
                      candidates=2,mandatory='immediate',tie_tolerance_m=.1,
                      ranking='Admitted candidates by predicted progress; otherwise descending mean margin; action ID ties',
                      verification='Every compatible physical mode per proposed response; unresolved is not supported',
                      selected_progress='Minimum compatible-mode progress; choose supported maximum; immediate then ID tie'),
        uncertainty=dict(mode_mixture=[.5,.5],bootstrap_groups=6,bootstrap_samples=10000,seed=18017,
                         primary=['stochastic - deterministic','stochastic - finite_mode'],
                         secondary=['full - stochastic','scalar nominal slice','no_terminal - stochastic if informative']),
        model_scope='Structured delivered observations; 64-unit recurrent summary, stochastic 16D diagonal Gaussian latent; 100ms approximate public-feedback rollout; unchanged 50Hz physical controller.',
        counts=dict(references=1152,train=576,validation=144,confirmation=432,main_fits=18,conditional_terminal_fits=3))
    immutable(CONFIG/'study_v1.json',cfg)
    for stage,splits in [('development',['train','validation']),('confirmation',['confirmation'])]:
        immutable(CONFIG/f'{stage}_v1.json',dict(cfg,jobs=[j for j in jobs if j['split'] in splits]))
    immutable(BASE/'REGISTRATION.json',dict(protocol_sha256=sha(CONFIG/'study_v1.json'),
        development_sha256=sha(CONFIG/'development_v1.json'),confirmation_sha256=sha(CONFIG/'confirmation_v1.json'),
        physical_sources=physical,counts=cfg['counts']))
    print('Registered',cfg['counts'])

if __name__=='__main__':register()
