"""Immutable development jobs. No automatic favorable retry or test tuning."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'reports/course_pedestrian_timing'
CONFIG = ROOT / 'configs/course_pedestrian_timing'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def immutable(p, value):
    p = Path(p)
    if p.exists():
        assert json.loads(p.read_text()) == value, 'Frozen file changed: ' + str(p)
    else:
        write(p, value)


def freeze():
    base = json.loads((ROOT/'configs/mission16/B04_base.json').read_text())
    # Remove unrelated moving traffic and extra stationary walkers prospectively.
    # Same ego, parked occluding van, native road and one pedestrian in every cell.
    base['actors'] = [a for a in base['actors'] if a['name'] in ('ego','screen_van')]
    base['walkers'] = base['walkers'][:1]
    base['course_pedestrian_public_interface'] = 'timing_v1'
    jobs=[]
    for mode in ('cross_then_pause', 'wait_on_sidewalk'):
        for condition, delay in [('early',0.),('late',2.)]:
            spec=copy.deepcopy(base)
            spec['timing']=dict(gate_s_m=90., release_s=4.4, observation_delay_s=delay,
                                group='pd00', mode=mode, condition=condition, split='development')
            if mode == 'wait_on_sidewalk': spec['walker_crossing']['speed_mps']=0.
            name=mode+'_'+condition
            p=CONFIG/(name+'.json'); immutable(p,spec)
            for response in ('immediate','nominal','conditioned'):
                jobs.append(dict(tag='pd00_'+name+'_'+response,mode=mode,condition=condition,
                                 response=response,config=str(p.relative_to(ROOT)),sha256=sha(p)))
    protocol=dict(schema='pedestrian_timing_qualification_v1',jobs=jobs,
      physics_dt_s=.02,duration_s=28.,command_queue_s=0.,
      actor_law='Fixed clock release at 4.4s, 1.6m/s toward endpoint; pause within 0.35m through horizon. Waiting speed zero.',
      sensing='Native static rays and physical body occlusion; all captured tracks FIFO delayed 0 or 2 seconds. Early never precedes capture.',
      qualification=dict(clearance_reserve_m=.5,terminal_speed_mps=.2,terminal_window_s=1.,
        terminal_longitudinal_acceleration_mps2=.5,terminal_lateral_m=1.,
        stopped_or_passed='Stop stably or pass crossing by 10m without conflict ahead within stopping distance',
        pedestrian_path_tolerance_m=.4,pedestrian_speed_tolerance_mps=.25,
        ego_position_tolerance_m=.3,ego_speed_tolerance_mps=.2,feature_tolerance=.02,control_tolerance=.02),
      scope='12 executions, one development lineage; selected exact repeats and timing checks required before learning',
      adjustment_budget='At most two subsequent development configurations of crossing phase, gap, or observation delay; never overwrite outcomes',
      comparisons=['policy: all public history and physical states through gate; commands strictly before gate',
                   'information: physical construction and reference approach, not delivered histories after first difference',
                   'mode: delivered histories only until distinguishing observation; no hidden-mode inputs'],
      aggregation='At a matched hidden gate both modes remain compatible. Universal support requires both; one qualified counterexample refutes; unknown is not negative.',
      terminal_scope='Full episode, no timer reset; physical and construction checks kept separate',
      source_sha256={str(p.relative_to(ROOT)):sha(p) for folder in ['course_pedestrian_timing','course_pedestrian','base_scenes','motorway_recovery_search'] for p in (ROOT/folder).glob('*.py')})
    immutable(CONFIG/'qualification_v1.json',protocol)
    return protocol


def execute(tag, capture=False):
    protocol=json.loads((CONFIG/'qualification_v1.json').read_text())
    for p,d in protocol['source_sha256'].items(): assert sha(ROOT/p)==d,p
    job=next(j for j in protocol['jobs'] if j['tag']==tag)
    assert sha(ROOT/job['config'])==job['sha256']
    from .runner import execute as run
    run('B04',job['response'],tag,capture,str(ROOT/job['config']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');p.add_argument('--run');p.add_argument('--capture',action='store_true');a=p.parse_args()
    if a.freeze: print(len(freeze()['jobs']))
    else: execute(a.run,a.capture)
