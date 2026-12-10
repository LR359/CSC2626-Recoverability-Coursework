"""Fresh, excluded engineering bank for the two original coursework families.

Uses their existing complete physical contracts unchanged. Python 3.7 compatible
for the installed coursework CARLA client. No learning or confirmation credit.
"""
import argparse
import collections
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = Path('/mnt/recoverability/Recoverability_Project/coursework/course_mission22_full_v1/course_core_preflight_v1')
CONFIG = ROOT / 'configs/mission22_full/course_core_preflight_v1.json'
REPORT = ROOT / 'reports/course_mission22_full_v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.writing')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n'); temp.replace(path)


def storage():
    stat = shutil.disk_usage(OUT)
    assert stat.free >= .2 * stat.total and shutil.disk_usage(ROOT).free >= 21 * 2 ** 30
    device = '/dev/disk/by-uuid/26ca0795-1c2c-460f-b4dd-c1e6f3b88a09'
    assert os.stat(OUT).st_dev == os.stat(device).st_rdev


def configure():
    from base_scenes import runtime
    runtime.PORT = 32550; runtime.USERDIR = str(OUT / 'runtime/user')
    runtime.LOGBASE = OUT / 'runtime/logs'
    return runtime


def register():
    if CONFIG.exists() or (OUT / 'REGISTRATION.json').exists():
        raise FileExistsError('Preserve preflight registration')
    from course_successor_students.core_execute import base_job
    prior = read(ROOT / 'configs/course_successor_students/study_v1.json')
    library = prior['library']; actions = ['B', 'R_d16', 'BR_s02_d18']; jobs = []
    assert all(a in [p['id'] for p in library] for a in actions)
    for i, (speed, phase, rear, lead) in enumerate([(100.37, -.073, -8., 4.), (101.18, .093, -24., 14.)]):
        group = dict(id='m22_core_eng_mw%d' % i, base_group='m22_core_eng_mw%d' % i, split='engineering_excluded',
                     ego_speed_kmh=speed, right_brake_phase_s=phase, right_rear_delta_m=rear, right_lead_delta_m=lead)
        for action in actions:
            job = base_job(group)
            job.update(tag=group['id'] + '_' + action, kind='MISSION22_CORE_ENGINEERING', timing_condition='post_action',
                       post_action_observation_s=.4, policy=dict(id='m22_engineering_prefix', family='TWO_DECISION',
                           parameters=dict(selected='cue/BR', continuation_override=action, library=copy.deepcopy(library))),
                       timing_pilot=dict(plan='cue/BR', plan_index=0, action=action),
                       mission22=dict(family='course_motorway', role='engineering_excluded'))
            jobs.append(dict(family='course_motorway', tag=job['tag'], job=job))
    base = read(ROOT / 'configs/course_pedestrian_timing/cross_then_pause_early.json')
    qual = read(ROOT / 'configs/course_pedestrian_timing/qualification_v1.json')['qualification']
    for mode in ['cross_then_pause', 'wait_on_sidewalk']:
        spec = copy.deepcopy(base); spec['actors'][0]['speed'] = 10.17
        spec['walker_crossing']['speed_mps'] = 1.6 if mode == 'cross_then_pause' else 0.
        spec['timing'].update(group='m22_core_eng_ped', lineage='m22_core_eng_ped', split='engineering_excluded',
            mode=mode, condition='d2', query='early', observation_delay_s=2., release_s=4.33, gate_s_m=90.)
        spec['belief'] = dict(prefix='pulse', query_offset_s=1., pulse_start_s=0., pulse_end_s=.4, pulse_ax_mps2=-3.)
        spec['mission18_confirmation'] = False
        spec['mission22'] = dict(role='engineering_excluded', family='course_pedestrian')
        p = ROOT / 'configs/mission22_full/core_preflight_v1' / (mode + '.json'); write(p, spec)
        for action in ['immediate', 'nominal', 'conditioned']:
            jobs.append(dict(family='course_pedestrian', tag='m22_core_eng_ped_' + mode + '_' + action,
                             mode=mode, action=action, config=str(p.relative_to(ROOT)), config_sha256=sha(p)))
    cfg = dict(scope='Twelve fresh excluded engineering executions, not TRAIN, tuning, test or confirmation. Preserve all successes, failures and unresolved constructions.',
               jobs=jobs, qualification=qual, family_contracts='Unmodified Mission17 motorway and Mission18 pedestrian contracts, full 28s horizons and original terminal closure.',
               physical_dt_s=.02, port=32550, capture=False, scientific_fit_credit=0,
               no_outcome_selected_redraw=True, raw_compressed_evidence_estimate_gib=.5,
               next_gate='Verify continuous controller replay, physical prefixes, post-action feedback and full terminal accounting before the separately registered large common-policy banks.')
    assert len(jobs) == 12; write(CONFIG, cfg); OUT.mkdir(parents=True, exist_ok=True); storage()
    folders = ['course_post_action_learning', 'course_post_action', 'course_successor_students', 'course_successor_learning',
               'course_dynamics_repair', 'course_transfer', 'course_comparison', 'course_selector', 'course_imitation',
               'course_interface', 'course_pedestrian_belief', 'course_pedestrian', 'course_pedestrian_timing',
               'base_scenes', 'motorway_recovery_search', 'video_replica_1034', 'research_selection/engine']
    files = [Path(__file__), CONFIG, ROOT / 'configs/mission13/route.json', ROOT / 'configs/course_parameter_learning/protocol_v1.json']
    files += [p for folder in folders for p in (ROOT / folder).glob('*.py')]
    files += [ROOT / j['config'] for j in jobs if 'config' in j]
    registration = dict(status='REGISTERED_BEFORE_FRESH_CORE_ENGINEERING', sources={str(p): sha(p) for p in files},
                        configuration_sha256=sha(CONFIG), created_unix=time.time(), scientific_fit_credit=0)
    write(OUT / 'REGISTRATION.json', registration); write(REPORT / 'COURSE_CORE_PREFLIGHT_REGISTRATION_V1.json', registration)
    print('REGISTERED', len(jobs), flush=True)


def verify():
    r = read(OUT / 'REGISTRATION.json')
    for name, digest in r['sources'].items():
        assert sha(name) == digest, name
    storage(); return read(CONFIG)


def run_one(tag):
    cfg = verify(); rt = configure(); j = next(j for j in cfg['jobs'] if j['tag'] == tag)
    if j['family'] == 'course_motorway':
        from base_scenes import runner
        from motorway_recovery_search import successor
        from course_successor_learning.synchronized import Client
        from course_dynamics_repair import run
        from course_post_action.runtime import PostActionSuccessor
        from course_successor_students.two_decision import policy_factory
        from course_post_action_learning.physical import replay
        base = OUT / 'motorway'; path = base / 'runs' / tag
        assert not path.exists(), 'Preserve incomplete and completed attempts'
        client = Client(rt.connect()); runner.connect = lambda: client
        runner.Policy = policy_factory; successor.Successor = PostActionSuccessor
        run.BASE = base; run.CONFIG = CONFIG; run.execute(j['job'])
        audited = replay(path)
        assert audited['pass_'] and audited['frames'] == 1400
        receipt = dict(trace_sha256=sha(path / 'trace.jsonl.gz'), reference_sha256=sha(path / 'reference.json'),
                       replay=audited, command_barrier=dict(batches=client.batch_count, commands=client.command_count,
                                                           pending=len(client.pending), extra_ticks=0))
    else:
        from course_pedestrian_belief import runner_main as runner
        from course_pedestrian_belief.synchronized_vehicle import Client
        from base_scenes.encounter_review import review
        from base_scenes.full_road_review import review as road_review
        from course_pedestrian_belief.terminal_review import review_all, measure
        base = OUT / 'pedestrian'; path = base / 'B04/runs' / tag
        assert not path.exists(), 'Preserve incomplete and completed attempts'
        (base / 'B04').mkdir(parents=True, exist_ok=True)
        client = Client(rt.connect()); runner.connect = lambda: client; runner.BASE = base
        runner.execute('B04', j['action'], tag, False, str(ROOT / j['config']))
        review(path); road_review(path); review_all([path])
        qualification = measure(path, cfg['qualification']); write(path / 'qualification.json', qualification)
        receipt = dict(trace_sha256=sha(path / 'trace.jsonl.gz'), qualification_sha256=sha(path / 'qualification.json'),
                       command_barrier=dict(batches=client.batch_count, commands=client.command_count,
                                                           pending=len(client.pending), extra_ticks=0))
    assert receipt['command_barrier']['pending'] == 0
    receipt.update(registration_sha256=sha(OUT / 'REGISTRATION.json'), family=j['family'], tag=tag)
    write(path / 'mission22_provenance.json', receipt)
    print('CORE_ENGINEERING_COMPLETE', tag, flush=True)


def run_all():
    cfg = verify(); rt = configure(); (OUT / 'logs').mkdir(exist_ok=True)
    command = [str(ROOT / '.venv/bin/python'), '-u', '-m', 'course_mission22_full.course_core_preflight']
    with (OUT / 'logs/runtime.log').open('a') as log:
        subprocess.run(command + ['start'], cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, check=True)
    try:
        for j in cfg['jobs']:
            path = (OUT / 'motorway/runs' if j['family'] == 'course_motorway' else OUT / 'pedestrian/B04/runs') / j['tag']
            if (path / 'mission22_provenance.json').exists():
                continue
            with (OUT / 'logs' / (j['tag'] + '.log')).open('a') as log:
                code = subprocess.run(command + ['one', '--tag', j['tag']], cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT).returncode
            if code:
                write(OUT / 'FAILED.json', dict(tag=j['tag'], returncode=code, evidence_preserved=True))
                raise RuntimeError('Fresh core preflight failed: ' + j['tag'])
            print('FINISHED', j['tag'], flush=True)
        write(OUT / 'EXECUTIONS_COMPLETE.json', dict(jobs=len(cfg['jobs']), registration_sha256=sha(OUT / 'REGISTRATION.json'),
                                                  analysis_complete=False, scientific_fit_credit=0))
    finally:
        with (OUT / 'logs/runtime.log').open('a') as log:
            subprocess.run(command + ['stop'], cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument('phase', choices=['register', 'run', 'one', 'start', 'stop']); p.add_argument('--tag')
    a = p.parse_args()
    if a.phase == 'register': register()
    elif a.phase in ['start', 'stop']:
        verify(); getattr(configure(), a.phase)()
    elif a.phase == 'one': run_one(a.tag)
    else: run_all()


if __name__ == '__main__':
    main(); sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
