"""Freeze all assignments before any new CARLA outcomes are inspected."""
import copy
from datetime import datetime, timezone
from .common import ROOT, BASE, CONFIG, read, write, sha
from course_successor_students.core_execute import base_job


def main():
    assert not (BASE / 'REGISTRATION.json').exists()
    parent = ROOT / 'configs/course_successor_students/study_v1.json'
    old = read(parent)
    groups = [g for g in old['development_groups'] if g['split'] == 'train' and g['base_group'] in ['s2pt00', 's2pt05']]
    cfg = dict(version=1, created_utc=datetime.now(timezone.utc).isoformat(),
        scope='TRAIN-only paired engineering pilot. No fitting, validation/test use or learned-method performance claim.',
        parent_sha256=sha(parent), groups=groups, plans=['cue/BR', 'BR/h0.5/R_d16'],
        library=old['library'], continuations=old['aggregation']['continuation_library'],
        conditions=['early', 'post_action'], observation_s=.4, observer_cadence_s=.1,
        timing='Early: cue+1s. Post-action: first cue-relative 10Hz decision tick at least .4s after the first emergency tracker output actually applies. Clock uses causal release metadata; traces independently verify it. Prior plan switches reset the unchanged .65s hold.',
        physical='28s, dt .02s, original .65s delay, retained pending queue, unchanged tracking/envelope/terminal/reference checks. Each second decision still incurs the original .65s hold.',
        selection='Two endpoint TRAIN parameter groups, both occupied/open; one unswitched and one .5s switched plan. Fixed initial plans isolate timing from student seed/fit. Not representative of every learned plan.',
        evaluation='Six continuations per timing/plan/context. Count physical validity and prefix safety separately; invalid prefixes never become positive training labels. Retain all failures and unresolved cases.',
        gate=dict(mechanical='All 8 post-action states: exact replay, verified first application, >=.4s non-held feedback, changed actuator output and observable ego motion; all six continuations share exact predecision state/queue; early/post conditions share prefix through early decision.',
                  learning_readiness='All 8 post-action prefixes physically and safety valid, every context has at least one prefix with both supported and refuted complete continuations; no unresolved complete references. This is an engineering gate, not generalization evidence.'),
        stopping='No adaptive timing sweep. A failed gate yields a documented diagnosis and separately registered repair; do not loosen constraints or silently omit failed cases.')
    write(CONFIG, cfg)
    jobs = []
    for group in groups:
        for index, plan in enumerate(cfg['plans']):
            for condition in cfg['conditions']:
                for action in cfg['continuations']:
                    job = base_job(group)
                    job.update(tag='pa1_%s_p%d_%s_%s' % (group['id'], index, condition, action),
                        timing_condition=condition, post_action_observation_s=cfg['observation_s'],
                        policy=dict(id='fixed_timing_pilot', family='TWO_DECISION', parameters=dict(
                            selected=plan, continuation_override=action, library=copy.deepcopy(cfg['library']))),
                        timing_pilot=dict(plan=plan, plan_index=index, action=action))
                    jobs.append(job)
    assert len(jobs) == 96
    write(BASE / 'JOBS.json', jobs)
    folders=['course_post_action','course_successor_students','course_successor_learning','course_dynamics_repair',
             'course_transfer','course_comparison','course_selector','base_scenes','motorway_recovery_search',
             'research_selection/engine']
    paths=[p for f in folders for p in (ROOT/f).glob('*.py')]
    paths += [ROOT/'configs/mission13/route.json', ROOT/'configs/course_parameter_learning/protocol_v1.json', parent]
    write(BASE/'REGISTRATION.json',dict(protocol_sha256=sha(CONFIG),jobs_sha256=sha(BASE/'JOBS.json'),
        sources={str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)},assigned=len(jobs)))
    print('FROZEN',len(jobs))

if __name__ == '__main__': main()
