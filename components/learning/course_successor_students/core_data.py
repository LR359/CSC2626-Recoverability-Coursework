"""Development-only targets for the prospectively registered checked teachers."""
import collections
import numpy as np
from course_successor_learning.common import ROOT, read, write, sha
from course_successor_learning.teacher_check import context_predictions, checked_teacher, plan_id

BASE = ROOT / 'reports/course_successor_students_v1'
WORLD = ROOT / 'reports/course_successor_stage2_v2'
CONFIG = ROOT / 'configs/course_successor_students/study_v1.json'


def verify_design():
    from course_successor_learning.campaign_v2 import selected_freeze
    selected_freeze()
    f = read(BASE / 'STUDY_REGISTRATION.json')
    assert sha(CONFIG) == f['protocol_sha256']
    for name, value in f['sources'].items():
        assert sha(ROOT / name) == value, name
    return read(CONFIG)


def reference_choice(outcomes, fallback='cue/B'):
    eligible = [r for r in outcomes if r['resolved'] and r['margin'] >= 0]
    if not eligible:
        return None
    best = max(r['progress_m'] for r in eligible)
    return min((r for r in eligible if r['progress_m'] >= best - .1),
               key=lambda r: (r['plan'] != fallback, r['plan']))['plan']


def build():
    cfg = verify_design()
    assert not (BASE / 'CORE_DATASET.json').exists(), 'Preserve the frozen dataset'
    arrays, records, inputs, results = {}, [], {}, {}
    for arm in cfg['arms']:
        for seed in cfg['seeds']:
            p = WORLD / 'models' / ('%s_seed%d' % (arm['world_arm'], seed)) / 'results.json'
            results[(arm['id'], seed)] = read(p)
            inputs[str(p.relative_to(ROOT))] = sha(p)
    for split in ['train', 'validation']:
        meta = read(WORLD / (split + '_data.json'))
        path = WORLD / (split + '_data.npz')
        assert sha(path) == meta['arrays_sha256']
        for p in [path, WORLD / (split + '_data.json')]:
            inputs[str(p.relative_to(ROOT))] = sha(p)
        lookup = {r['tag']: r for r in meta['records']}
        with np.load(str(path), allow_pickle=False) as z:
            for context in sorted({p['context'] for p in meta['profiles']}):
                profiles = [p for p in meta['profiles'] if p['context'] == context]
                initial = next(p for p in profiles if p['horizon_s'] == 0)
                x = z[initial['id'] + '_obs']
                activation = np.zeros((len(x), 1), np.float32)
                activation[-1] = 1.
                arrays[context] = np.concatenate([x, activation], axis=1)
                outcomes = {}
                for p in profiles:
                    for policy, member in zip(p['policies'], p['members']):
                        plan = plan_id(p, policy)
                        if plan not in cfg['plans']:
                            continue
                        r = lookup[member]
                        outcomes[plan] = dict(plan=plan, member=member, resolved=r['resolved'],
                            margin=r['raw_margin'], progress_m=r['progress_m'],
                            ego_contact=r['ego_contact'], episode_seconds=28.,
                            reference_sha256=r['reference_sha256'])
                assert set(outcomes) == set(cfg['plans'])
                reference = reference_choice(list(outcomes.values()))
                teachers = {}
                for arm in cfg['arms']:
                    for seed in cfg['seeds']:
                        evaluation = [p for p in results[(arm['id'], seed)]['profiles'][split]
                                      if p['context'] == context]
                        predictions = context_predictions(evaluation, arm['future_mode'], cfg['plans'])
                        teacher = checked_teacher(predictions, lambda plan: outcomes[plan])
                        # Only diagnostic accounting below can see unselected outcomes.
                        teacher['raw_top_candidate'] = outcomes[teacher['ranked'][0]]
                        teacher['reference_selected'] = reference
                        teacher['target_disagrees_with_reference'] = teacher['selected'] != reference
                        teachers['%s_seed%d' % (arm['id'], seed)] = teacher
                records.append(dict(context=context, group=initial['group'], split=split,
                    samples=len(x), reference=reference, teachers=teachers, outcomes=outcomes))
    np.savez_compressed(str(BASE / 'core_histories.npz'), **arrays)
    report = {}
    for arm in cfg['arms']:
        for seed in cfg['seeds']:
            name = '%s_seed%d' % (arm['id'], seed)
            report[name] = {}
            for split in ['train', 'validation']:
                ts = [r['teachers'][name] for r in records if r['split'] == split]
                report[name][split] = dict(contexts=len(ts), checks=sum(t['checks'] for t in ts),
                    positive_targets=sum(t['selected'] is not None for t in ts),
                    target_disagreements=sum(t['target_disagrees_with_reference'] for t in ts),
                    raw_supported=sum(t['raw_top_candidate']['resolved'] and t['raw_top_candidate']['margin'] >= 0 for t in ts),
                    raw_unresolved=sum(not t['raw_top_candidate']['resolved'] for t in ts),
                    targets=dict(collections.Counter(str(t['selected']) for t in ts)))
    write(BASE / 'CORE_DATASET.json', dict(records=records, plans=cfg['plans'], inputs=inputs,
        arrays_sha256=sha(BASE / 'core_histories.npz'), protocol_sha256=sha(CONFIG),
        confirmation_used=False, scope='Development teacher targets; no student test outcomes.'))
    write(BASE / 'TEACHER_COMPARISON.json', dict(results=report,
        scope='Retrospective independent checks; all charged references are full 28-second executions. No measured online search speedup.'))
    print('Prepared', len(records), 'development contexts.', flush=True)


if __name__ == '__main__':
    build()
