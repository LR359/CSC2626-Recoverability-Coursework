"""Evidence closure audit, including target validity and all-assigned accounting."""
from collections import Counter
import hashlib
import numpy as np
from course_successor_learning.common import ROOT, read, write, sha
from course_successor_learning.campaign_v2 import selected_freeze
from .core_data import BASE, WORLD
from .results import build
from .train_fixed import verify_phase
from .physical_v2 import verify


def main():
    selected_freeze()
    for phase in ['core', 'pre', 'post']:
        verify_phase(phase)
    for phase in ['core', 'acquisition', 'checks', 'pretest', 'posttest']:
        verify(phase)
    result = read(BASE / 'RESULTS_V2.json')
    assert result == build(), 'Saved all-assigned results differ from physical evidence'
    expected = dict(core=156, acquisition=108, checks=324, pretest=108, posttest=108)
    tags = []
    for phase, count in expected.items():
        assert result['coverage'][phase] == dict(assigned=count, completed=count, missing=[])
        tags += [r['tag'] for r in result['records'][phase]]
    assert len(tags) == len(set(tags)) == 804
    core = read(BASE / 'CORE_DATASET.json')['records']
    groups = {split: sorted({r['group'] for r in core if r['split'] == split})
              for split in ['train', 'validation']}
    groups['test'] = sorted({r['group'] for r in result['records']['core']})
    assert not (set(groups['train']) & set(groups['validation']))
    assert not (set(groups['train'] + groups['validation']) & set(groups['test']))
    aggregation = read(BASE / 'AGGREGATION_DATASET.json')
    checked = read(BASE / 'AGGREGATION_CHECK_RESULTS.json')
    assert aggregation['assigned'] == len(aggregation['records']) == len(checked['records']) == 108
    assert checked['checks'] == 324
    maxima = Counter()
    targets = Counter()
    positive = 0
    for row, audit in zip(aggregation['records'], checked['records']):
        assert row['anchor'] == audit['anchor']
        assert row['split'] == 'train' and row['group'] in groups['train']
        assert len(audit['outcomes']) == 3
        for outcome in audit['outcomes'].values():
            assert outcome['alignment']['matched'] and outcome['exact_successor_time']
            for key, value in outcome['alignment'].items():
                if key.endswith('_max') or key.endswith('_max_m') or key.endswith('_max_mps'):
                    maxima[key] = max(maxima[key], value)
            assert sha(BASE / 'runs' / outcome['tag'] / 'reference.json') == outcome['reference_sha256']
        target = row['targets'][audit['name']]
        assert target == audit['teacher']['selected']
        targets[str(target)] += 1
        if target is not None:
            outcome = audit['outcomes'][target]
            assert outcome['resolved'] and outcome['margin'] >= 0
            assert row['prefix']['physical_valid'] and row['prefix']['safety_valid']
            positive += 1
    assert positive == aggregation['positive_targets']
    with np.load(str(BASE / 'aggregation_histories.npz'), allow_pickle=False) as arrays:
        signatures = {r['id']: hashlib.sha256(arrays[r['id']].tobytes()).hexdigest()
                      for r in aggregation['records']}
    distinct_histories = len(set(signatures.values()))
    fits = []
    for phase, count in [('core', 12), ('pre', 9), ('post', 9)]:
        paths = sorted((BASE / ('models_' + phase + '_v2')).glob('*/TRAINING_SUMMARY.json'))
        assert len(paths) == count
        for path in paths:
            fit = read(path)
            assert fit['selected_update'] == 600 and fit['export_max_abs_error'] < 1e-5
            assert sha(path.parent / 'student_numpy.npz') == fit['numpy_sha256']
            assert sha(path.parent / 'student.pt') == fit['checkpoint_sha256']
            fits.append(dict(phase=phase, arm=fit['arm'], seed=fit['seed'],
                original_targets=fit['original_targets'], learner_targets=fit['learner_targets'],
                wall_seconds=fit['wall_seconds'], export_error=fit['export_max_abs_error']))
    world_fits = [read(path) for path in sorted((WORLD / 'models').glob('*/results.json'))]
    assert len(world_fits) == 21
    receipt = dict(pass_=True, source_sha256=sha(__file__), results_sha256=sha(BASE / 'RESULTS_V2.json'),
        assigned_executions=804, complete_replayed_ticks=804 * 1400,
        groups=groups, learner_histories=108, continuation_alignments=324,
        alignment_maxima=dict(maxima), positive_learner_targets=positive,
        distinct_learner_student_input_histories=distinct_histories,
        learner_history_multiplicities=dict(Counter(signatures.values())),
        learner_target_counts=dict(targets), fits=fits,
        student_fit_diagnostic_sha256=sha(BASE / 'STUDENT_FIT_DIAGNOSTIC.json'),
        performance_scope='This receipt verifies evidence completeness and integrity. It does not certify a positive learning effect or improved recoverability.',
        costs=dict(physical_simulation_seconds=804 * 28,
            execution_wall_seconds=sum(r['execution_wall_seconds'] for rows in result['records'].values() for r in rows),
            fixed_student_training_wall_seconds=sum(r['wall_seconds'] for r in fits),
            world_model_fit_wall_seconds=sum(r['wall_seconds'] for r in world_fits),
            world_model_fits=len(world_fits),
            stage2_physical_simulation_seconds=1518 * 28,
            note='Summed per-run execution time excludes process startup, checking, replay, rendering and packaging. Parallel execution means this is not elapsed campaign time. Teacher cached checks are charged separately; no online speedup claim.'),
        scope='Source/checkpoint hashes, all-assigned trace hashes, registered group IDs, positive target validity, full-prefix alignment, fixed training endpoints and export receipts. Physical replay was performed by each frozen runner; this audit does not repeat CARLA.')
    write(BASE / 'CLOSURE_VERIFICATION.json', receipt)
    print('PASS: 804 complete assignments, 324 continuation alignments, 30 fixed student fits', flush=True)


if __name__ == '__main__':
    main()
