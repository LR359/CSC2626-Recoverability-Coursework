"""Read-only registered Stage 2 analysis; never selects or updates a model.

Use only after every frozen checkpoint has a confirmation evaluation. Independent
base groups, not continuation siblings or model seeds, are bootstrap units.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def ratio(n, d):
    return n / d if d else None


def summarize(rows, mode):
    counts = dict(assigned=0, resolved=0, unknown=0, accepted=0, supported=0,
                  refuted=0, false_admissions=0, missed_supported=0,
                  unknown_accepted=0, complete_profiles=0, exact_option_sets=0)
    errors = []
    group_errors = {}
    state_errors = []
    for row in rows:
        predictions = row['predictions'][mode]
        assert len(predictions) == len(row['targets']) == len(row['mask']) == len(row['policies'])
        assert all(math.isfinite(v) for v in predictions + row['targets'])
        complete = all(row['mask'])
        counts['complete_profiles'] += int(complete)
        counts['exact_option_sets'] += int(complete and all(
            (p >= 0) == (y >= 0) for p, y in zip(predictions, row['targets'])))
        for p, y, known in zip(predictions, row['targets'], row['mask']):
            counts['assigned'] += 1
            counts['resolved' if known else 'unknown'] += 1
            if not known:
                counts['unknown_accepted'] += int(p >= 0)
                continue
            error = abs(p - y)
            errors.append(error)
            group_errors.setdefault(row['group'], []).append(error)
            counts['accepted'] += int(p >= 0)
            counts['supported'] += int(y >= 0)
            counts['refuted'] += int(y < 0)
            counts['false_admissions'] += int(p >= 0 and y < 0)
            counts['missed_supported'] += int(p < 0 and y >= 0)
        if mode in row.get('observation_mse', {}):
            error = row['observation_mse'][mode]
            assert math.isfinite(error)
            state_errors.append(error)
    return dict(counts, mae=statistics.mean(errors) if errors else None,
                macro_group_mae=statistics.mean(map(statistics.mean, group_errors.values())) if group_errors else None,
                groups_with_resolved_labels=len(group_errors),
                assigned_groups=len({r['group'] for r in rows}),
                resolved_coverage=ratio(counts['resolved'], counts['assigned']),
                false_admissions_per_accepted=ratio(counts['false_admissions'], counts['accepted']),
                false_admissions_per_refuted=ratio(counts['false_admissions'], counts['refuted']),
                missed_support_rate=ratio(counts['missed_supported'], counts['supported']),
                unknown_admission_rate=ratio(counts['unknown_accepted'], counts['unknown']),
                exact_option_set_rate=ratio(counts['exact_option_sets'], counts['complete_profiles']),
                false_admissions_per_assigned=ratio(counts['false_admissions'], counts['assigned']),
                missed_supported_per_assigned=ratio(counts['missed_supported'], counts['assigned']),
                unknown_admissions_per_assigned=ratio(counts['unknown_accepted'], counts['assigned']),
                mean_profile_observation_mse=statistics.mean(state_errors) if state_errors else None)


def breakdowns(rows, mode, seen_policies):
    result = {'all': summarize(rows, mode)}
    dimensions = {
        'horizon': lambda r: str(r['horizon_s']),
        'corridor': lambda r: r['context'].rsplit('_', 1)[-1],
        'prefix': lambda r: r['prefix'],
        'prefix_composition': lambda r: 'withheld_R_successor' if r['prefix'] == 'R' and r['horizon_s'] > 0 else 'seen',
    }
    for dimension, key in dimensions.items():
        result[dimension] = {value: summarize([r for r in rows if key(r) == value], mode)
                             for value in sorted({key(r) for r in rows})}
    result['successor_only'] = summarize([r for r in rows if r['horizon_s'] > 0], mode)
    if any('prefix_valid' in r for r in rows):
        assert all('prefix_valid' in r for r in rows)
        result['prefix_safety'] = {label: summarize([r for r in rows if r['prefix_valid'] == valid], mode)
                                   for label, valid in [('valid', True), ('already_violated', False)]}
    result['continuation_parameter_exposure'] = {}
    for label, seen in [('seen', True), ('withheld', False)]:
        subset = []
        for row in rows:
            indices = [i for i, p in enumerate(row['policies']) if (p in seen_policies) == seen]
            if not indices:
                continue
            item = dict(row)
            for field in ['policies', 'targets', 'mask']:
                item[field] = [row[field][i] for i in indices]
            item['predictions'] = {mode: [row['predictions'][mode][i] for i in indices]}
            subset.append(item)
        result['continuation_parameter_exposure'][label] = summarize(subset, mode)
        if seen:
            result['in_support_successors'] = summarize([r for r in subset if r['horizon_s'] > 0
                and r['prefix'] == 'BR' and r['context'].rsplit('_',1)[-1] in ['occupied','open']], mode)
    return result


def percentile(values, q):
    ordered = sorted(values)
    at = (len(ordered) - 1) * q
    low = math.floor(at)
    high = math.ceil(at)
    return ordered[low] + (ordered[high] - ordered[low]) * (at - low)


def paired(left, right, left_mode, right_mode, resamples=2000, seed=2026):
    """Seed-matched differences, averaging seeds within each independent group."""
    assert set(left) == set(right) and left
    by_metric = {name: {} for name in ['mae', 'false_admissions_per_assigned',
        'missed_supported_per_assigned', 'unknown_admissions_per_assigned', 'exact_option_set_rate']}
    per_seed = {}
    for model_seed in sorted(left):
        a = {r['id']: r for r in left[model_seed]}
        b = {r['id']: r for r in right[model_seed]}
        assert len(a) == len(left[model_seed]) and len(b) == len(right[model_seed])
        assert set(a) == set(b) and a, 'Paired comparisons need identical assigned profiles'
        for key in a:
            for field in ['group', 'context', 'prefix', 'horizon_s', 'policies', 'targets', 'mask']:
                assert a[key][field] == b[key][field], (key, field)
        per_seed[model_seed] = {}
        for group in sorted({r['group'] for r in a.values()}):
            sa = summarize([r for r in a.values() if r['group'] == group], left_mode)
            sb = summarize([r for r in b.values() if r['group'] == group], right_mode)
            differences = {}
            for metric, values in by_metric.items():
                difference = sa[metric] - sb[metric] if sa[metric] is not None and sb[metric] is not None else None
                differences[metric] = difference
                values.setdefault(group, []).append(difference)
            per_seed[model_seed][group] = differences
    intervals = {}
    for metric, groups in by_metric.items():
        usable = {g: statistics.mean(v) for g, v in groups.items()
                  if len(v) == len(left) and all(x is not None for x in v)}
        values = list(usable.values())
        rng = random.Random(seed)
        samples = [statistics.mean(rng.choices(values, k=len(values))) for _ in range(resamples)] if len(values) >= 2 else []
        intervals[metric] = dict(mean_difference=statistics.mean(values) if values else None,
            percentile_95=[percentile(samples, .025), percentile(samples, .975)] if samples else None,
            assigned_groups=len(groups), usable_groups=len(values), group_differences=usable)
    return dict(direction='left minus right', left_mode=left_mode, right_mode=right_mode,
                resamples=resamples, bootstrap_seed=seed, independent_unit='base scene group',
                seed_handling='Average paired model-seed differences within each group; resample groups only.',
                intervals=intervals, per_seed_group_differences=per_seed)


def build(base, root, config_path=None):
    registration = read(base / 'REGISTRATION.json')
    config_path = config_path or root / 'configs/course_successor_learning/stage2_v1.json'
    assert digest(config_path) == registration['protocol_sha256']
    for name, expected in registration['sources'].items():
        assert digest(root / name) == expected, name
    cfg = read(config_path)
    frozen = read(base / 'SELECTED_CHECKPOINTS.json')
    assert frozen['protocol_sha256'] == digest(config_path)
    meta_path = base / 'confirmation_data.json'
    meta = read(meta_path)
    assert meta['config_sha256'] == cfg.get('parent_physical_protocol_sha256', digest(config_path))
    qualification = read(base / 'confirmation_QUALIFICATION.json')
    assert qualification['dataset_sha256'] == digest(meta_path)
    expected_jobs = {j['tag'] for j in cfg['jobs'] if j['course_group']['split'] == 'confirmation'}
    assert len(meta['records']) == len(expected_jobs)
    assert {r['tag'] for r in meta['records']} == expected_jobs
    expected_profiles = {r['id']: r for r in meta['profiles']}
    prefix_path = base / 'CONFIRMATION_PREFIX_VALIDITY.json'
    prefix_audit = read(prefix_path) if prefix_path.exists() else None
    if cfg.get('version') == 2:
        assert prefix_audit is not None, 'Amended analysis requires prefix validity reporting'
    prefix_labels = {}
    if prefix_audit is not None:
        entry = prefix_audit['splits']['confirmation']
        assert entry['data_sha256'] == digest(meta_path)
        prefix_labels = {r['id']: r['prefix_valid'] for r in entry['profiles']}
        assert set(prefix_labels) == set(expected_profiles)
    assert len(expected_profiles) == len(meta['profiles'])
    represented = [tag for row in meta['profiles'] for tag in row['members']]
    assert len(represented) == len(set(represented)) and set(represented) <= expected_jobs
    seen = {j.get('continuation_policy', j['policy'])['id'] for j in cfg['jobs'] if j['course_group']['split'] == 'train'}
    fits = {}; tables = {}; inputs = {}
    required_checkpoints = {'models/%s_seed%d/model.pt' % (arm, seed)
                           for arm in cfg['learning']['arms'] for seed in cfg['learning']['seeds']}
    assert set(frozen['checkpoints']) == required_checkpoints
    for arm in cfg['learning']['arms']:
        fits[arm] = {}; tables[arm] = {}
        for seed in cfg['learning']['seeds']:
            checkpoint = 'models/%s_seed%d/model.pt' % (arm, seed)
            assert digest(base / checkpoint) == frozen['checkpoints'][checkpoint]
            path = base / Path(checkpoint).parent / 'confirmation.json'
            evaluation = read(path)
            assert evaluation['checkpoint_sha256'] == frozen['checkpoints'][checkpoint]
            assert evaluation['data_sha256'] == digest(meta_path)
            rows = evaluation['profiles']; modes = {'actual', 'no_propagation'}
            if arm != 'direct':
                modes |= {'recorded_controls', 'policy_driven'}
            assert len(rows) == len(expected_profiles) and {r['id'] for r in rows} == set(expected_profiles)
            for row in rows:
                for field in ['group', 'context', 'prefix', 'horizon_s', 'policies', 'targets', 'mask']:
                    assert row[field] == expected_profiles[row['id']][field], (row['id'], field)
                assert set(row['predictions']) == modes
                if prefix_labels:
                    row['prefix_valid'] = prefix_labels[row['id']]
            inputs[str(path.relative_to(root))] = digest(path)
            fits[arm][seed] = rows
            tables[arm][seed] = {mode: breakdowns(rows, mode, seen) for mode in sorted(modes)}
    comparisons = {}
    for mode in ['actual', 'no_propagation', 'recorded_controls', 'policy_driven']:
        comparisons['full_minus_equal_label/' + mode] = paired(fits['full'], fits['equal_label'], mode, mode)
    for arm, seeds in fits.items():
        if arm == 'direct':
            continue
        # Primary all-assigned result includes zero horizon. Successor-only is
        # explicit alongside it so identical zero-step predictions cannot dilute it.
        comparisons[arm + '/policy_driven_minus_no_propagation/all'] = paired(seeds, seeds, 'policy_driven', 'no_propagation')
        successors = {s: [r for r in rows if r['horizon_s'] > 0] for s, rows in seeds.items()}
        comparisons[arm + '/policy_driven_minus_no_propagation/successors'] = paired(successors, successors, 'policy_driven', 'no_propagation')
    return dict(protocol_sha256=digest(config_path), analysis_source_sha256=digest(__file__),
        assignment_coverage=dict(assigned=len(expected_jobs), with_prediction=len(represented),
            without_prediction=sorted(expected_jobs - set(represented)),
            resolved=sum(bool(r['resolved']) for r in meta['records']),
            resolved_fraction=sum(bool(r['resolved']) for r in meta['records']) / len(expected_jobs)),
        qualification=qualification, input_evaluations_sha256=inputs, tables=tables, paired_comparisons=comparisons,
        limitations=['One motorway template with six independent confirmation parameter groups.',
                    'A failed physical qualification gate remains visible; no checkpoint replacement or population filtering.',
                    'Unknown labels remain in coverage and unknown-admission counts; they are not negative labels.',
                    'Metric tables cover emitted query profiles. Assignments without a query/prediction remain explicit in assignment_coverage.',
                    'Observed successor history and recorded future controls are diagnostic information, not causal deployment inputs.',
                    'Bootstrap intervals describe these groups; no broad safety or family-generalization guarantee.',
                    'This report does not complete the teacher/student or learner-state aggregation experiments.'])


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=root / 'reports/course_successor_stage2_v1')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--config', type=Path)
    args = parser.parse_args()
    output = args.output or args.base / 'CONFIRMATION_ANALYSIS.json'
    assert not output.exists(), 'Preserve previous analyses; specify a new output path'
    result = build(args.base, root, args.config)
    with output.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(output)


if __name__ == '__main__':
    main()
