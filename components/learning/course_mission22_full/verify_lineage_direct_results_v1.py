"""Independent saved-score and training-budget audit for repaired direct fits.

Does not import the production metric/evaluator, select new checkpoints, or
execute held predictions before the registered evaluator has finished.
"""
import collections
import json
import math
from pathlib import Path

import numpy as np

from .common import BULK, REPORT, dump, sha

OUT = BULK / 'lineage_direct_archive_v1'
REG = REPORT / 'LINEAGE_DIRECT_ARCHIVE_REGISTRATION_V1.json'
RESULT = REPORT / 'LINEAGE_DIRECT_ARCHIVE_RESULTS_V1.json'
TARGET = REPORT / 'LINEAGE_DIRECT_RESULTS_VERIFICATION_V1.json'
CONTROL = BULK / 'lineage_baselines_v1/archive'
PANELS = ('train', 'validation', 'retrospective_test')
CONTROLS = ('extra_trees', 'policy_trees', 'boosted_trees', 'nearest', 'program_mean', 'constant')


def read(path):
    return json.loads(Path(path).read_text())


def compare(actual, expected, location='root'):
    """Exact structure/counts; tolerance only for independent FP64 reductions."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and set(actual) == set(expected), location
        for key in expected:
            compare(actual[key], expected[key], location + '/' + key)
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), location
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, location + '/' + str(i))
    elif isinstance(expected, float):
        assert isinstance(actual, (float, int)) and math.isfinite(actual), location
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6, err_msg=location)
    else:
        assert actual == expected, (location, actual, expected)


def groups(rows, data, prediction):
    histories = collections.defaultdict(list)
    for i, row in enumerate(rows):
        if data['complete'][i]:
            histories[(row['component_id'], row['history_id'])].append(
                abs(float(prediction[i]) - float(data['y'][i])))
    components = collections.defaultdict(list)
    for (component, _), errors in histories.items():
        components[component].append(math.fsum(errors) / len(errors))
    return {c: math.fsum(v) / len(v) for c, v in sorted(components.items())}


def metrics(rows, data, prediction):
    n = len(rows)
    assert np.shape(prediction) == (n,) and np.isfinite(prediction).all()
    assert all(np.shape(data[k]) == (n,) for k in ('complete', 'classified', 'supported', 'y', 'upper', 'upper_valid'))
    known = [i for i in range(n) if data['complete'][i]]
    admitted = [i for i in range(n) if prediction[i] >= .03]
    resolved = [i for i in admitted if data['classified'][i]]
    refuted = [i for i in resolved if not data['supported'][i]]
    supported = [i for i in range(n) if data['classified'][i] and data['supported'][i]]
    errors = [abs(float(prediction[i]) - float(data['y'][i])) for i in known]
    histories = collections.defaultdict(list)
    for i, row in enumerate(rows):
        histories[row['history_id']].append(i)
    selection = collections.Counter()
    history_errors = []
    for indices in histories.values():
        assert len({rows[i]['component_id'] for i in indices}) == 1
        chosen = sorted(indices, key=lambda i: (-float(prediction[i]), rows[i]['program_id']))[0]
        status = ('supported' if data['supported'][chosen] else 'refuted') if data['classified'][chosen] else 'unknown'
        selection['top_' + status] += 1
        accepted = prediction[chosen] >= .03
        selection['admitted_' + status if accepted else 'abstained'] += 1
        oracle = any(data['classified'][i] and data['supported'][i] for i in indices)
        selection['profiles_with_supported_reference'] += int(oracle)
        selection['missed_supported_profile_by_abstention'] += int(oracle and not accepted)
        e = [abs(float(prediction[i]) - float(data['y'][i])) for i in indices if data['complete'][i]]
        if e:
            history_errors.append(math.fsum(e) / len(e))
    component_values = list(groups(rows, data, prediction).values())
    mean = lambda v: math.fsum(v) / len(v) if v else None
    return dict(entries=n, profiles=len(histories), known_numerical_entries=len(known),
                unknown_numerical_entries=n-len(known), mae_entry=mean(errors),
                rmse_entry=math.sqrt(mean([v*v for v in errors])) if errors else None,
                mae_profile_equal=mean(history_errors), mae_component_equal=mean(component_values),
                independent_split_components_scored=len(component_values),
                admitted_entries=len(admitted), admitted_resolved_entries=len(resolved),
                admitted_refuted_entries=len(refuted), admitted_unresolved_or_unknown_entries=len(admitted)-len(resolved),
                false_admission_rate_among_resolved_admissions=len(refuted)/len(resolved) if resolved else None,
                supported_entry_retention=sum(prediction[i] >= .03 for i in supported)/len(supported) if supported else None,
                incomplete_bounds_scored=int(sum(data['upper_valid'])),
                incomplete_bound_violations=sum(bool(data['upper_valid'][i] and prediction[i] > data['upper'][i]) for i in range(n)),
                selection=dict(selection))


def refutations(native):
    data = {k: v.copy() for k, v in native.items()}
    for i in range(len(data['y'])):
        if data['upper_valid'][i] and data['upper'][i] < -.03:
            data['classified'][i] = True
            data['supported'][i] = False
    return data


def uncertainty(data, mean, log_std):
    selected = np.flatnonzero(data['complete'])
    if not len(selected):
        return {'entries': 0}
    e = mean[selected].astype(np.float64) - data['y'][selected].astype(np.float64)
    logs = log_std[selected].astype(np.float64)
    scale = np.exp(logs)
    return dict(entries=len(selected), gaussian_nll=float(np.mean(.5*(e/scale)**2+logs+.5*np.log(2*np.pi))),
                coverage_95=float(np.mean(np.abs(e) <= 1.96*scale)), average_interval_width_95=float(np.mean(3.92*scale)),
                scope='Entry-weighted predictive-head diagnostic; not a coverage guarantee or epistemic uncertainty estimate.')


def rebuild(rows, native, prediction):
    aware = refutations(native)
    panels, component_errors = {}, {}
    for panel in PANELS:
        ix = [i for i, row in enumerate(rows) if row['panel'] == panel]
        rr = [rows[i] for i in ix]
        dd = {k: v[ix] for k, v in native.items()}
        aa = {k: v[ix] for k, v in aware.items()}
        pred = prediction['margin_mean'][ix]
        panels[panel] = dict(complete_only=metrics(rr, dd, pred),
                             including_witnessed_refutations=metrics(rr, aa, pred),
                             uncertainty=uncertainty(dd, pred, prediction['margin_log_std'][ix]))
        for field in ('case', 'engine'):
            panels[panel]['by_'+field] = {}
            for value in sorted({r[field] for r in rr}):
                indices = [i for i, row in enumerate(rr) if row[field] == value]
                panels[panel]['by_'+field][value] = metrics([rr[i] for i in indices], {k: v[indices] for k, v in aa.items()}, pred[indices])
        component_errors[panel] = groups(rr, dd, pred)
    return panels, component_errors


def budget_check(receipts, reg, decision):
    config = reg['config']
    details = {}
    for arm in config['arms']:
        changes = []
        for seed in config['seeds']:
            curve = receipts[f'{arm}_{seed}']['curve']
            before = min(v['validation_component_mae'] for v in curve if 25 <= v['pass'] <= 27)
            after = min(v['validation_component_mae'] for v in curve if 28 <= v['pass'] <= 30)
            changes.append((before-after)/max(abs(before), 1e-12))
        details[arm] = dict(relative_changes=changes, median=float(np.median(changes)))
    extend = any(v['median'] >= .01 for v in details.values())
    compare(decision, dict(extend_all_to_100=extend, details=details, registration_sha256=sha(REG), test_opened=False))
    target = 100 if extend else 30
    for key, receipt in receipts.items():
        assert receipt['status'] == 'TARGET_BUDGET_COMPLETE' and receipt['completed_passes'] == target, key
        curve = receipt['curve']
        assert [v['pass'] for v in curve] == list(range(1, target+1)), key
        for v in curve:
            assert v['draws'] == math.ceil(reg['training_fixed_anchors']*v['pass']/config['trajectory_anchor_to_profile_exposure_ratio']), key
            assert all(math.isfinite(v[f]) for f in ('validation_component_mae', 'last_batch_loss', 'last_batch_unclipped_gradient_norm')), key
        selected = min(curve, key=lambda v: v['validation_component_mae'])
        assert receipt['best_pass'] == selected['pass'] and receipt['best_score'] == selected['validation_component_mae'], key
        assert receipt['draws'] == curve[-1]['draws'], key
    return target


def bootstrap(result, grouped, controls, config, configurations):
    keys = sorted(next(iter(grouped.values())))
    assert all(sorted(g) == keys for g in grouped.values()) and keys
    values = {arm: np.array([[grouped[f'{arm}_{s}'][k] for k in keys] for s in config['seeds']]) for arm in config['arms']}
    rng = np.random.default_rng(config['evaluation']['bootstrap_seed'])
    n = config['evaluation']['interval_bootstrap_draws']
    gd = rng.integers(len(keys), size=(n, len(keys)))
    sd = rng.integers(len(config['seeds']), size=(n, len(config['seeds'])))
    baselines = {name: np.array([errors[k] for k in keys]) for name, errors in controls.items()}
    summaries, differences = {}, {}
    for arm, value in values.items():
        samples = np.array([value[np.ix_(s, g)].mean() for s, g in zip(sd, gd)])
        summaries[arm] = dict(seed_mae=value.mean(1).tolist(), mean_mae=float(value.mean()),
                             interval_95=np.quantile(samples, [.025, .975]).tolist(), groups=len(keys), parameters=configurations[arm]['parameters'])
        for other, comparator in {**values, **baselines}.items():
            if other == arm:
                continue
            delta = value-comparator
            samples = np.array([delta[np.ix_(s, g)].mean() for s, g in zip(sd, gd)])
            differences[arm+'_minus_'+other] = dict(mean=float(delta.mean()), interval_95=np.quantile(samples, [.025, .975]).tolist(),
                scope='Exploratory paired retrospective MAE difference; negative favors first. No adjusted confirmatory superiority claim.')
    compare(result['summary'], summaries, 'summary')
    compare(result['paired_deltas'], differences, 'paired_deltas')


def verify():
    import torch
    from .lineage_direct_study_v1 import verify as verify_training
    assert not TARGET.exists(), 'Preserve prior audit'
    result = read(RESULT)
    assert result['status'] == 'COMPLETE', 'No partial evaluation credit'
    reg = verify_training()
    config = reg['config']
    evaluation_reg = REPORT/'LINEAGE_DIRECT_EVALUATION_REGISTRATION_V1.json'
    for path, digest in read(evaluation_reg)['sources'].items():
        assert sha(path) == digest, path
    assert result['evaluation_registration_sha256'] == sha(evaluation_reg)
    assert result['registration_sha256'] == sha(REG)
    freeze = read(OUT/'CHECKPOINT_FREEZE.json')
    assert freeze['status'] == 'FROZEN_BEFORE_TEST' and freeze['registration_sha256'] == sha(REG)
    assert result['checkpoint_freeze_sha256'] == sha(OUT/'CHECKPOINT_FREEZE.json')
    assert freeze['budget_decision_sha256'] == sha(OUT/'BUDGET_DECISION.json')
    expected = {f'{a}_{s}' for a in config['arms'] for s in config['seeds']}
    assert set(result['fits']) == set(freeze['models']) == expected and len(expected) == 20
    assert result['scientific_direct_fits_completed'] == 20
    rows = read(CONTROL/'rows.json')
    with np.load(CONTROL/'data.npz', allow_pickle=False) as z:
        native = {k: z[k] for k in ('y', 'complete', 'classified', 'supported', 'upper', 'upper_valid')}
    cache = BULK/'lineage_repair_data_v1/profile_cache_v2/archive'
    assert read(cache/'rows.json') == rows
    mapping = dict(y='margin', complete='margin_valid', classified='classification_valid', supported='support_label', upper='upper_bound', upper_valid='upper_bound_valid')
    cache_receipt = read(cache/'RECEIPT.json')
    for name, digest in cache_receipt['artifacts'].items():
        assert sha(cache/name) == digest, name
    for key, name in mapping.items():
        path = cache/f'target_{name}.npy'
        assert sha(path) == cache_receipt['artifacts'][path.name]
        values = np.load(path, mmap_mode='r', allow_pickle=False)
        np.testing.assert_array_equal(native[key], np.array([values[r['profile_index'], r['candidate_index']] for r in rows]))
    receipts, grouped, audit = {}, {}, {}
    allowed = np.load(cache/'train.npy', allow_pickle=False)
    schedules = {}
    for seed in config['seeds']:
        folder = BULK/'lineage_schedules_v1'/f'seed_{seed}'
        path = folder/'profiles.npy'
        assert sha(path) == read(folder/'SCHEDULE.json')['artifacts']['profiles.npy']
        schedule = np.load(path, mmap_mode='r', allow_pickle=False)
        assert len(schedule) == reg['maximum_profile_draws'] and allowed[schedule].all()
        schedules[seed] = sha(path)
    for key in sorted(expected):
        folder = OUT/'fits'/key
        stored = result['fits'][key]
        frozen = freeze['models'][key]
        receipt = read(folder/'FIT.json')
        assert sha(folder/'FIT.json') == frozen['fit_receipt_sha256']
        assert receipt['registration_sha256'] == sha(REG)
        assert receipt['arm'] == stored['arm'] and receipt['seed'] == stored['seed']
        assert key == f"{receipt['arm']}_{receipt['seed']}"
        assert receipt['schedule_sha256'] == schedules[receipt['seed']]
        for kind in ('best', 'last'):
            path = folder/(kind+'.pt')
            assert sha(path) == receipt[kind+'_sha256']
            payload = torch.load(path, map_location='cpu', weights_only=False)
            assert payload['registration_sha256'] == sha(REG)
            for field in ('arm', 'seed', 'config', 'best_pass', 'best_score'):
                assert payload[field] == receipt[field], (key, kind, field)
            assert all(torch.isfinite(v).all() for v in payload['model'].values())
            assert payload['completed_passes'] == (receipt['best_pass'] if kind == 'best' else receipt['completed_passes'])
            del payload
        assert receipt['best_sha256'] == stored['model_sha256'] == frozen['best_sha256']
        assert receipt['best_pass'] == stored['selected_pass'] == frozen['best_pass']
        assert receipt['best_score'] == stored['validation_mae']
        assert receipt['draws'] == frozen['draws'] and receipt['completed_passes'] == frozen['completed_passes']
        path = folder/'predictions.npz'
        assert sha(path) == stored['predictions_sha256'] and stored['reload_predictions_exact'] is True
        with np.load(path, allow_pickle=False) as z:
            prediction = dict(z)
        shapes = dict(margin_mean=(len(rows),), margin_log_std=(len(rows),), components=(len(rows), 23), event_logits=(len(rows), 17))
        assert set(prediction) == set(shapes)
        assert all(v.shape == shapes[k] and np.isfinite(v).all() for k, v in prediction.items())
        panels, errors = rebuild(rows, native, prediction)
        compare(stored['panels'], panels, key)
        compare(result['group_errors'][key], errors['retrospective_test'], key+'/groups')
        grouped[key] = errors['retrospective_test']
        receipts[key] = receipt
        audit[key] = dict(fit_sha256=sha(folder/'FIT.json'), predictions_sha256=sha(path), all_panels_rebuilt=True)
        print(json.dumps(dict(fit=key, saved_metrics_verified=True)), flush=True)
    target = budget_check(receipts, reg, read(OUT/'BUDGET_DECISION.json'))
    cf = read(OUT/'CONTROL_EVALUATION_FREEZE.json')
    assert cf['training_receipt_sha256'] == sha(CONTROL/'TRAINING.json')
    trained_controls = read(CONTROL/'TRAINING.json')
    assert cf['models'] == result['controls'] and set(cf['models']) == set(CONTROLS)
    ix = [i for i, r in enumerate(rows) if r['panel'] == 'retrospective_test']
    control_errors = {}
    for name in CONTROLS:
        record = cf['models'][name]
        assert record['model_sha256'] == trained_controls['models'][name]['model_sha256']
        assert record['model_sha256'] == sha(CONTROL/'models'/(name+'.joblib'))
        path = CONTROL/(name+'_predictions.npy')
        assert sha(path) == record['prediction_sha256'] and record['reload_exact'] is True
        prediction = np.load(path, allow_pickle=False)
        assert prediction.shape == (len(rows),) and np.isfinite(prediction).all()
        control_errors[name] = groups([rows[i] for i in ix], {k: v[ix] for k, v in native.items()}, prediction[ix])
    bootstrap(result, grouped, control_errors, config, reg['configurations'])
    dump(TARGET, dict(status='PASS_ALL_20_REPAIRED_DIRECT_SAVED_RESULTS_AND_BUDGETS',
        verified_scientific_direct_fits=20, full_mission_complete=False, completed_passes_each=target,
        results_sha256=sha(RESULT), registration_sha256=sha(REG), verifier_sha256=sha(Path(__file__)),
        fits=audit, actual_profile_draws_total=sum(r['draws'] for r in receipts.values()),
        equal_seed_schedule_hashes=schedules, independent_metrics_and_bootstrap=True,
        scope='Independent CPU reconstruction of saved metrics, budgets, selection and hashes. Exact neural reload was performed by the frozen evaluator; this audit does not independently rerun GPU inference. Retrospective native evidence only; no fresh-driving or objective benefit claim.'))


if __name__ == '__main__':
    verify()
