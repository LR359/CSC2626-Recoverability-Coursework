"""TRAIN-only shortlist baselines with causal features and a common checker."""
import itertools
import numpy as np
from course_post_action_learning.selection import checked


def best_fixed(profiles, actions):
    """Optimize supported coverage, then progress; never treat unknown as safe."""
    options = []
    for pair in itertools.combinations(sorted(a for a in actions if a != 'B'), 2):
        candidates = list(pair) + ['B']
        results = [checked(p, candidates) for p in profiles]
        values = [r['progress_m'] for r in results if r['supported']]
        score = (-len(values), -float(np.mean(values)) if values else 0., pair)
        options.append((score, candidates))
    return min(options)[1]


def training_score(profiles, proposals):
    values = [checked(p, c) for p, c in zip(profiles, proposals)]
    good = [r['progress_m'] for r in values if r['supported']]
    return (-len(good), -float(np.mean(good)) if good else 0.)


def fit(profiles, actions):
    assert profiles and all(p['split'] == 'train' for p in profiles)
    x = np.asarray([p['public_features'] for p in profiles], dtype=float)
    assert np.isfinite(x).all()
    fixed = best_fixed(profiles, actions)
    # One observable threshold, at least four training profiles per leaf.
    best = (training_score(profiles, [fixed] * len(profiles)), -1, 0.)
    rule = {'feature': None, 'left': fixed, 'right': fixed}
    for feature in range(x.shape[1]):
        for threshold in np.unique(np.quantile(x[:, feature], [.25, .5, .75])):
            left = x[:, feature] <= threshold
            if min(int(left.sum()), int((~left).sum())) < 4:
                continue
            a = best_fixed([p for p, flag in zip(profiles, left) if flag], actions)
            b = best_fixed([p for p, flag in zip(profiles, left) if not flag], actions)
            score = (training_score(profiles, [a if flag else b for flag in left]), feature, float(threshold))
            if score < best:
                best = score
                rule = dict(feature=feature, threshold=float(threshold), left=a, right=b)
    return dict(fixed=fixed, rule=rule, mean=x.mean(0).tolist(),
                scale=np.maximum(x.std(0), .01).tolist(),
                train_x=x.tolist(), train_ids=[p['id'] for p in profiles],
                train_candidates=[best_fixed([p], actions) for p in profiles])


def propose(model, profile, method):
    if method == 'fixed':
        return model['fixed']
    x = np.asarray(profile['public_features'])
    if method == 'rule':
        r = model['rule']
        return r['left'] if r['feature'] is None or x[r['feature']] <= r['threshold'] else r['right']
    assert method == 'nearest'
    # TRAIN statistics only. Missing tracks retain the public feature masks.
    distances = np.mean(((np.asarray(model['train_x']) - x) / np.asarray(model['scale'])) ** 2, axis=1)
    return model['train_candidates'][int(np.argmin(distances))]


def summarize(profiles, model, actions):
    rows = []
    for p in profiles:
        oracle = checked(p, actions)
        complete = all(o['qualified'] for o in p['outcomes'])
        results = {}
        for method in ['fixed', 'rule', 'nearest']:
            r = checked(p, propose(model, p, method))
            r['regret_m'] = oracle['progress_m'] - r['progress_m'] if complete and oracle['supported'] and r['supported'] else None
            results[method] = r
        rows.append(dict(id=p['id'], group=p['group'], complete=complete, oracle=oracle, methods=results))
    summaries = {}
    for method in ['fixed', 'rule', 'nearest']:
        values = [r['methods'][method] for r in rows]
        summaries[method] = dict(assigned=len(rows), supported=sum(r['supported'] for r in values),
            common_resolved_progress_regret_m=float(np.mean([r['regret_m'] for r in values if r['regret_m'] is not None])) if any(r['regret_m'] is not None for r in values) else None,
            regret_states_above_1m=sum(r['regret_m'] is not None and r['regret_m'] > 1. for r in values),
            group_regret={g:float(np.mean([r['methods'][method]['regret_m'] for r in rows if r['group']==g and r['methods'][method]['regret_m'] is not None]))
                          for g in sorted({r['group'] for r in rows}) if any(r['group']==g and r['methods'][method]['regret_m'] is not None for r in rows)},
            abstentions=sum(not r['supported'] for r in values))
    return dict(rows=rows, summary=summaries)
