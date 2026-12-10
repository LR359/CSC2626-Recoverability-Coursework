"""Explicit-panel prediction and selection for the repaired native archive."""
import collections
import numpy as np
import torch


def panel_indices(cache, panel):
    if panel not in cache.panel_names:
        raise ValueError('Unknown candidate panel')
    return np.array(sorted({r['profile_index'] for r in cache.rows if r['panel'] == panel}), np.int64)


@torch.no_grad()
def predict_profiles(model, cache, indices, batch_size):
    if not len(indices):
        raise ValueError('Cannot evaluate an empty cohort')
    was_training = model.training
    model.eval()
    outputs = collections.defaultdict(list)
    try:
        for start in range(0, len(indices), batch_size):
            obs, policies, *_ = cache.evaluation_batch(indices[start:start+batch_size], model.config.arm)
            prediction = model(obs, policies, sample=False)['recovery']
            for key in ['margin_mean', 'margin_log_std', 'components', 'event_logits']:
                outputs[key].append(prediction[key].float().cpu().numpy())
    finally:
        model.train(was_training)
    result = {k: np.concatenate(v) for k, v in outputs.items()}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError('Nonfinite evaluation prediction')
    return result


def validation_mae(model, cache, settings):
    ids = panel_indices(cache, 'validation')
    prediction = predict_profiles(model, cache, ids, settings['evaluation_batch_size'])['margin_mean']
    at = torch.as_tensor(ids, device=cache.device)
    y = cache.arrays['target_margin'].index_select(0, at).cpu().numpy()
    known = (cache.arrays['target_margin_valid'].index_select(0, at)
             & cache.arrays['candidate_valid'].index_select(0, at)
             & cache.panel_mask(ids, 'validation')).cpu().numpy()
    clusters = collections.defaultdict(list)
    for row, i in enumerate(ids):
        if known[row].any():
            clusters[cache.profiles[i]['component_id']].append(
                float(np.abs(prediction[row] - y[row])[known[row]].mean()))
    if not clusters:
        raise ValueError('No resolved validation groups for checkpoint selection')
    return float(np.mean([np.mean(v) for v in clusters.values()]))
