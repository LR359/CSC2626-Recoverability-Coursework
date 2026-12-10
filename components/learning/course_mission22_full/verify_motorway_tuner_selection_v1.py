"""Independently reduce every saved choice and recompute seven-policy heads."""
import collections
import math
from pathlib import Path
import time
import numpy as np
import torch
from .common import BULK, REPORT, dump, sha
from .course_core_preflight import read
from .course_family_development_v1 import FamilyDevelopmentReferences
from .course_anchored_world_v1 import CourseAnchoredWorld
from .course_tensor_encoder_v1 import policy_vector


def main():
    out = BULK/'motorway_tuner_selection_v1'
    path = REPORT/'MOTORWAY_TUNER_SELECTION_V1.json'; result = read(path)
    reg = read(REPORT/'MOTORWAY_TUNER_SELECTION_REGISTRATION_V1.json')
    target = REPORT/'MOTORWAY_TUNER_SELECTION_READBACK_V1.json'; assert not target.exists()
    assert result['status'] == 'COMPLETE_SEVEN_POLICY_TUNER_SELECTION_REQUIRES_READBACK'
    for p, h in {**result['sources'], **result['artifacts']}.items(): assert sha(p) == h, p
    assert sha(REPORT/'MOTORWAY_TUNER_SELECTION_REGISTRATION_V1.json') == result['registration_sha256']
    scores = read(out/'predictions.json'); cells = read(out/'selection_rows.json')
    ledgers = read(out/'checked_ledgers.json')
    bank = {r['context']: r for r in read(REPORT/'COMPLETE_SUCCESSOR_CONTROL_ANALYSIS_V1.json')['records']
            if r['family'] == 'motorway'}
    reader = FamilyDevelopmentReferences('motorway'); links = reader.linked['links']; profiles = reader.table['profiles']
    prior_reg = read(REPORT/'COMPLETE_MOTORWAY_TUNER_DEVELOPMENT_REGISTRATION_V1.json')
    mapping = {int(k): v for k, v in prior_reg['prefix_pairs'].items()}
    candidates = {c['name']: c for c in read(BULK/'causal_parameter_profiles_v1/SUCCESSOR_CANDIDATES.json')['motorway']}
    names = reg['candidate_order']
    with np.load(out/'observed_features.npz', allow_pickle=False) as z:
        observed = {int(k[7:]): z[k].copy() for k in z.files}
    with np.load(BULK/'complete_motorway_tuner_development_v1/final_features.npz', allow_pickle=False) as z:
        imagined = {int(k[4:]): z[k][:, 0, :].copy() for k in z.files}
    torch.set_num_threads(2); torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision('highest')
    norm = read(BULK/'course_joint_normalizer_v1/normalizer.json')
    saved = torch.load(BULK/'course_joint_campaign_v1/fits/tune_motorway_s11_O00_lr0.0001/pass_010.pt',
                       map_location='cpu', weights_only=False)
    model = CourseAnchoredWorld(norm, width=464, latent=64).eval(); model.load_state_dict(saved['model']); del saved
    descriptors = torch.tensor(np.stack([policy_vector(candidates[n]['program'], True) for n in names])[None])
    error = 0.; scalars = 0
    with torch.no_grad():
        for i, l in enumerate(links):
            context = l['successor_profile']; p = profiles[l['successor_profile_index']]
            row = bank[context]
            assert p['history']['public_history_sha256'] == l['successor_history']['public_history_sha256']
            assert row['public_history_qualified'] and row['query_s'] == p['history']['query_s']
            for entry in p['entries']:
                e = row['entries'][entry['policy_name']]
                assert entry['program_key'] == e['program_key'] and entry['status'] == e['status']
            fs = dict(no_propagation=observed[l['initial_profile_index']],
                      observed_successor=observed[l['successor_profile_index']],
                      imagined_successor=imagined[i], swapped_prefix=imagined[mapping[i]])
            for mode, f in fs.items():
                head = model.recovery(torch.from_numpy(f), descriptors)
                for j, n in enumerate(names):
                    for h, v in head.items():
                        delta = abs(float(v[0, j])-scores[context][mode][n][h]); error = max(error, delta)
                        assert delta <= reg['diagnostic_head_tolerance']; scalars += 1
            for cell, rows in cells.items():
                record = rows[i]; assert record['context'] == context and record['base_group'] == row['base_group']
                if cell.startswith('control/'):
                    if cell == 'control/fixed/raw': expected = reg['frozen_train_fixed'][0]; chosen_checks = []
                    else:
                        m = cell.rsplit('/', 1)[-1]
                        if m == 'unrestricted': chosen_checks = reg['frozen_train_static_three']; m = 'B_g06'
                        else: chosen_checks = reg['train_selected_constrained_shortlists'][m]
                        feasible = [n for n in chosen_checks if row['entries'][n]['status'] == 'SUPPORTED']
                        expected = min(feasible, key=lambda n: (-row['entries'][n]['worst_world_progress_m'], n)) if feasible else None
                else:
                    mode, head, kind, *rest = cell.split('/')
                    ordered = sorted(scores[context][mode], key=lambda n: (-scores[context][mode][n][head], n))
                    if kind == 'raw': expected = ordered[0]; chosen_checks = []
                    else:
                        m = rest[0]; chosen_checks = [n for n in ordered if n != m][:2]+[m]
                        feasible = [n for n in chosen_checks if row['entries'][n]['status'] == 'SUPPORTED']
                        expected = min(feasible, key=lambda n: (-row['entries'][n]['worst_world_progress_m'], n)) if feasible else None
                assert record['chosen'] == expected
                assert record['selection_candidate_checks'] == len(chosen_checks)
                if chosen_checks:
                    ledger = ledgers[cell+'/'+str(i)]
                    assert set(ledger['shortlist']) == set(chosen_checks) and ledger['mandatory'] == m
                    assert ledger['candidate_world_checks'] == ledger['cached_world_checks'] == 3
                    assert ledger['fresh_world_checks'] == ledger['missing_world_checks'] == 0
                    assert ledger['history_key'] == p['history']['public_history_sha256']
                    assert ledger['costs']['reference_wall_s']['complete_total'] is None
                    assert ledger['costs']['lookup_wall_s']['measured_checks'] == 3
                    for item in ledger['checked']:
                        e = row['entries'][item['name']]
                        assert item['status'] == e['status'] and item['program_key'] == e['program_key']
                        assert len(item['worlds']) == 1
                        w = item['worlds'][0]
                        assert w['world'] == 'native_singleton_law' and w['history_key'] == ledger['history_key']
                        assert w['progress_m'] == e['worst_world_progress_m']
                    positive = [n for n, v in ledger['target_distribution'].items() if v > 0.]
                    assert set(positive) == set(ledger['preferred'])
                    assert all(row['entries'][n]['status'] == 'SUPPORTED' for n in positive)
                status = row['entries'][expected]['status'] if expected else 'ABSTAINED'
                assert record['reference_status'] == status and record['abstained'] == (expected is None)
                ceiling = max(e['worst_world_progress_m'] for e in row['entries'].values() if e['status'] == 'SUPPORTED')
                progress = row['entries'][expected]['worst_world_progress_m'] if status == 'SUPPORTED' else None
                assert record['supported_progress_m'] == progress
                assert record['progress_gap_m'] == (ceiling-progress if progress is not None else None)
    for cell, rows in cells.items():
        metric = result['metrics'][cell]; groups = collections.defaultdict(list)
        for row in rows:
            if row['progress_gap_m'] is not None: groups[row['base_group']].append(row['progress_gap_m'])
        means = {g: math.fsum(v)/len(v) for g, v in groups.items()}
        assert metric['statuses'] == dict(collections.Counter(r['reference_status'] for r in rows))
        assert metric['chosen_counts'] == dict(collections.Counter(r['chosen'] or '(abstained)' for r in rows))
        assert metric['conditional_per_group_progress_gap_m'] == means
        assert metric['conditional_group_mean_progress_gap_m'] == (math.fsum(means.values())/len(means) if means else None)
        assert metric['supported_contexts'] == sum(r['reference_status'] == 'SUPPORTED' for r in rows)
        assert metric['selection_candidate_checks'] == sum(r['selection_candidate_checks'] for r in rows)
        assert metric['positive_progress_gap_contexts'] == sum(r['progress_gap_m'] is not None and r['progress_gap_m'] > 1.e-6 for r in rows)
        assert metric['evaluation_only_reference_lookups'] == sum(r['evaluation_only_reference_lookups'] for r in rows)
    assert len(cells) == 28 and len(ledgers) == 19*64
    assert sum(l['candidate_world_checks'] for l in ledgers.values()) == result['charged_cached_selection_world_checks'] == 3648
    assert result['raw_evaluation_only_lookups'] == 576
    reader.verify()
    dump(target, dict(status='PASS_COMPLETE_TUNER_SELECTION_HEADS_BINDINGS_CHOICES_COSTS_AND_METRICS',
         sources={str(p): sha(p) for p in [path, Path(__file__), REPORT/'MOTORWAY_TUNER_SELECTION_REGISTRATION_V1.json']},
         artifacts_verified=result['artifacts'], selection_cells=28, context_choices=28*64,
         checked_ledgers=19*64, charged_cached_world_checks=3648, raw_evaluation_only_lookups=576,
         cpu_head_scalars_verified=scalars, maximum_cpu_head_error=error,
         unresolved_reference_entries=result['reference_candidate_statuses'].get('UNRESOLVED', 0),
         fresh_physical_executions=0, scientific_fit_credit=0, training_release=False,
         confirmation_accessed=False, created_unix=time.time()))
    print('PASS', target, 'CPU error', error, 'scalars', scalars, flush=True)


if __name__ == '__main__': main()
