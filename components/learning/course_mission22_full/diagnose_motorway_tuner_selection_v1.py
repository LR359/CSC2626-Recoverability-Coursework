"""All 64 motorway DEVELOPMENT queries, seven policies, one frozen tuner.

Reuses the saved causal paths; only expands policy readout. No new training,
causal rollout, physical drive, selected teacher or confirmation access.
"""
import collections
import copy
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
import torch
from .common import ROOT, BULK, REPORT, dump, sha
from .course_core_preflight import read
from .course_family_development_v1 import FamilyDevelopmentReferences
from .course_anchored_world_v1 import CourseAnchoredWorld
from .course_tensor_encoder_v1 import policy_vector
from .course_public_history_v1 import digest
from .course_successor_controls_v1 import rank as control_rank
from .matched_prefix_diagnostic_v1 import prefix_pairs
from .development_selection_diagnostic_v1 import ordered, outcome, checked, summarize

OUT = BULK/'motorway_tuner_selection_v1'
REG = REPORT/'MOTORWAY_TUNER_SELECTION_REGISTRATION_V1.json'
TARGET = REPORT/'MOTORWAY_TUNER_SELECTION_V1.json'
MODES = ('no_propagation', 'imagined_successor', 'observed_successor', 'swapped_prefix')
HEADS = ('margin_mean', 'support_logits')
MANDATORY = ('B', 'B_g06')


@torch.no_grad()
def main():
    assert not OUT.exists() and not REG.exists() and not TARGET.exists()
    disk = shutil.disk_usage(BULK)
    assert disk.free-32*2**20 >= disk.total*.2
    free, cap = map(float, subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free,power.limit',
                   '--format=csv,noheader,nounits'], text=True).strip().split(','))
    assert free >= 8192 and cap == 450.
    reader = FamilyDevelopmentReferences('motorway')
    profiles = reader.table['profiles']; links = reader.linked['links']
    mapping = prefix_pairs(profiles, links)
    previous = BULK/'complete_motorway_tuner_development_v1'
    old = read(previous/'evaluation.json')
    old_report = REPORT/'COMPLETE_MOTORWAY_TUNER_DEVELOPMENT_V1.json'
    old_receipt = read(old_report)
    for p, h in old_receipt['artifacts'].items(): assert sha(p) == h
    assert all(p['complete'] for p in old['paths']) and len(links) == 64
    cp = BULK/'course_joint_campaign_v1/fits/tune_motorway_s11_O00_lr0.0001/pass_010.pt'
    norm = BULK/'course_joint_normalizer_v1/normalizer.json'
    assert sha(cp) == old_receipt['sources'][str(cp)] and sha(norm) == old_receipt['sources'][str(norm)]
    candidate_path = BULK/'causal_parameter_profiles_v1/SUCCESSOR_CANDIDATES.json'
    candidates = read(candidate_path)['motorway']
    assert len(candidates) == 7 and all(digest(c['program']) == c['program_key'] for c in candidates)
    candidates = {c['name']: c for c in candidates}
    train_path = REPORT/'COMPLETE_SUCCESSOR_TRAIN_CONTROLS_V1.json'
    train = read(train_path)
    # Selection uses only the already frozen TRAIN alternatives, never DEV outputs.
    choices = {m: min([a for a in train['all_alternatives']['motorway']['static_three']
                      if m in a['candidates']], key=control_rank)['candidates'] for m in MANDATORY}
    fixed = train['controls']['motorway']['fixed']['candidates']
    static = train['controls']['motorway']['static_three']['candidates']
    assert len(fixed) == 1 and 'B_g06' in static
    dev_path = REPORT/'COMPLETE_SUCCESSOR_CONTROL_ANALYSIS_V1.json'
    verification = REPORT/'COMPLETE_SUCCESSOR_CONTROL_ANALYSIS_VERIFICATION_V1.json'
    vr = read(verification)
    assert vr['status'] == 'PASS_ALL_3584_REFERENCES_AND_COMPLETE_STRONG_SUCCESSOR_CONTROLS'
    for p, h in vr['sources'].items(): assert sha(p) == h
    bank = {r['context']: r for r in read(dev_path)['records'] if r['family'] == 'motorway'}
    assert set(bank) == {l['successor_profile'] for l in links}
    for row in bank.values():
        assert row['compatible_worlds'] == ['native_singleton_law'] and row['public_history_qualified']
        assert set(row['entries']) == set(candidates)
        assert all(e['program_key'] == candidates[n]['program_key'] for n, e in row['entries'].items())
    names = [e['policy_name'] for e in profiles[links[0]['successor_profile_index']]['entries']]
    names += sorted(set(candidates)-set(names))
    sources = dict(reader.freeze)
    for p in [Path(__file__), ROOT/'course_mission22_full/development_selection_diagnostic_v1.py',
              ROOT/'course_mission22_full/checked_teacher_interface_v1.py',
              ROOT/'course_successor_learning/teacher_check.py',
              ROOT/'tests/test_mission22_development_selection_diagnostic.py',
              ROOT/'course_mission22_full/verify_motorway_tuner_selection_v1.py',
              cp, norm, candidate_path, train_path, dev_path, verification, old_report,
              REPORT/'COMPLETE_MOTORWAY_TUNER_READBACK_V1.json',
              previous/'evaluation.json', previous/'final_features.npz']:
        sources[str(p)] = sha(p)
    OUT.mkdir()
    dump(REG, dict(status='REGISTERED_COMPLETE_SEVEN_POLICY_TUNER_SELECTION_DIAGNOSTIC', sources=sources,
         contexts=64, base_groups=8, candidate_count=7, modes=MODES, ranking_heads=HEADS,
         mandatory_candidates=MANDATORY, candidate_order=names, frozen_train_fixed=fixed,
         frozen_train_static_three=static, train_selected_constrained_shortlists=choices,
         mandatory_rule_selected=None, raw_rule='Maximum predicted ranking head, lexical tie; no tuned acceptance gate; zero selection checks.',
         checked_rule='Two highest ranked non-mandatory candidates plus mandatory, all three charged; select only verified support by maximum worst-world progress; zero tolerance, lexical executed-choice tie.',
         reference_access='Save and hash complete prediction bank before selection reference lookups.',
         known_development_panel=True, final_teacher_release=False, diagnostic_head_tolerance=1.e-5,
         invalid_rule='Preserve invalid paths as ineligible; this already qualified source contains 64 complete paths.',
         unknown_rule='Preserve UNRESOLVED; never promote progress or missing margins to support.',
         cost_rule='Cached lookup wall time measured; historical reference runtime unavailable, not zero. Raw ex-post scoring lookups are evaluation-only.',
         additional_causal_rollouts=0, fresh_physical_executions=0, scientific_fit_credit=0,
         training_release=False, confirmation_accessed=False, power_cap_w=450, storage_reserve_mib=32,
         created_unix=time.time()))
    start = time.monotonic()
    try:
        torch.set_num_threads(2); torch.backends.mha.set_fastpath_enabled(False)
        torch.set_float32_matmul_precision('highest')
        torch.cuda.set_per_process_memory_fraction(2.5*2**30/torch.cuda.get_device_properties(0).total_memory)
        normalizer = read(norm); saved = torch.load(cp, map_location='cpu', weights_only=False)
        model = CourseAnchoredWorld(normalizer, width=464, latent=64).cuda().eval()
        model.load_state_dict(saved['model'])
        descriptors = torch.tensor(np.stack([policy_vector(candidates[n]['program'], True) for n in names])[None], device='cuda')
        observed = {}; features_saved = {}; predictions = {}
        cpu_rng = torch.get_rng_state().clone(); gpu_rng = torch.cuda.get_rng_state().clone()
        for i, p in enumerate(profiles):
            history, _ = reader.observed_inputs([i], normalizer, 'cuda')
            f = model.encode(history, sample=False)['features']
            observed[i] = f
            features_saved[f'profile{i:03d}'] = f.cpu().numpy()
        with np.load(previous/'final_features.npz', allow_pickle=False) as z:
            imagined = {i: torch.from_numpy(z[f'link{i:03d}'][:, 0, :]).cuda() for i in range(64)}
        for i, l in enumerate(links):
            context = l['successor_profile']; predictions[context] = {}
            fs = dict(no_propagation=observed[l['initial_profile_index']],
                      observed_successor=observed[l['successor_profile_index']],
                      imagined_successor=imagined[i], swapped_prefix=imagined[mapping[i]])
            for mode, f in fs.items():
                heads = model.recovery(f, descriptors)
                assert all(bool(torch.isfinite(v).all()) for v in heads.values())
                predictions[context][mode] = {n: {h: float(v[0, j]) for h, v in heads.items()} for j, n in enumerate(names)}
            if (i+1) % 16 == 0: print('SEVEN_POLICY_READOUTS', i+1, 64, flush=True)
        assert torch.equal(cpu_rng, torch.get_rng_state()) and torch.equal(gpu_rng, torch.cuda.get_rng_state())
        assert all(torch.equal(v.cpu(), saved['model'][n]) for n, v in model.state_dict().items())
        parity = 0.; compared = 0
        for row in old['rows']:
            if row['mode'] not in MODES: continue
            got = predictions[row['profile']][row['mode']][row['policy_name']]
            for h, v in row['prediction'].items():
                parity = max(parity, abs(v-got[h])); assert abs(v-got[h]) <= 1.e-5; compared += 1
            assert (got['support_logits'] >= 0.) == row['accepted']
        pp = OUT/'predictions.json'; dump(pp, predictions)
        fp = OUT/'observed_features.npz'; np.savez_compressed(fp, **features_saved)
        prediction_hash = sha(pp)
        cells = collections.defaultdict(list); ledgers = {}
        evidence_key = sha(dev_path)
        for i, l in enumerate(links):
            row = bank[l['successor_profile']]
            hk = profiles[l['successor_profile_index']]['history']['public_history_sha256']
            for mode in MODES:
                pred = predictions[row['context']][mode]
                for head in HEADS:
                    stem = mode+'/'+head
                    cells[stem+'/raw'].append(outcome(row, ordered(pred, head)[0], selection_checks=0))
                    for m in MANDATORY:
                        name = stem+'/checked/'+m
                        result, ledger = checked(row, pred, head, m, hk, evidence_key)
                        cells[name].append(result); ledgers[name+'/'+str(i)] = ledger
            cells['control/fixed/raw'].append(outcome(row, fixed[0], selection_checks=0))
            controls = [('control/static_three/unrestricted', static, 'B_g06')]
            controls += [('control/static_three/mandatory/'+m, choices[m], m) for m in MANDATORY]
            for name, chosen, m in controls:
                pred = {n: dict(margin_mean=float(n in chosen)) for n in names}
                result, ledger = checked(row, pred, 'margin_mean', m, hk, evidence_key)
                assert set(ledger['shortlist']) == set(chosen)
                cells[name].append(result); ledgers[name+'/'+str(i)] = ledger
        assert len(cells) == 28 and all(len(v) == 64 for v in cells.values())
        lp = OUT/'checked_ledgers.json'; dump(lp, ledgers)
        rp = OUT/'selection_rows.json'; dump(rp, cells)
        assert sha(pp) == prediction_hash
        reader.verify()
        for p, h in sources.items(): assert sha(p) == h, p
        metrics = {name: summarize(rows) for name, rows in sorted(cells.items())}
        statuses = dict(collections.Counter(e['status'] for r in bank.values() for e in r['entries'].values()))
        dump(TARGET, dict(status='COMPLETE_SEVEN_POLICY_TUNER_SELECTION_REQUIRES_READBACK', sources=sources,
             registration_sha256=sha(REG), artifacts={str(p): sha(p) for p in [pp, fp, lp, rp]},
             metrics=metrics, reference_candidate_statuses=statuses, original_six_policy_scalars_compared=compared,
             maximum_six_policy_head_difference=parity, original_acceptance_decisions_unchanged=True,
             candidate_count=7, contexts=64, independent_base_groups=8, cells=len(cells),
             charged_cached_selection_world_checks=sum(v['candidate_world_checks'] for v in ledgers.values()),
             raw_evaluation_only_lookups=sum(m['evaluation_only_reference_lookups'] for m in metrics.values()),
             predictive_modes_use_actual_successor_history=False,
             observed_successor_mode='Separate actual-observation diagnostic, not causal imagination.',
             model_state_unchanged=True, caller_rng_unchanged=True, mandatory_rule_selected=None,
             additional_causal_rollouts=0, fresh_physical_executions=0, final_teacher_release=False,
             scientific_fit_credit=0, training_release=False, confirmation_accessed=False,
             elapsed_s=time.monotonic()-start, created_unix=time.time(),
             scope='One unselected O00 tuning checkpoint, known DEVELOPMENT panel and cached finite-bank references. No objective attribution, independent confirmation or executed-student claim.'))
        for name, m in metrics.items():
            print(name, m['statuses'], 'gap', m['conditional_group_mean_progress_gap_m'], 'choices', m['chosen_counts'], flush=True)
    except BaseException as exc:
        dump(OUT/'FAILED.json', dict(error=repr(exc))); raise


if __name__ == '__main__': main()
