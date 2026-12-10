"""Fixed-checkpoint DEVELOPMENT selection, with prediction/reference separation.

This is a cached reference diagnostic, not physical execution, teacher release,
threshold tuning, or a final model comparison. All declared cells are retained.
"""
import collections
import math
import time
from .checked_teacher_interface_v1 import Candidate, WorldCheck, checked_teacher


def ordered(predictions, head):
    assert head in ('margin_mean', 'support_logits')
    assert predictions and all(math.isfinite(p[head]) for p in predictions.values())
    return sorted(predictions, key=lambda n: (-predictions[n][head], n))


def outcome(row, chosen, *, selection_checks, abstained=False):
    """Progress is conditional on qualified support, never a reward for failure."""
    entries = row['entries']
    supported = [e['worst_world_progress_m'] for e in entries.values()
                 if e['status'] == 'SUPPORTED']
    ceiling = max(supported) if supported else None
    e = entries[chosen] if chosen is not None else None
    status = e['status'] if e is not None else 'ABSTAINED'
    progress = e['worst_world_progress_m'] if status == 'SUPPORTED' else None
    gap = ceiling-progress if ceiling is not None and progress is not None else None
    assert gap is None or gap >= -1.e-9
    return dict(context=row['context'], base_group=row['base_group'], chosen=chosen,
                reference_status=status, abstained=abstained,
                supported_progress_m=progress, supported_bank_ceiling_m=ceiling,
                progress_gap_m=gap, selection_candidate_checks=selection_checks,
                evaluation_only_reference_lookups=int(selection_checks == 0 and chosen is not None))


def checked(row, predictions, head, mandatory, history_key, evidence_key):
    # This adapter is intentionally limited to the qualified motorway singleton.
    assert row['public_history_qualified']
    assert row['compatible_worlds'] == ['native_singleton_law']
    assert set(predictions) == set(row['entries'])
    candidates = [Candidate(n, row['entries'][n]['program_key'], predictions[n][head])
                  for n in sorted(predictions)]
    calls = []

    def lookup(name, world):
        start = time.perf_counter()
        e = row['entries'][name]
        assert set(e['progress_by_world_m']) == {world}
        calls.append((name, world))
        # Unresolved remains unresolved even when a numeric progress was logged.
        return WorldCheck(history_key, e['program_key'], world, e['status'],
                          e['status'] != 'UNRESOLVED', e['progress_by_world_m'][world],
                          evidence_key+'/'+row['context']+'/'+name,
                          lookup_wall_s=time.perf_counter()-start,
                          execution_kind='cached_reference')

    result = checked_teacher(candidates, lookup, history_key=history_key,
                             worlds=row['compatible_worlds'], mandatory=mandatory, budget=3)
    assert calls == [(n, 'native_singleton_law') for n in result['shortlist']]
    assert result['fresh_world_checks'] == 0 and result['candidate_checks'] == 3
    chosen = min(result['preferred']) if result['preferred'] else None
    return outcome(row, chosen, selection_checks=3, abstained=result['abstained']), result


def summarize(rows):
    groups = collections.defaultdict(list)
    for r in rows:
        if r['progress_gap_m'] is not None:
            groups[r['base_group']].append(r['progress_gap_m'])
    means = {g: math.fsum(v)/len(v) for g, v in sorted(groups.items())}
    return dict(contexts=len(rows), independent_base_groups=len({r['base_group'] for r in rows}),
                statuses=dict(sorted(collections.Counter(r['reference_status'] for r in rows).items())),
                chosen_counts=dict(sorted(collections.Counter(r['chosen'] or '(abstained)' for r in rows).items())),
                supported_contexts=sum(r['reference_status'] == 'SUPPORTED' for r in rows),
                abstained_contexts=sum(r['abstained'] for r in rows),
                positive_progress_gap_contexts=sum(r['progress_gap_m'] is not None and r['progress_gap_m'] > 1.e-6 for r in rows),
                conditional_group_mean_progress_gap_m=math.fsum(means.values())/len(means) if means else None,
                conditional_per_group_progress_gap_m=means,
                selection_candidate_checks=sum(r['selection_candidate_checks'] for r in rows),
                evaluation_only_reference_lookups=sum(r['evaluation_only_reference_lookups'] for r in rows))
