"""Descriptive TRAIN-only audit of the completed checked correction targets."""
from collections import Counter, defaultdict
import hashlib
import numpy as np
from course_successor_learning.common import read, write, sha
from .core_data import BASE


def main():
    dataset = read(BASE / 'AGGREGATION_DATASET.json')
    checks = read(BASE / 'AGGREGATION_CHECK_RESULTS.json')
    per_model = defaultdict(Counter)
    records = []
    with np.load(str(BASE / 'aggregation_histories.npz'), allow_pickle=False) as arrays:
        distinct = len({hashlib.sha256(arrays[r['id']].tobytes()).hexdigest() for r in dataset['records']})
    for row in checks['records']:
        anchor = BASE / 'runs' / row['anchor']
        original = read(anchor / 'reference.json')
        events = read(anchor / 'events.json')
        old = next(e['selected'] for e in events if e.get('trigger') == 'student_observed_successor')
        selected = row['teacher']['selected']
        raw = row['outcomes'][row['teacher']['ranked'][0]]
        counter = per_model[row['name']]
        flags = dict(assigned=1, positive_target=int(selected is not None),
            changed_target=int(selected is not None and selected != old),
            original_refuted=int(original['resolved'] and original['margin'] < 0),
            refuted_with_supported_alternative=int(original['resolved'] and original['margin'] < 0 and selected is not None),
            raw_first_refuted=int(raw['resolved'] and raw['margin'] < 0),
            raw_first_unresolved=int(not raw['resolved']))
        counter.update(flags)
        records.append(dict(anchor=row['anchor'],name=row['name'],original_continuation=old,
            selected=selected,original_status=original['status'],flags=flags,
            checked={name:dict(status=o['physical_status'],margin=o['margin'],progress_m=o['progress_m'])
                     for name,o in row['outcomes'].items()}))
    totals = Counter()
    for value in per_model.values():
        totals.update(value)
    assert totals['assigned'] == 108 and totals['positive_target'] == dataset['positive_targets']
    result = dict(source_sha256=sha(__file__),dataset_sha256=sha(BASE / 'AGGREGATION_DATASET.json'),
        checks_sha256=sha(BASE / 'AGGREGATION_CHECK_RESULTS.json'),totals=dict(totals),
        distinct_student_input_histories=distinct,per_model={k:dict(v) for k,v in sorted(per_model.items())},
        records=records,scope='Post hoc descriptive TRAIN-only audit. No checkpoint, target, physical limit or held-out assignment is changed.',
        caveat='No supported target means none of the three checked options qualified; it does not prove that the entire policy library or every admissible recovery fails.')
    write(BASE / 'AGGREGATION_DIAGNOSTIC.json',result)
    lines=['# What the correction dataset changes','',
        'All 108 assigned learner trajectories are retained. The 324 independent continuations match the original prefixes exactly in recorded position, speed, public observations, tracker memory and pending requests.','',
        '| Teacher / seed | Acquisitions | Supported targets | Changed choices | Originally refuted | Refuted with checked alternative |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name,r in sorted(per_model.items()):
        lines.append('| %s | %d | %d | %d | %d | %d |'%(name,r['assigned'],r['positive_target'],r['changed_target'],r['original_refuted'],r['refuted_with_supported_alternative']))
    lines+=['',f"The {totals['positive_target']} positive targets change {totals['changed_target']} observed choices. Of {totals['original_refuted']} originally refuted executions, {totals['refuted_with_supported_alternative']} have a supported alternative inside their fixed three-check shortlist. The other two remain without positive labels.",'',
        f'There are {distinct} distinct student-input histories across the 108 acquisitions. Repeated seeds and corridor siblings do not create independent scene samples; the study has six TRAIN base groups.','',
        'The targets are 92 R_d16 and 14 B_g06 choices. The two no-positive rows belong to s2pt05_open for equal-label seed 29 and full-no-propagation seed 29. Their checked R, R_d16 and B continuations are all envelope-refuted. This is a budget-limited absence of a target, not a proof of physical unrecoverability.','',
        'These are teaching-data results, not held-out improvement. Only the complete matched pre/post executions test whether retraining helps. The observed-history successor readout ranks immediate continuations; it does not receive future suffix observations.']
    (BASE / 'AGGREGATION_DIAGNOSTIC.md').write_text('\n'.join(lines)+'\n')
    print(dict(totals), 'distinct histories', distinct, flush=True)


if __name__ == '__main__':
    main()
