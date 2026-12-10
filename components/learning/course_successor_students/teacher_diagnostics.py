"""Development-only teacher opportunity costs; never substitutes for TEST results."""
import collections
import numpy as np
from course_successor_learning.common import read, write, sha
from .core_data import BASE


def main():
    source = BASE / 'CORE_DATASET.json'
    data = read(source)
    records = []
    for context in data['records']:
        outcomes = context['outcomes']
        reference = outcomes.get(context['reference'])
        for name, teacher in context['teachers'].items():
            selected = outcomes.get(teacher['selected'])
            raw = teacher['raw_top_candidate']
            checked = {r['plan'] for r in teacher['checked']}
            assert len(checked) == 3 and 'cue/B' in checked
            if selected:
                assert selected['resolved'] and selected['margin'] >= 0
            gap = reference['progress_m'] - selected['progress_m'] if selected and reference else None
            # The registered 0.1 m progress tie rule can prefer braking.
            assert gap is None or gap >= -.100001
            records.append(dict(context=context['context'], group=context['group'], split=context['split'], name=name,
                raw_supported=bool(raw['resolved'] and raw['margin'] >= 0), raw_unknown=not raw['resolved'],
                selected=teacher['selected'], reference=context['reference'], reference_in_shortlist=context['reference'] in checked,
                checked=len(checked), selected_progress_m=None if selected is None else selected['progress_m'],
                reference_progress_m=None if reference is None else reference['progress_m'], opportunity_gap_m=gap,
                selected_margin=None if selected is None else selected['margin']))
    tables = {}
    for split in ['train', 'validation']:
        tables[split] = {}
        for name in sorted({r['name'] for r in records}):
            rows = [r for r in records if r['split'] == split and r['name'] == name]
            gaps = [r['opportunity_gap_m'] for r in rows if r['opportunity_gap_m'] is not None]
            tables[split][name] = dict(contexts=len(rows), checks=sum(r['checked'] for r in rows),
                raw_supported=sum(r['raw_supported'] for r in rows), raw_unknown=sum(r['raw_unknown'] for r in rows),
                reference_in_shortlist=sum(r['reference_in_shortlist'] for r in rows),
                selected_progress_mean_m=float(np.mean([r['selected_progress_m'] for r in rows if r['selected_progress_m'] is not None])),
                reference_progress_mean_m=float(np.mean([r['reference_progress_m'] for r in rows if r['reference_progress_m'] is not None])),
                mean_opportunity_gap_m=float(np.mean(gaps)) if gaps else None, gap_count=len(gaps),
                selected_plans=dict(collections.Counter(r['selected'] for r in rows)))
    result = dict(source_sha256=sha(source), analysis_sha256=sha(__file__), tables=tables, records=records,
        scope='Descriptive TRAIN/validation teacher diagnosis. No TEST outcomes, model refits, new selection or online-speedup claim.',
        limitation='A raw supported proposal does not establish a benefit from independent checking. Margin ranking can omit low-margin, high-progress supported options.')
    write(BASE / 'TEACHER_OPPORTUNITY_DIAGNOSTIC.json', result)
    lines = ['# Teacher proposal opportunity costs', '',
        'This descriptive analysis uses the frozen development teacher records, not student TEST results.', '',
        '| Split | Teacher | Raw supported | Exhaustive choice in shortlist | Selected progress (m) | Exhaustive progress (m) | Mean gap (m) |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for split, names in tables.items():
        for name, row in names.items():
            lines.append('| %s | %s | %d/%d | %d/%d | %.1f | %.1f | %.1f |' % (
                split, name, row['raw_supported'], row['contexts'], row['reference_in_shortlist'], row['contexts'],
                row['selected_progress_mean_m'], row['reference_progress_mean_m'], row['mean_opportunity_gap_m']))
    lines += ['', 'The three-check budget is equal across learned teachers. The exhaustive teacher is a 24-plan ceiling, not an equal-budget competitor.',
        'Differences in target identity are not necessarily imitation errors: each student is trained to imitate its own teacher.',
        'This diagnostic is post hoc. It motivates future proposal-ranking work but does not alter the current frozen rankings, checkpoints or TEST evaluation.']
    (BASE / 'TEACHER_OPPORTUNITY_DIAGNOSTIC.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
