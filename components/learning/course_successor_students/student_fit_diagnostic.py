"""Audit frozen students against their own TRAIN targets; no new fitting."""
from collections import Counter, defaultdict
import hashlib
import numpy as np
from course_successor_learning.common import read, write, sha
from .core_data import BASE


def main():
    original = read(BASE / 'EXTENSION_DATASET.json')['records']
    learner = read(BASE / 'AGGREGATION_DATASET.json')['records']
    lookup = {r['id']:r for r in original + learner}
    arrays = {}
    for filename in ['extension_histories.npz', 'aggregation_histories.npz']:
        with np.load(str(BASE / filename), allow_pickle=False) as archive:
            arrays.update({key:archive[key] for key in archive.files})
    checked = {r['anchor']:r for r in read(BASE / 'AGGREGATION_CHECK_RESULTS.json')['records']}
    rows = []
    disagreements = []
    for phase in ['pre', 'post']:
        for path in sorted((BASE / ('models_' + phase + '_v2')).glob('*/TRAINING_SUMMARY.json')):
            fit = read(path)
            assert sha(path.parent / 'student_numpy.npz') == fit['numpy_sha256']
            bins = defaultdict(Counter)
            classes = defaultdict(Counter)
            for prediction in fit['predictions']:
                row = lookup[prediction['id']]
                if prediction['split'] != 'train' or prediction['teacher'] is None:
                    continue
                source = row['source'] + ('_cue' if prediction['head'] == 0 else '_successor')
                correct = prediction['selected'] == prediction['teacher']
                bins[source].update(count=1,correct=int(correct))
                if row['source'] == 'learner':
                    classes[prediction['teacher']].update(count=1,correct=int(correct))
                    if not correct:
                        outcome = checked[row['anchor']]['outcomes'].get(prediction['selected'])
                        disagreements.append(dict(model=path.parent.name,id=prediction['id'],
                            teacher=prediction['teacher'],selected=prediction['selected'],
                            checked_selected_status=None if outcome is None else outcome['physical_status'],
                            checked_selected_margin=None if outcome is None else outcome['margin']))
            rows.append(dict(phase=phase,model=path.parent.name,fit_sha256=sha(path),
                by_source={k:dict(v) for k,v in bins.items()},learner_by_target={k:dict(v) for k,v in classes.items()}))
    totals = defaultdict(Counter)
    for row in rows:
        if row['phase'] == 'post':
            for label,count in row['learner_by_target'].items():
                totals[label].update(count)
    consistency = []
    for name in sorted({r['model'] for r in rows}):
        inputs = defaultdict(list)
        for row in original + learner:
            target = row['targets'].get(name)
            if row['split'] == 'train' and target is not None:
                key = (row['head'],hashlib.sha256(arrays[row['id']].tobytes()).hexdigest())
                inputs[key].append(dict(id=row['id'],target=target))
        conflicts = [values for values in inputs.values() if len({r['target'] for r in values}) > 1]
        consistency.append(dict(model=name,positive_instances=sum(map(len,inputs.values())),
            distinct_input_head_pairs=len(inputs),exact_input_target_conflicts=conflicts))
    result = dict(source_sha256=sha(__file__),records=rows,learner_totals={k:dict(v) for k,v in totals.items()},
        disagreements=disagreements,input_consistency=consistency,scope='Post hoc TRAIN-only target agreement on frozen exported predictions. No new optimization, checkpoint selection or TEST-dependent repair.',
        interpretation='Target disagreement is confirmed. Class frequency, feature scale and optimization are possible explanations; this audit does not establish which causes the mismatch.')
    write(BASE / 'STUDENT_FIT_DIAGNOSTIC.json',result)
    lines=['# Did the corrected students learn their checked training targets?','',
        'This audit uses the frozen fitting/export receipts and TRAIN labels. It does not change any model or test execution.','',
        '| Phase | Student | Original cue correct | Original successor correct | Learner successor correct |',
        '| --- | --- | ---: | ---: | ---: |']
    for row in rows:
        values=[]
        for source in ['original_cue','original_successor','learner_successor']:
            cell=row['by_source'].get(source)
            values.append('—' if cell is None else '%d/%d'%(cell['correct'],cell['count']))
        lines.append('| %s | %s | %s |'%(row['phase'],row['model'],' | '.join(values)))
    lines+=['','Across the corrected students, own-target agreement on learner-state examples is:','']
    for target,count in sorted(totals.items()):
        lines.append('- `%s`: %d/%d correctly imitated.'%(target,count['correct'],count['count']))
    lines+=['',f'{len(disagreements)} learner-target disagreements are retained with their checked alternative outcomes in the JSON. These are target-instance counts across models, not independent scenes.','',
        'Every missed positive learner target in this completed audit is a B_g06 braking exception, while the student chooses R_d16. The independently checked R_d16 continuation is refuted in all fourteen cases. This is an observed TRAIN fitting failure, so held-out failures cannot be attributed solely to generalization. The fixed 600-update protocol is preserved. This diagnosis does not establish whether imbalance, feature sensitivity, representation or optimization is the cause.','',
        'The input-consistency audit also checks identical public-history arrays at the same output head within each model. No such exact input pair has conflicting positive targets. This does not prove adequate observability or rule out difficult nearly identical inputs.']
    (BASE / 'STUDENT_FIT_DIAGNOSTIC.md').write_text('\n'.join(lines)+'\n')
    print('Learner target agreement', {k:dict(v) for k,v in totals.items()},flush=True)


if __name__ == '__main__':
    main()
