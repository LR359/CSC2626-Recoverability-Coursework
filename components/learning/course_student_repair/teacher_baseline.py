"""TRAIN-selected fixed budget baseline and explicitly nondeployable oracle diagnostics."""
import itertools,collections
import numpy as np
from course_successor_learning.teacher_check import checked_teacher
from course_successor_students.core_data import reference_choice
from .common import BASE,OLD,ROOT,read,write,sha,immutable


def select(outcomes,plans):
    chosen=reference_choice([outcomes[p] for p in plans])
    return chosen,None if chosen is None else outcomes[chosen]['progress_m']


def choose_pair(train):
    library=sorted(p for p in train[0]['outcomes'] if p!='cue/B')
    candidates=[]
    for pair in itertools.combinations(library,2):
        values=[select(r['outcomes'],list(pair)+['cue/B'])[1] for r in train]
        supported=sum(v is not None for v in values)
        # Missing support receives no progress credit; support coverage has first priority.
        progress=float(np.mean([0 if v is None else v for v in values]))
        candidates.append(((-supported,-progress,pair),pair))
    return list(min(candidates)[1])+['cue/B'],len(candidates)


def main():
    data=read(OLD/'CORE_DATASET.json')['records'];train=[r for r in data if r['split']=='train']
    fixed,count=choose_pair(train)
    immutable(BASE/'TEACHER_BASELINE_REGISTRATION.json',dict(source_sha256=sha(__file__),parent_data_sha256=sha(OLD/'CORE_DATASET.json'),
        selected_from='TRAIN only, maximize positive-target coverage, then mean checked progress including zero for no-positive; lexical tie.',fixed_shortlist=fixed,train_pairs_considered=count,
        cost='Every operational shortlist has two nonfallback checks plus mandatory B, budget3. Selecting the fixed shortlist used exhaustive TRAIN references; report that offline design cost separately.',
        oracle='True-margin ranking sees all24 outcomes and is a nondeployable objective diagnostic, never charged as a deployable 3-query method. No TEST or new student targets.'))
    rows=[]
    for r in data:
        outcomes=r['outcomes'];methods={'fixed_train_selected':fixed}
        # This oracle knows true margins of all candidates. Unknowns rank last and cannot become supported.
        pred=[dict(plan=p,prediction=float(v['margin']) if v['resolved'] else -1e10) for p,v in outcomes.items()]
        oracle=checked_teacher(pred,lambda p:outcomes[p]);methods['oracle_margin_diagnostic']=[v['plan'] for v in oracle['checked']]
        for name,t in r['teachers'].items():methods[name]=[v['plan'] for v in t['checked']]
        for name,plans in methods.items():
            selected,progress=select(outcomes,plans)
            rows.append(dict(name=name,split=r['split'],group=r['group'],context=r['context'],shortlist=plans,selected=selected,
                positive=selected is not None,progress=progress,reference=r['reference'],reference_in_shortlist=r['reference'] in plans,
                selection_margin=None if selected is None else outcomes[selected]['margin']))
    tables={}
    for split in ['train','validation']:
        tables[split]={}
        for name in sorted({r['name'] for r in rows}):
            rs=[r for r in rows if r['split']==split and r['name']==name]
            tables[split][name]=dict(contexts=len(rs),independent_groups=len({r['group'] for r in rs}),positive=sum(r['positive'] for r in rs),
                supported_progress=float(np.mean([r['progress'] for r in rs if r['positive']])),reference_in_shortlist=sum(r['reference_in_shortlist'] for r in rs))
    write(BASE/'TEACHER_BASELINE_RESULTS.json',dict(rows=rows,tables=tables,registration_sha256=sha(BASE/'TEACHER_BASELINE_REGISTRATION.json'),scope='Retrospective development comparison; no physical student test or search-latency claim.'))
    print('FIXED',fixed,flush=True)
    for split in tables:
        for name in ['fixed_train_selected','oracle_margin_diagnostic']:print(split,name,tables[split][name])
if __name__=='__main__':main()
