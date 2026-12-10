"""All-model development gates; no winner selection or unchecked safety labels."""
import collections
import numpy as np
from .common import ROOT,BASE,OLD,read,write,sha,immutable
from .runtime import probabilities


def agreement(predictions,source,head):
    rs=[r for r in predictions if r['split']=='train' and r['source']==source and r['head']==head and r['teacher'] is not None]
    return dict(correct=sum(r['selected']==r['teacher'] for r in rs),count=len(rs))


def action_status(outcomes,selected):
    x=outcomes.get(selected)
    if x is None or not x['resolved']:return 'unknown'
    return 'supported' if x['margin']>=0 else 'refuted'


def gate_pair(control,repair,informative):
    reasons=[]
    for key in ['original_initial','original_successor']:
        if repair['train'][key]['correct']<control['train'][key]['correct']:reasons.append('TRAIN regression '+key)
    if repair['train']['learner_successor']['correct']!=repair['train']['learner_successor']['count']:reasons.append('TRAIN exceptions/evasions not all fitted')
    if not informative:reasons.append('Learner validation lacks supported braking with refuted evasion')
    if repair['learner']['correct']<=control['learner']['correct']:reasons.append('No learner validation agreement improvement')
    for status in ['refuted','unknown']:
        if repair['learner'][status]>control['learner'][status]:reasons.append('More checked '+status+' learner actions')
    for group in control['learner']['groups']:
        if repair['learner']['groups'][group]['supported']<control['learner']['groups'][group]['supported']:reasons.append('Validation group support regression '+group)
    for head in ['0','1']:
        if repair['original_validation'][head]['correct']<control['original_validation'][head]['correct']:reasons.append('Original validation regression head '+head)
    if repair['export_error']>=1e-5 or control['export_error']>=1e-5:reasons.append('Export parity')
    return dict(pass_=not reasons,reasons=reasons)


def main():
    data=read(BASE/'VALIDATION_DATASET.json');assert sha(BASE/'validation_histories.npz')==data['arrays_sha256']
    cfg=read(ROOT/'configs/course_successor_students/study_v1.json');lib=cfg['aggregation']['continuation_library']
    fitfreeze=read(BASE/'FITTED_MODELS_V2.json');details=[];tables={};gates={}
    with np.load(BASE/'validation_histories.npz') as z:
        for fit in fitfreeze['fits']:
            name=fit['name'];condition=fit['condition'];folder=BASE/'models_v2'/condition/name
            assert sha(folder/'student_numpy.npz')==fit['numpy_sha256'];summary=read(folder/'SUMMARY.json')
            preds=summary['predictions'];tr={k:agreement(preds,s,h) for k,s,h in [('original_initial','original',0),('original_successor','original',1),('learner_successor','learner',1)]}
            original_val={str(h):dict(correct=sum(p['selected']==p['teacher'] for p in preds if p['split']=='validation' and p['head']==h and p['teacher'] is not None),
                count=sum(p['split']=='validation' and p['head']==h and p['teacher'] is not None for p in preds)) for h in [0,1]}
            counts=collections.Counter();groups={};records=[]
            # Compare both execution representations on every new learner history.
            import torch
            from course_successor_students.extension_model import TwoHeadStudent
            checkpoint=torch.load(folder/'student.pt',map_location='cpu',weights_only=False);model=TwoHeadStudent().eval();model.load_state_dict(checkpoint['state_dict'])
            parity=summary['export_error']
            for r in data['records']:
                if name not in r['targets']:continue
                x=z[r['id']];p=probabilities(folder/'student_numpy.npz',x,1);selected=lib[int(p.argmax())];target=r['targets'][name];status=action_status(r['outcomes'],selected)
                with torch.no_grad():
                    v=model(torch.tensor(((x-checkpoint['mean'])/checkpoint['scale'])[None]),torch.tensor([len(x)]),torch.tensor([1]))[0,:len(lib)].softmax(-1).numpy()
                parity=max(parity,float(abs(p-v).max()));assert p.argmax()==v.argmax()
                counts.update(assigned=1,positive=int(target is not None),correct=int(target is not None and selected==target),**{status:1})
                g=groups.setdefault(r['group'],collections.Counter());g.update(assigned=1,**{status:1})
                records.append(dict(id=r['id'],context=r['context'],group=r['group'],target=target,selected=selected,status=status,probabilities=p.tolist(),
                    checked_margin=None if selected not in r['outcomes'] or not r['outcomes'][selected]['resolved'] else r['outcomes'][selected]['margin']))
            row=dict(train=tr,original_validation=original_val,learner={k:counts[k] for k in ['assigned','positive','correct','supported','refuted','unknown']},export_error=parity)
            row['learner']['groups']={g:{k:v[k] for k in ['assigned','supported','refuted','unknown']} for g,v in groups.items()}
            tables.setdefault(name,{})[condition]=row;details.append(dict(name=name,condition=condition,records=records,weights_sha256=fit['numpy_sha256']))
    for name,conditions in tables.items():
        rs=[r for r in data['records'] if name in r['targets']]
        informative=any(r['targets'][name]=='B_g06' and action_status(r['outcomes'],'B_g06')=='supported' and action_status(r['outcomes'],'R_d16')=='refuted' for r in rs)
        gates[name]=dict(gate_pair(conditions['control'],conditions['standardized'],informative),informative_validation=informative)
    result=dict(pass_=all(g['pass_'] for g in gates.values()),tables=tables,gates=gates,predictions=details,
        validation_sha256=sha(BASE/'VALIDATION_DATASET.json'),fit_freeze_sha256=sha(BASE/'FITTED_MODELS_V2.json'),source_sha256=sha(__file__),
        scope='Development only. Same frozen baseline-reached validation histories for both fits; this is not a physical rollout of repaired students. Only a passing joint gate authorizes fresh confirmation.')
    write(BASE/'DEVELOPMENT_RESULTS.json',result)
    for name,g in gates.items():print(name,g,flush=True)
    print('JOINT GATE',result['pass_'],flush=True)
if __name__=='__main__':main()
