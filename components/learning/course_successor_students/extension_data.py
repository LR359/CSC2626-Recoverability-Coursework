"""Matched two-decision training data, with actual-history successor teachers."""
import numpy as np
from course_successor_learning.common import ROOT,read,write,sha,trace
from course_successor_learning.teacher_check import checked_teacher
from .core_data import BASE,WORLD,CONFIG,verify_design,reference_choice
from .two_decision import history


def build():
    cfg=verify_design();core=read(BASE/'CORE_DATASET.json')
    arrays={};records=[];inputs={}
    world={}
    for arm in cfg['arms']:
        for seed in cfg['seeds']:
            path=WORLD/'models'/('%s_seed%d'%(arm['world_arm'],seed))/'results.json'
            world[(arm['id'],seed)]=read(path)
            inputs[str(path.relative_to(ROOT))]=sha(path)
    with np.load(str(BASE/'core_histories.npz'),allow_pickle=False) as cue:
        for split in ['train','validation']:
            meta=read(WORLD/(split+'_data.json'));lookup={r['tag']:r for r in meta['records']}
            for p in [p for p in meta['profiles'] if p['horizon_s']==1. and p['prefix']=='BR']:
                c=next(r for r in core['records'] if r['context']==p['context'])
                key=p['context']+'_cue';arrays[key]=cue[p['context']]
                records.append(dict(id=key,context=p['context'],group=p['group'],split=split,head=0,
                    reference=c['reference'],targets={name:t['selected'] for name,t in c['teachers'].items()},source='original'))
                key=p['context']+'_successor'
                path=WORLD/'runs'/p['anchor'];rows=trace(path);ref=read(path/'reference.json')
                arrays[key],times=history(rows,ref['original_query_s'],ref['original_query_s']+1.)
                inputs[str((path/'trace.jsonl.gz').relative_to(ROOT))]=sha(path/'trace.jsonl.gz')
                outcomes={}
                for policy,member in zip(p['policies'],p['members']):
                    r=lookup[member]
                    outcomes[policy]=dict(plan=policy,member=member,resolved=r['resolved'],margin=r['raw_margin'],progress_m=r['progress_m'])
                targets={};teachers={}
                for arm in cfg['arms']:
                    for seed in cfg['seeds']:
                        evaluation=next(x for x in world[(arm['id'],seed)]['profiles'][split] if x['id']==p['id'])
                        predictions=[dict(plan=n,prediction=v) for n,v in zip(p['policies'],evaluation['predictions']['actual'])]
                        name='%s_seed%d'%(arm['id'],seed)
                        teachers[name]=checked_teacher(predictions,lambda plan:outcomes[plan],fallback='B')
                        targets[name]=teachers[name]['selected']
                records.append(dict(id=key,context=p['context'],group=p['group'],split=split,head=1,
                    reference=reference_choice(list(outcomes.values()),fallback='B'),targets=targets,
                    teachers=teachers,source='original',sample_times=times))
    out=BASE/'EXTENSION_DATASET.json';assert not out.exists()
    np.savez_compressed(str(BASE/'extension_histories.npz'),**arrays)
    write(out,dict(records=records,inputs=inputs,arrays_sha256=sha(BASE/'extension_histories.npz'),
        protocol_sha256=sha(CONFIG),core_data_sha256=sha(BASE/'CORE_DATASET.json'),
        validation_rule='Mean CE across eligible common-reference cue and successor examples; equal context and head weights when both exist.',
        deployment_cadence='10 Hz since last update, forced cue. No reset of recurrent hidden state at successor.'))
    print('Extension records',len(records),flush=True)


if __name__=='__main__':build()
