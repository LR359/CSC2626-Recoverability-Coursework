"""Matched 600-update endpoint fits under the pre-test checkpoint amendment."""
import argparse
import time
import numpy as np
import torch
from course_successor_learning.common import ROOT,read,write,sha
from course_selector.runtime import NumpySelector
from .core_data import BASE,CONFIG,verify_design
from .core_model import Student
from .extension_model import TwoHeadStudent

AMENDMENT=ROOT/'configs/course_successor_students/execution_v2.json'


def dataset(phase):
    cfg=read(CONFIG)
    if phase=='core':
        d=read(BASE/'CORE_DATASET.json');z=np.load(str(BASE/'core_histories.npz'),allow_pickle=False)
        assert sha(BASE/'core_histories.npz')==d['arrays_sha256']
        records=[dict(id=r['context'],context=r['context'],group=r['group'],split=r['split'],head=0,
                      reference=r['reference'],targets={k:v['selected'] for k,v in r['teachers'].items()},source='original') for r in d['records']]
        arrays={k:z[k] for k in z.files};z.close()
        return records,arrays
    d=read(BASE/'EXTENSION_DATASET.json');z=np.load(str(BASE/'extension_histories.npz'),allow_pickle=False)
    assert sha(BASE/'extension_histories.npz')==d['arrays_sha256']
    records=list(d['records']);arrays={k:z[k] for k in z.files};z.close()
    if phase=='post':
        d=read(BASE/'AGGREGATION_DATASET.json');z=np.load(str(BASE/'aggregation_histories.npz'),allow_pickle=False)
        assert sha(BASE/'aggregation_histories.npz')==d['arrays_sha256']
        records+=d['records'];arrays.update({k:z[k] for k in z.files});z.close()
    return records,arrays


def verify_phase(phase):
    verify_design();a=read(AMENDMENT)
    assert a['parent_protocol_sha256']==sha(CONFIG)
    for path,value in a['original_fits'].items():assert sha(ROOT/path)==value
    phase_kind='CORE' if phase=='core' else 'EXTENSION'
    freeze=BASE/(phase_kind+'_FIXED_IMPLEMENTATION.json')
    f=read(freeze)
    assert f['amendment_sha256']==sha(AMENDMENT)
    for path,value in f['files'].items():assert sha(ROOT/path)==value,path
    return f


def fit(phase):
    verify_phase(phase);cfg=read(CONFIG);records,arrays=dataset(phase)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available()
    names=[a['id'] for a in cfg['arms']]+(['reference'] if phase=='core' else [])
    libraries=[cfg['plans'],cfg['aggregation']['continuation_library']]
    def batch(rs,name,reference=False):
        x=np.zeros((len(rs),max(len(arrays[r['id']]) for r in rs),100),np.float32)
        for i,r in enumerate(rs):x[i,:len(arrays[r['id']])]=arrays[r['id']]
        labels=[r['reference'] if reference else r['targets'][name] for r in rs]
        return (torch.tensor(x,device='cuda'),torch.tensor([len(arrays[r['id']]) for r in rs],device='cuda'),
                torch.tensor([r['head'] for r in rs],device='cuda'),
                torch.tensor([libraries[r['head']].index(t) for r,t in zip(rs,labels)],device='cuda'))
    def forward(model,b):return model(*b[:2]) if phase=='core' else model(*b[:3])
    for seed in cfg['seeds']:
        for arm in names:
            name='%s_seed%d'%(arm,seed);folder=BASE/('models_'+phase+'_v2')/name
            if (folder/'TRAINING_SUMMARY.json').exists():
                s=read(folder/'TRAINING_SUMMARY.json')
                assert sha(folder/'student_numpy.npz')==s['numpy_sha256']
                assert sha(folder/'student.pt')==s['checkpoint_sha256'];continue
            assert not folder.exists(),'Preserve incomplete fits'
            folder.mkdir(parents=True)
            original=[r for r in records if r['split']=='train' and r['source']=='original' and
                      (r['reference'] if arm=='reference' else r['targets'].get(name)) is not None]
            acquired=[r for r in records if r['split']=='train' and r['source']=='learner' and r['targets'].get(name) is not None]
            assert original
            training=[batch(original,name,arm=='reference')]
            if acquired:training.append(batch(acquired,name))
            val_teacher=[r for r in records if r['split']=='validation' and (r['reference'] if arm=='reference' else r['targets'].get(name)) is not None]
            val_reference=[r for r in records if r['split']=='validation' and r['reference'] is not None]
            val_t=batch(val_teacher,name,arm=='reference') if val_teacher else None
            val_r=batch(val_reference,name,True) if val_reference else None
            torch.manual_seed(seed);np.random.seed(seed)
            model=(Student() if phase=='core' else TwoHeadStudent()).cuda()
            optimizer=torch.optim.Adam(model.parameters(),lr=.002)
            started=time.time();curve=[]
            for step in range(601):
                if step%50==0:
                    model.eval()
                    with torch.no_grad():
                        ce=lambda b:None if b is None else float(torch.nn.functional.cross_entropy(forward(model,b),b[-1]))
                        curve.append(dict(update=step,own_teacher_validation_ce=ce(val_t),reference_validation_ce=ce(val_r)))
                if step==600:break
                model.train();optimizer.zero_grad()
                losses=[torch.nn.functional.cross_entropy(forward(model,b),b[-1]) for b in training]
                loss=sum(losses)/len(losses)  # exactly 50/50 by source when both exist
                assert torch.isfinite(loss);loss.backward();optimizer.step()
            state={k:v.detach().cpu() for k,v in model.state_dict().items()}
            cpu=(Student() if phase=='core' else TwoHeadStudent()).cpu().eval();cpu.load_state_dict(state)
            torch.save(dict(state_dict=state,phase=phase,arm=arm,seed=seed,update=600),folder/'student.pt')
            np.savez_compressed(str(folder/'student_numpy.npz'),**{k:v.numpy() for k,v in state.items()})
            parity=0.;predictions=[]
            for r in records:
                if r['source']=='learner' and name not in r['targets']:continue
                x=arrays[r['id']]
                with torch.no_grad():
                    args=(torch.tensor(x[None]),torch.tensor([len(x)]))
                    logits=cpu(*args) if phase=='core' else cpu(*args,torch.tensor([r['head']]))
                    p=logits[0,:len(libraries[r['head']])].softmax(-1).numpy()
                runtime=NumpySelector(folder/'student_numpy.npz')
                for row in x:n=runtime.step(row)
                if r['head']==1:
                    w=runtime.w;v=w['successor_head.weight']@runtime.hidden+w['successor_head.bias']
                    n=np.exp(v-v.max());n/=n.sum()
                parity=max(parity,float(abs(p-n).max()));assert p.argmax()==n.argmax()
                predictions.append(dict(id=r['id'],split=r['split'],head=r['head'],selected=libraries[r['head']][int(n.argmax())],
                                        reference=r['reference'],teacher=r['reference'] if arm=='reference' else r['targets'].get(name)))
            assert parity<1e-5
            write(folder/'TRAINING_SUMMARY.json',dict(phase=phase,arm=arm,seed=seed,selected_update=600,
                selection='Fixed registered endpoint; validation diagnostic only.',original_targets=len(original),learner_targets=len(acquired),
                curve=curve,predictions=predictions,export_max_abs_error=parity,numpy_sha256=sha(folder/'student_numpy.npz'),
                checkpoint_sha256=sha(folder/'student.pt'),amendment_sha256=sha(AMENDMENT),
                wall_seconds=time.time()-started,device=torch.cuda.get_device_name()))
            print(phase,name,'fixed600',curve[-1],'export',parity,flush=True)
    paths=sorted((BASE/('models_'+phase+'_v2')).glob('*/student_numpy.npz'))
    assert len(paths)==len(names)*3
    out=BASE/(phase.upper()+'_FIXED_STUDENTS.json')
    f=dict(weights={str(p.relative_to(BASE)):sha(p) for p in paths},amendment_sha256=sha(AMENDMENT),update=600)
    if out.exists():assert read(out)==f
    else:write(out,f)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['core','pre','post']);fit(p.parse_args().phase)
