"""Same registered fits with explicitly normalized NumPy export; failed folded exports retained."""
import argparse,time
import numpy as np
import torch
from course_successor_students.extension_model import TwoHeadStudent
from course_successor_students.train_fixed import dataset
from course_selector.runtime import NumpySelector
from .audit import batch
from .runtime import probabilities as explicit_probabilities
from .common import ROOT,BASE,OLD,read,write,sha,parent,immutable


def normalization(rows,arrays):
    x=np.concatenate([arrays[r['id']] for r in rows]).astype(np.float64)
    mean=x.mean(0);scale=np.maximum(x.std(0),.01)
    binary=[99]+[11+i*8+j for i in range(11) for j in [6,7]]
    mean[binary]=0.;scale[binary]=1.
    return mean.astype(np.float32),scale.astype(np.float32)


def fold(state,mean,scale):
    out={k:v.detach().cpu().clone() for k,v in state.items()}
    w=out['encoder.weight'];out['encoder.bias']=out['encoder.bias']-(w*torch.from_numpy(mean/scale)).sum(1)
    out['encoder.weight']=w/torch.from_numpy(scale)[None]
    return out


def register():
    assert not (BASE/'FIT_PROTOCOL.json').exists()
    audit=read(BASE/'TRAIN_AUDIT.json')
    cfg=dict(version=1,intervention='TRAIN-only affine feature standardization; binary known/visible/activation features unchanged; per-feature standard deviation floor .01 on existing dimensionless scale. No clipping.',
        rationale='All nine frozen fits show opposing exception/evasion shared gradients (cosines near -1); nearby distinct histories differ by small input values. This tests conditioning as a hypothesis, not an established cause.',
        training='Same parent original+learner TRAIN rows, own teachers, source-averaged 50/50 CE, same initial tensors, Adam lr=.002, 600 full-batch updates, all seeds 17/29/43. No class weights or extra updates.',
        conditions=['control','standardized'],normalization='Statistics computed separately per teacher on all eligible TRAIN history frames only, with duplicates retained as in fitting; fixed before evaluation. Original raw features remain runtime inputs; transform is folded into first linear layer.',
        checkpoint='Fixed update600, no validation checkpoint selection.',audit_sha256=sha(BASE/'TRAIN_AUDIT.json'),
        source_sha256=sha(__file__),audit_source_sha256=sha(ROOT/'course_student_repair/audit.py'),
        train_arrays={n:sha(OLD/n) for n in ['extension_histories.npz','aggregation_histories.npz']},
        expected_control='All tensor values must exactly reproduce parent post_v2 fixed600 checkpoints before treating the new intervention as a matched comparison.',
        export='Normalized torch versus folded torch versus NumPy probability error <1e-5 and identical argmax across original TRAIN/validation and learner TRAIN. New validation also audited after collection.',
        scope='No learner validation labels or historical TEST outcomes accessed by fitting.')
    immutable(BASE/'FIT_PROTOCOL.json',cfg)


def main():
    cfg=parent();protocol=read(BASE/'FIT_PROTOCOL.json')
    assert protocol['source_sha256']==sha(ROOT/'course_student_repair/fit.py')
    amendment=read(BASE/'EXPORT_AMENDMENT.json')
    assert amendment['source_sha256']==sha(__file__) and amendment['runtime_sha256']==sha(ROOT/'course_student_repair/runtime.py')
    assert protocol['audit_source_sha256']==sha(ROOT/'course_student_repair/audit.py')
    for n,h in protocol['train_arrays'].items():assert sha(OLD/n)==h
    records,arrays=dataset('post');torch.set_num_threads(4);assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    libs=[cfg['plans'],cfg['aggregation']['continuation_library']]
    allfits=[]
    for seed in cfg['seeds']:
        for arm in cfg['arms']:
            name='%s_seed%d'%(arm['id'],seed)
            original=[r for r in records if r['split']=='train' and r['source']=='original' and r['targets'].get(name) is not None]
            learner=[r for r in records if r['split']=='train' and r['source']=='learner' and r['targets'].get(name) is not None]
            train=original+learner
            for condition in protocol['conditions']:
                folder=BASE/'models_v2'/condition/name
                if (folder/'SUMMARY.json').exists():allfits.append(read(folder/'SUMMARY.json'));continue
                assert not folder.exists(),'Preserve partial fit';folder.mkdir(parents=True)
                mean,scale=normalization(train,arrays) if condition=='standardized' else (np.zeros(100,np.float32),np.ones(100,np.float32))
                training=[batch(rs,arrays,name,libs) for rs in [original,learner]]
                mean_gpu=torch.tensor(mean,device='cuda');scale_gpu=torch.tensor(scale,device='cuda')
                torch.manual_seed(seed);np.random.seed(seed);model=TwoHeadStudent().cuda();opt=torch.optim.Adam(model.parameters(),lr=.002)
                started=time.time();curve=[]
                for step in range(600):
                    model.train();opt.zero_grad()
                    losses=[torch.nn.functional.cross_entropy(model((b[0]-mean_gpu)/scale_gpu,*b[1:3]),b[-1]) for b in training]
                    loss=sum(losses)/2;assert torch.isfinite(loss);loss.backward();opt.step()
                    if (step+1)%50==0:curve.append(dict(update=step+1,original_ce=float(losses[0].detach()),learner_ce=float(losses[1].detach())))
                raw={k:v.detach().cpu() for k,v in model.state_dict().items()};state=raw
                control_exact=None
                if condition=='control':
                    parent_state=torch.load(OLD/'models_post_v2'/name/'student.pt',map_location='cpu',weights_only=False)['state_dict']
                    control_exact=all(torch.equal(raw[k],parent_state[k]) for k in raw)
                    assert control_exact,'Control failed exact parent reproduction: '+name
                torch.save(dict(state_dict=state,normalized_state_dict=raw,mean=mean,scale=scale,condition=condition,seed=seed,arm=arm['id'],update=600),folder/'student.pt')
                np.savez_compressed(folder/'student_numpy.npz',input_mean=mean,input_scale=scale,**{k:v.numpy() for k,v in state.items()})
                cpu=TwoHeadStudent().eval();cpu.load_state_dict(state)
                norm_cpu=TwoHeadStudent().eval();norm_cpu.load_state_dict(raw)
                predictions=[];parity=0.
                for r in records:
                    if name not in r['targets']:continue
                    x=arrays[r['id']]
                    with torch.no_grad():
                        args=(torch.tensor([len(x)]),torch.tensor([r['head']]))
                        p=cpu(torch.tensor(((x-mean)/scale)[None]),*args)[0,:len(libs[r['head']])].softmax(-1).numpy()
                        pn=norm_cpu(torch.tensor(((x-mean)/scale)[None]),*args)[0,:len(libs[r['head']])].softmax(-1).numpy()
                    n=explicit_probabilities(folder/'student_numpy.npz',x,r['head'])
                    parity=max(parity,float(abs(p-n).max()),float(abs(p-pn).max()))
                    assert p.argmax()==n.argmax()==pn.argmax()
                    predictions.append(dict(id=r['id'],source=r['source'],split=r['split'],head=r['head'],teacher=r['targets'][name],selected=libs[r['head']][int(n.argmax())],probabilities=n.tolist()))
                assert parity<1e-5,parity
                summary=dict(name=name,arm=arm['id'],seed=seed,condition=condition,updates=600,wall_seconds=time.time()-started,
                    original_targets=len(original),learner_targets=len(learner),predictions=predictions,curve=curve,
                    control_exact_parent=control_exact,export_error=parity,checkpoint_sha256=sha(folder/'student.pt'),numpy_sha256=sha(folder/'student_numpy.npz'),
                    normalization=dict(mean=mean.tolist(),scale=scale.tolist()),fit_protocol_sha256=sha(BASE/'FIT_PROTOCOL.json'))
                previous=BASE/'models'/condition/name/'student.pt'
                if previous.exists():
                    old=torch.load(previous,map_location='cpu',weights_only=False)['normalized_state_dict']
                    assert all(torch.equal(raw[k],old[k]) for k in raw),'Export-only rerun changed learned weights'
                    summary['exact_previous_learned_tensors']=True
                summary['export_amendment_sha256']=sha(BASE/'EXPORT_AMENDMENT.json')
                write(folder/'SUMMARY.json',summary);allfits.append(summary)
                print('FIT',condition,name,'learner',sum(p['selected']==p['teacher'] for p in predictions if p['source']=='learner' and p['teacher'] is not None),'/',len(learner),'export',parity,flush=True)
    immutable(BASE/'FITTED_MODELS_V2.json',dict(fits=[dict(name=r['name'],condition=r['condition'],numpy_sha256=r['numpy_sha256'],checkpoint_sha256=r['checkpoint_sha256']) for r in allfits],fit_protocol_sha256=sha(BASE/'FIT_PROTOCOL.json')))


def runtime_probabilities(path,x,head):
    model=NumpySelector(path)
    for row in x:p=model.step(row)
    if head==1:
        logits=model.w['successor_head.weight']@model.hidden+model.w['successor_head.bias'];p=np.exp(logits-logits.max());p/=p.sum()
    return p

if __name__=='__main__':main()
