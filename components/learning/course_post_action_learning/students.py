"""Frozen teacher labels and matched normalized continuation imitation."""
import time,copy,itertools
import numpy as np
import torch
from torch import nn
from .common import ROOT,BASE,CONFIG,read,write,sha,verify,immutable
from .selection import proposals,checked,fixed_shortlist
from .runtime import StudentNetwork

class Student(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=nn.Linear(103,64);self.gru=nn.GRU(64,64,batch_first=True);self.head=nn.Linear(64,6)
    def forward(self,x,lengths):
        h=self.gru(torch.tanh(self.encoder(x)))[0]
        return self.head(h[torch.arange(len(x),device=x.device),lengths-1])

def teach():
    from .campaign import verify_learning
    verify_learning()
    cfg=verify();data={s:read(BASE/(s+'_data.json'))['profiles'] for s in ['train','validation']}
    train=[p for p in data['train'] if p['condition']=='post_action'];fixed=fixed_shortlist(train,cfg['actions'])
    teachers={};rows=[]
    for teacher in cfg['student']['teachers']:
        for seed in cfg['student']['seeds']:
            name='%s_seed%d'%(teacher,seed)
            preds=None if teacher=='fixed_train_shortlist' else read(BASE/'models'/name/'RESULTS.json')['profiles']
            teachers[name]={}
            for split in ['train','validation']:
                byid={} if preds is None else {r['id']:r['predictions']['forecast'] for r in preds[split]}
                for p in data[split]:
                    if p['condition']!='post_action':continue
                    choices=fixed if preds is None else proposals(cfg['actions'],byid[p['id']]['margin'],byid[p['id']]['progress'])
                    r=checked(p,choices);teachers[name][p['id']]=r
                    rows.append(dict(id=p['id'],group=p['group'],split=split,teacher=name,**r))
    immutable(BASE/'TEACHERS.json',dict(fixed_shortlist=fixed,teachers=teachers,rows=rows,
        frozen_pilot_shortlist=cfg['teacher']['frozen_pilot'],design_checks=len(train)*6,per_query_checks=3))

def normalization(profiles,arrays):
    x=np.concatenate([arrays[p['id']] for p in profiles]).astype(np.float64)
    mean=x.mean(0);scale=np.maximum(x.std(0),.01)
    binary=[99,100,101]+[11+i*8+j for i in range(11) for j in [6,7]]
    mean[binary]=0.;scale[binary]=1.
    return mean.astype(np.float32),scale.astype(np.float32)

def probabilities(path,x):
    net=StudentNetwork(path)
    for row in x:p=net.step(row)
    return p

def fit_all():
    from .campaign import verify_learning
    verify_learning()
    cfg=verify();torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available();teacher=read(BASE/'TEACHERS.json')
    profiles={s:[p for p in read(BASE/(s+'_data.json'))['profiles'] if p['condition']=='post_action'] for s in ['train','validation']}
    arrays={s:np.load(BASE/(s+'_students.npz'),allow_pickle=False) for s in profiles}
    mean,scale=normalization(profiles['train'],arrays['train']);receipts=[]
    for source,seed in itertools.product(cfg['student']['teachers'],cfg['student']['seeds']):
        name='%s_seed%d'%(source,seed);folder=BASE/'students'/name
        if (folder/'RESULTS.json').exists():receipts.append(read(folder/'RESULTS.json'));continue
        assert not folder.exists(),'Preserve incomplete student fits';folder.mkdir(parents=True)
        targets=teacher['teachers'][name]
        usable=[p for p in profiles['train'] if targets[p['id']]['selected'] is not None]
        assert usable,'No positive teaching targets; report a technical block instead of fitting empty supervision'
        length=max(len(arrays['train'][p['id']]) for p in usable)
        x=np.zeros((len(usable),length,103),np.float32);lengths=[];ys=[]
        for i,p in enumerate(usable):
            xx=arrays['train'][p['id']];x[i,:len(xx)]=(xx-mean)/scale;lengths.append(len(xx));ys.append(cfg['actions'].index(targets[p['id']]['selected']))
        xt=torch.tensor(x,device='cuda');lt=torch.tensor(lengths,device='cuda');yt=torch.tensor(ys,device='cuda')
        torch.manual_seed(seed);model=Student().cuda();opt=torch.optim.Adam(model.parameters(),lr=.002);start=time.time();curve=[]
        for update in range(1,601):
            opt.zero_grad();loss=nn.functional.cross_entropy(model(xt,lt),yt);assert torch.isfinite(loss);loss.backward();opt.step()
            if update%50==0:curve.append(dict(update=update,loss=float(loss.detach())))
        state={k:v.detach().cpu() for k,v in model.state_dict().items()}
        torch.save(dict(state_dict=state,mean=mean,scale=scale,updates=600,teacher=name),folder/'student.pt')
        np.savez_compressed(folder/'student_numpy.npz',input_mean=mean,input_scale=scale,**{k:v.numpy() for k,v in state.items()})
        cpu=Student().eval();cpu.load_state_dict(state);rows=[];error=0.
        for split in profiles:
            for p in profiles[split]:
                xx=arrays[split][p['id']]
                with torch.no_grad():pt=cpu(torch.tensor(((xx-mean)/scale)[None]),torch.tensor([len(xx)]))[0].softmax(-1).numpy()
                pn=probabilities(folder/'student_numpy.npz',xx);error=max(error,float(abs(pt-pn).max()))
                assert pt.argmax()==pn.argmax()
                rows.append(dict(id=p['id'],split=split,teacher=targets[p['id']]['selected'],selected=cfg['actions'][int(pn.argmax())],probabilities=pn.tolist()))
        assert error<1e-5,error
        result=dict(name=name,teacher=source,seed=seed,updates=600,curve=curve,rows=rows,positive_train_targets=len(usable),assigned_train=len(profiles['train']),
            export_error=error,wall_seconds=time.time()-start,checkpoint_sha256=sha(folder/'student.pt'),numpy_sha256=sha(folder/'student_numpy.npz'))
        write(folder/'RESULTS.json',result);receipts.append(result);print('STUDENT',name,'export',error,flush=True)
    immutable(BASE/'STUDENTS_COMPLETE.json',dict(fits=receipts,count=len(receipts)))

def assignments():
    cfg=verify();meta=read(BASE/'confirmation_data.json');profiles=[p for p in meta['profiles'] if p['condition']=='post_action']
    references={j['mission17']['profile']:j for j in read(BASE/'JOBS.json') if j['mission17']['action']=='B'}
    jobs=[]
    for p in profiles:
        frozen=read(BASE/'prospective'/p['id']/'decision_predictions.json')['students']
        for source,seed,mode in itertools.product(cfg['student']['teachers'],cfg['student']['seeds'],['raw','checked']):
            name='%s_seed%d'%(source,seed);probs=frozen[name]
            candidates=sorted([a for a in cfg['actions'] if a!='B'],key=lambda a:(-float(probs[cfg['actions'].index(a)]),a))[:2]+['B']
            selection=checked(p,candidates)
            j=copy.deepcopy(references[p['id']]);j['tag']='student_'+p['id']+'_'+name+'_'+mode
            params=j['policy']['parameters'];params.pop('continuation_override');params.update(student_weights=str(BASE/'students'/name/'student_numpy.npz'),
                continuations=cfg['actions'],plan_index=p['plan_index'],mode=mode,expected_probabilities=probs)
            if mode=='checked':params.update(checked_candidates=candidates,checked_choice=selection['selected'] or 'B')
            j['mission17'].update(stage='student',prospective_hook=False,expected_prefix_sha256=p['prefix_sha256'],teacher=source,seed=seed,mode=mode,verification=selection if mode=='checked' else None)
            jobs.append(j)
        for name,candidates in [('always_B',['B']),('exhaustive_reference',cfg['actions'])]:
            selection=checked(p,candidates);j=copy.deepcopy(references[p['id']]);j['tag']='baseline_'+p['id']+'_'+name
            j['policy']['parameters']['continuation_override']=selection['selected'] or 'B'
            j['mission17'].update(stage='baseline',prospective_hook=False,expected_prefix_sha256=p['prefix_sha256'],baseline=name,verification=selection)
            jobs.append(j)
    assert len(jobs)==936
    immutable(BASE/'STUDENTS_JOBS.json',jobs)

if __name__=='__main__':
    import sys
    {'teach':teach,'fit':fit_all,'assign':assignments}[sys.argv[1]]()
