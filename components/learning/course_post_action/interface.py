"""Engineering-only world-model data and causal adapter qualification.

No optimization is performed. All snapshots end before the original cue; their
policy has only the declared initial plan, never a future continuation choice.
"""
import copy
import math
import pickle
import numpy as np
from .common import ROOT,BASE,read,write,sha,trace,verify
from .runtime import PostActionSuccessor
from course_transfer.adapter import Adapter
from course_successor_students.two_decision import TwoDecisionSelector
from course_successor_learning.audit import history_view
from course_comparison.data import descriptor, FEATURES, DESC


class PrefixOnlySelector(TwoDecisionSelector):
    def choose_successor(self,t,packet):
        raise RuntimeError('Future continuation choice is forbidden inside a prefix rollout')


def snapshot(job,physics,rows,query):
    safe_job=copy.deepcopy(job)
    safe_job['policy']['parameters'].pop('continuation_override',None)
    a=Adapter(dict(safe_job,policy=dict(family='B',parameters={})),physics)
    a.job=safe_job
    a.policy=PrefixOnlySelector(safe_job['policy'],job['ego_speed_kmh']/3.6)
    a.successor=PostActionSuccessor(safe_job)
    for row in rows[:round(query/.02)]:
        _,command,_=a.step(row['pre_time_s'],row['observation'])
        assert max(abs(command[k]-row['applied']['ego'][k]) for k in ['throttle','brake','steer'])<=1e-9
    assert a.query is None
    return a


def pack():
    cfg=verify();result=read(BASE/'RESULTS.json')
    assert result['mechanical_gate'],'Causal interface requires verified physical timing'
    assert not (BASE/'pilot_data.json').exists()
    arrays={};profiles=[];controllers={}
    for r in result['records']:
        path=BASE/'runs'/r['anchor'];rows=trace(path);job=read(path/'job.json')['job']
        q=r['timing']['query_s'];end=r['timing']['decision_s'];key=r['id']
        view,qi=history_view(rows,q,end)
        # Preserve prefix invalidity at its first tick; never substitute a good suffix.
        first=min([int(k) for k in r['prefix']['invalid']] or [10**20])
        view['valid']=np.asarray([round(float(t)/.02)<=first for t in view['time'][1:]],np.float32)
        arrays.update({key+'_'+k:v for k,v in view.items()})
        lookup={p['id']:p for p in cfg['library']}
        descriptors=[]
        for o in r['outcomes']:
            p=copy.deepcopy(lookup[o['action']]);p['parameters']['relative_lateral_start']=True
            descriptors.append(descriptor(p,True).tolist())
        profiles.append(dict(id=key,group=r['group'],context=r['context'],split='pilot',anchor=r['anchor'],
            prefix=r['plan'],timing_condition=r['condition'],horizon_s=end-q,query_index=qi,successor_index=len(view['time'])-1,
            policies=[o['action'] for o in r['outcomes']],descriptors=descriptors,
            targets=[float(np.clip(o['margin'],-2,2)) for o in r['outcomes']],mask=[o['status']!='UNRESOLVED' for o in r['outcomes']],
            members=[o['tag'] for o in r['outcomes']]))
        a=snapshot(job,read(path/'physics.json'),rows,q)
        controllers[r['anchor']]=dict(adapter=a,packet=copy.deepcopy(rows[round(q/.02)]['observation']),
            query_time_s=q,trace_sha256=sha(path/'trace.jsonl.gz'))
        # The scrubbed snapshot must still reproduce every prefix request/control.
        replay=copy.deepcopy(a)
        for row in rows[round(q/.02):round(end/.02)]:
            request,command,_=replay.step(row['pre_time_s'],row['observation'])
            target=row['control_info']['ego'];pending=target['queue'];raw=target.get('raw_request') or (pending[-1]['request'] if pending else target['request'])
            assert max(abs(command[k]-row['applied']['ego'][k]) for k in ['throttle','brake','steer'])<=1e-9
            assert max(abs(request[k]-raw[k]) for k in ['ax','target_d'])<=1e-9
        assert not replay.successor.second_done
    np.savez_compressed(BASE/'pilot_data.npz',**arrays)
    with (BASE/'pilot_controllers.pkl').open('wb') as f:pickle.dump(controllers,f)
    write(BASE/'pilot_data.json',dict(profiles=profiles,features=FEATURES,descriptor_fields=DESC,
        arrays_sha256=sha(BASE/'pilot_data.npz'),controllers_sha256=sha(BASE/'pilot_controllers.pkl'),
        source_sha256=sha(__file__),scope='Engineering pilot only; no fitting or validation claim. Snapshot excludes continuation overrides and accepts only causal public feedback.'))


def check():
    import torch
    from course_dynamics_repair.model import WorldModel
    from course_successor_learning.dataset import Dataset
    from course_successor_learning.rollout import causal_batch
    from course_successor_learning.learning_v2 import encode,head
    assert torch.cuda.is_available(),'Use the RTX 5090 for the batched neural interface qualification'
    torch.set_num_threads(4);torch.manual_seed(17)
    data=Dataset(BASE,'pilot');model=WorldModel(99,8,64).cuda()
    records=[]
    for start in range(0,len(data.profiles),4):
        batch=data.batch(list(range(start,min(start+4,len(data.profiles)))))
        _,initial,_=encode(model,batch)
        imagined,controls,flags=causal_batch(model,initial,batch['snapshots'],batch['packets'],batch['intervals'])
        predictions=head(model,imagined,batch)
        loss=predictions.square().mean();model.zero_grad();loss.backward()
        gradient=sum(float(p.grad.detach().abs().sum()) for p in model.parameters() if p.grad is not None)
        assert torch.isfinite(predictions).all() and math.isfinite(gradient) and gradient>0
        # Future recorded inputs are poisoned; causal query representation and
        # generated controls/predictions must remain identical.
        poisoned=dict(batch,obs=batch['obs'].clone(),action=batch['action'].clone())
        for i,q in enumerate(batch['query'].tolist()):
            poisoned['obs'][i,q+1:]=12345.
            poisoned['action'][i,q:]=-12345.
        with torch.no_grad():
            _,initial2,_=encode(model,poisoned)
            imagined2,controls2,_=causal_batch(model,initial2,batch['snapshots'],batch['packets'],batch['intervals'])
            assert torch.equal(initial.detach(),initial2)
            assert torch.equal(imagined.detach(),imagined2)
            assert all(np.array_equal(a,b) for a,b in zip(controls,controls2))
        records.append(dict(profiles=[p['id'] for p in batch['profiles']],finite_gradient_l1=gradient,
            future_poisoning_exact=True,control_ticks=[len(c) for c in controls],flags=flags))
    write(BASE/'INTERFACE_VERIFICATION.json',dict(pass_=True,profiles=len(data.profiles),batches=records,
        gpu=torch.cuda.get_device_name(0),torch_version=torch.__version__,cuda_version=torch.version.cuda,
        data_sha256=sha(BASE/'pilot_data.json'),source_sha256=sha(__file__),trained=False,
        scope='Exact actual-feedback prefix replay, finite CUDA gradients and future-input isolation. Random initialized model; no prediction-quality or learned-policy improvement claim.'))
    print('CAUSAL INTERFACE VERIFIED',len(data.profiles),flush=True)

if __name__=='__main__':
    # Pickles must reference the importable module, not the command __main__.
    from course_post_action.interface import pack,check
    pack();check()
