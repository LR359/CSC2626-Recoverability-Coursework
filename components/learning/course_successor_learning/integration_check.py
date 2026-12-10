"""CUDA forward/backward smoke on excluded pilot data; no optimizer or fitting."""
import copy
import hashlib
import torch
from .common import ROOT, write, sha
from .dataset import Dataset
from .learning import ARMS, training_loss, encode
from .rollout import causal_batch
from course_dynamics_repair.model import WorldModel


def weight_digest(model):
    h=hashlib.sha256()
    for key,value in model.state_dict().items():
        h.update(key.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    base=ROOT/'reports/course_successor_learning_v2'
    data=Dataset(base,'pilot')
    indices=[i for i,p in enumerate(data.profiles) if p['horizon_s']>0 and p['prefix']=='BR']
    assert len(indices)==6
    batch=data.batch(indices)
    weights=dict(actual_margin=1.,prediction=1.,rollout=1.,imagined_margin=.3,actual_pair=.1,imagined_pair=.1,variance=.01)
    receipt=[]
    for arm in ARMS:
        torch.manual_seed(17);model=WorldModel(99,8,64).cuda();before=weight_digest(model)
        model.train();loss,terms=training_loss(model,batch,arm,weights,torch.Generator().manual_seed(17))
        loss.backward()
        gradients={name:float(p.grad.norm()) for name,p in model.named_parameters() if p.grad is not None}
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert weight_digest(model)==before
        receipt.append(dict(arm=arm,loss=float(loss.detach()),terms={k:float(v.detach()) for k,v in terms.items()},
            gradients=gradients,weights_unchanged=True))
    model.eval()
    poisoned=dict(batch,obs=batch['obs'].clone(),action=batch['action'].clone())
    for i,q in enumerate(batch['query'].tolist()):
        poisoned['obs'][i,q+1:]=10000.;poisoned['action'][i,q:]=-9999.
    with torch.no_grad():
        _,initial,_=encode(model,batch);_,changed,_=encode(model,poisoned)
        assert torch.equal(initial,changed)
        one,_,_=causal_batch(model,initial,batch['snapshots'],batch['packets'],batch['intervals'])
        two,_,_=causal_batch(model,changed,batch['snapshots'],batch['packets'],batch['intervals'])
        assert torch.equal(one,two)
    write(base/'LEARNING_INTEGRATION_CHECK.json',dict(pass_=True,arms=receipt,profiles=6,
        future_data_poisoning_invariant=True,optimizer_updates=0,dataset_sha256=sha(base/'pilot_data.json'),
        device=torch.cuda.get_device_name(),scope='Excluded engineering pilot only; finite real-history gradients and causal isolation, no learned effectiveness claim.'))
    print('CUDA integration passed: seven arms, no fitting, future-input isolation',flush=True)


if __name__=='__main__':main()
