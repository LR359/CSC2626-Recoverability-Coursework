"""Engineering tests use historical pilot only, never new confirmation labels."""
import copy,time
import numpy as np
import torch
from .common import ROOT,BASE,read,write,sha,trace
from .model import Predictor
from .learning import loss,predictions
from course_successor_learning.dataset import Dataset
from course_post_action.interface import snapshot

def main():
    torch.set_num_threads(4);assert torch.cuda.is_available()
    old=ROOT/'reports/course_post_action_v1';data=Dataset(old,'pilot');b=data.batch([0,2,8,10])
    audit={r['id']:r for r in read(old/'RESULTS.json')['records']}
    for i,p in enumerate(b['profiles']):
        path=old/'runs'/p['anchor'];rows=trace(path);job=read(path/'job.json')['job'];q=data.controllers[p['anchor']]['query_time_s']
        b['snapshots'][i]=snapshot(job,read(path/'physics.json'),rows,q)
    b['context']=torch.tensor([[float(p['prefix']=='cue/BR'),float(p['prefix']!='cue/BR'),p['horizon_s']/2] for p in b['profiles']],device='cuda')
    b['progress']=torch.tensor([[o['progress_m']/500 for o in audit[p['id']]['outcomes']] for p in b['profiles']],device='cuda')
    b['no_terminal']=b['targets'].clone()
    weights=read(ROOT/'configs/course_post_action_learning/study_v1.json')['learning']['weights'];results=[]
    for arm in ['direct_conditioned','trained_cv_clock','equal_label_causal','full_profile_causal','equal_label_no_terminal']:
        torch.manual_seed(17);m=Predictor(arm,np.zeros(99,np.float32),np.ones(99,np.float32)).cuda()
        start=time.time();value,terms=loss(m,b,weights,torch.Generator().manual_seed(17));value.backward()
        gradient=sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None)
        assert torch.isfinite(value) and np.isfinite(gradient) and gradient>0
        with torch.no_grad():
            before=predictions(m,b,False)['forecast'];poison=dict(b,obs=b['obs'].clone(),action=b['action'].clone())
            for i,q in enumerate(b['query'].tolist()):poison['obs'][i,q+1:]=12345;poison['action'][i,q:]=-12345
            after=predictions(m,poison,False)['forecast']
        assert all(np.array_equal(before[k],after[k]) for k in before)
        results.append(dict(arm=arm,loss=float(value.detach()),gradient_l1=gradient,future_poisoning_exact=True,seconds=time.time()-start))
    write(BASE/'INTERFACE_PREFLIGHT.json',dict(pass_=True,device=torch.cuda.get_device_name(0),torch=torch.__version__,fits=False,profiles=4,arms=results,
        scope='Historical pilot only, random initialization, no optimization or prediction-accuracy claim.',source_sha256=sha(__file__)))
    print('CUDA INTERFACE PASS',results,flush=True)
if __name__=='__main__':main()
