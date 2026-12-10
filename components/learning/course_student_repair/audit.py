"""TRAIN-only frozen-model loss/gradient diagnosis; no model optimization."""
import collections
import hashlib
import numpy as np
import torch
from course_successor_students.train_fixed import dataset
from course_successor_students.extension_model import TwoHeadStudent
from course_comparison.data import FEATURES
from .common import BASE,OLD,parent,read,write,sha


def batch(rs,arrays,name,libs):
    x=np.zeros((len(rs),max(len(arrays[r['id']]) for r in rs),100),np.float32)
    for i,r in enumerate(rs):x[i,:len(arrays[r['id']])]=arrays[r['id']]
    return (torch.tensor(x,device='cuda'),torch.tensor([len(arrays[r['id']]) for r in rs],device='cuda'),
            torch.tensor([r['head'] for r in rs],device='cuda'),
            torch.tensor([libs[r['head']].index(r['targets'][name]) for r in rs],device='cuda'))


def main():
    cfg=parent();records,arrays=dataset('post');torch.set_num_threads(4)
    assert torch.cuda.is_available();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    libs=[cfg['plans'],cfg['aggregation']['continuation_library']];output=[];neighbors=[]
    for path in sorted((OLD/'models_post_v2').glob('*/student.pt')):
        name=path.parent.name;model=TwoHeadStudent().cuda().train()  # No dropout; cuDNN requires train mode for recurrent gradients.
        model.load_state_dict(torch.load(path,map_location='cuda',weights_only=False)['state_dict'])
        train=[r for r in records if r['split']=='train' and r['targets'].get(name) is not None]
        groups={
            'original_initial':[r for r in train if r['source']=='original' and r['head']==0],
            'original_successor':[r for r in train if r['source']=='original' and r['head']==1],
            'learner_braking':[r for r in train if r['source']=='learner' and r['targets'][name]=='B_g06'],
            'learner_evasion':[r for r in train if r['source']=='learner' and r['targets'][name]=='R_d16']}
        allb=batch(train,arrays,name,libs)
        with torch.no_grad():
            activations=torch.tanh(model.encoder(allb[0]));sat=float((activations.abs()>.95).float().mean())
        stats={};grads={}
        params=[p for n,p in model.named_parameters() if not n.startswith(('head.','successor_head.'))]
        total_learner=sum(len(groups[k]) for k in ['learner_braking','learner_evasion'])
        for key,rs in groups.items():
            if not rs:continue
            b=batch(rs,arrays,name,libs);logits=model(*b[:3]);loss=torch.nn.functional.cross_entropy(logits,b[-1])
            grad=torch.autograd.grad(loss,params)
            g=torch.cat([v.flatten() for v in grad]);grads[key]=g.detach()
            weights=.25 if key.startswith('original') else .5*len(rs)/total_learner
            stats[key]=dict(count=len(rs),ce=float(loss.detach()),correct=int((logits.argmax(-1)==b[-1]).sum()),
                true_probability_mean=float(logits.softmax(-1).gather(1,b[-1][:,None]).mean().detach()),
                shared_gradient_norm=float(g.norm()),explicit_loss_weight=weights,weighted_gradient_norm=float(g.norm())*weights)
        cos={}
        for key,g in grads.items():
            if key=='learner_braking':continue
            h=grads['learner_braking'];cos[key]=float(torch.dot(g,h)/(g.norm()*h.norm()+1e-30))
        combined=sum(grads[k]*stats[k]['explicit_loss_weight'] for k in grads)
        bgrad=grads['learner_braking']
        output.append(dict(model=name,checkpoint_sha256=sha(path),groups=stats,encoder_tanh_saturated_fraction=sat,
            brake_gradient_cosines=cos,combined_shared_gradient_norm=float(combined.norm()),
            combined_vs_brake_cosine=float(torch.dot(combined,bgrad)/(combined.norm()*bgrad.norm()+1e-30))))
        for r in groups['learner_braking']:
            x=arrays[r['id']];candidates=[s for s in groups['learner_evasion'] if arrays[s['id']].shape==x.shape]
            nearest=min(candidates,key=lambda s:float(np.mean((arrays[s['id']]-x)**2)))
            delta=x[-1]-arrays[nearest['id']][-1];ix=np.argsort(abs(delta))[-8:][::-1]
            neighbors.append(dict(model=name,braking_id=r['id'],group=r['group'],nearest_evasion=nearest['id'],
                distinct_history_sha256=hashlib.sha256(x.tobytes()).hexdigest(),history_rms=float(np.sqrt(np.mean((x-arrays[nearest['id']])**2))),
                ego_speed_difference_mps=float(delta[0]*35),largest_final_feature_differences=[dict(feature=(FEATURES+['active'])[i],normalized_delta=float(delta[i])) for i in ix]))
    result=dict(source_sha256=sha(__file__),device=torch.cuda.get_device_name(),records=output,nearest_histories=neighbors,
        learner_validation_examples=sum(r['source']=='learner' and r['split']=='validation' for r in records),
        scope='Frozen TRAIN models and labels only. Gradients describe endpoints, not causal identification of optimization failure. No update or validation/test selection.')
    write(BASE/'TRAIN_AUDIT.json',result)
    for r in output:print(r['model'],{k:(round(v['ce'],4),round(v['weighted_gradient_norm'],4)) for k,v in r['groups'].items()},'net/brake cosine',round(r['combined_vs_brake_cosine'],4),flush=True)

if __name__=='__main__':main()
