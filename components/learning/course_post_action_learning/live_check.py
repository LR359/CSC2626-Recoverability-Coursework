"""Reproduce the prospective-input contract on historical pilot evidence only."""

def main():
    import copy
    import numpy as np
    import torch
    from course_post_action_learning.common import ROOT,BASE,read,write,sha,trace
    from course_post_action_learning.inference import query_batch
    from course_post_action_learning.model import Predictor
    from course_post_action_learning.learning import predictions
    from course_post_action_learning.runtime import ContinuationStudent,student_features
    from course_post_action_learning.students import Student,probabilities
    from course_post_action_learning.data import student_history
    from course_successor_learning.dataset import Dataset
    from course_post_action.interface import snapshot
    old=ROOT/'reports/course_post_action_v1';data=Dataset(old,'pilot');index=next(i for i,p in enumerate(data.profiles) if p['timing_condition']=='post_action' and p['prefix']=='BR/h0.5/R_d16')
    b=data.batch([index]);p=b['profiles'][0];path=old/'runs'/p['anchor'];job=read(path/'job.json')['job'];rows=trace(path);q=data.controllers[p['anchor']]['query_time_s'];end=q+p['horizon_s']
    job['mission17']=dict(profile='engineering',plan_index=1);job['policy']['parameters']['plan_index']=1
    payload=dict(job=job,rows=copy.deepcopy(rows[:round(q/.02)])+[dict(pre_time_s=q,observation=copy.deepcopy(rows[round(q/.02)]['observation']))],query=q,physics=read(path/'physics.json'))
    live=query_batch(payload);b['context']=live['context'];b['snapshots']=[snapshot(job,payload['physics'],rows,q)]
    assert b['intervals']==live['intervals'] and torch.equal(b['query'],live['query'])
    torch.set_num_threads(4);records=[]
    for arm in ['direct_conditioned','trained_cv_clock','equal_label_causal','full_profile_causal','equal_label_no_terminal']:
     torch.manual_seed(17);model=Predictor(arm,np.zeros(99,np.float32),np.ones(99,np.float32)).cuda().eval()
     with torch.no_grad():a=predictions(model,b,False)['forecast'];v=predictions(model,live,False)['forecast']
     error=max(float(abs(a[k]-v[k]).max()) for k in a);assert error==0,error;records.append(dict(arm=arm,live_cue_vs_archived_prefix_error=error))
    # NumPy deployed observer versus offline student history, including cue reset and plan/time channels.
    torch.manual_seed(17);model=Student();state={k:v.detach().numpy() for k,v in model.state_dict().items()};weights='/tmp/m17-engineering-student.npz'
    np.savez(weights,input_mean=np.zeros(103,np.float32),input_scale=np.ones(103,np.float32),**state)
    d=copy.deepcopy(job['policy']);d['parameters'].pop('continuation_override');d['parameters'].update(student_weights=weights,continuations=['B_g06','B','R_d16','R','BR_s02_d18','BR'],plan_index=1)
    policy=ContinuationStudent(d,job['ego_speed_kmh']/3.6)
    for row in rows[:round(end/.02)+1]:policy.prepare(row['pre_time_s'],row['observation'],row['pre_time_s']>=q-1e-8)
    x=student_history(rows,q,end,1);offline=probabilities(weights,x);error=float(abs(policy.student_probabilities-offline).max());assert error==0,error
    write(BASE/'LIVE_INPUT_CONTRACT.json',dict(pass_=True,source_sha256=sha(__file__),engineering_source='Historical pilot only; no fitted model or new confirmation outcomes',forecast=records,student_online_vs_offline_error=error,rows=len(x)))
    print('LIVE INPUT CONTRACT PASS',records,error)

if __name__=='__main__':main()
