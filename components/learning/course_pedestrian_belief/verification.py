"""Closure accounting and prospective-input replay, preserving all assigned failures."""
import hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .common import *
from .audit import load
from .online import encode_request

def one(job):
    path=BASE/'B04/runs'/job['tag'];q=read(path/'qualification.json');barrier=read(path/'command_barrier.json')
    result=read(path/'result.json');terminal=read(path/'terminal_review.json')
    checks=dict(complete=result['completed'] and result['frames']==1400 and result['duration_s']==28.,
        trace_hash=sha(path/'trace.jsonl.gz')==q['trace_sha256'],
        checked_commands=barrier['pending']==0 and barrier['extra_ticks']==0 and barrier['commands']>0,
        policy_replay=q['policy_replay_max_error']<1e-9,delivery_replay=q['delivery_replay_exact'],
        terminal_review=terminal['time_s']==28.,configuration=sha(ROOT/job['config'])==job['sha256'])
    forecasts=[]
    if job['split']=='confirmation':
        for phase in ['cue','query']:
            f=read(path/f'forecast_{phase}.json');key=f['request_key'];request=read(SSD/'inference'/(key+'.json'))
            array=SSD/'inference'/(key+'.npz')
            checks[phase+'_forecast']=f['inference']['freeze_sha256']==sha(BASE/'MODEL_FREEZE.json') and f['array_sha256']==sha(array)
            forecasts.append(dict(phase=phase,key=key,forecast_sha256=sha(path/f'forecast_{phase}.json'),array_sha256=sha(array)))
        # Every nominal anchor has its public tensors independently reconstructed.
        if job['response']=='nominal':
            rows=load(path);spec=read(path/'scenario.json')
            for phase,field in [('cue','original_cue_s'),('query','query_time_s')]:
                index=next(i for i,r in enumerate(rows) if r['public_policy'][field] is not None)
                x,a,c,header=encode_request(rows[:index+1],spec,phase)
                key=hashlib.sha256(x.tobytes()+a.tobytes()+c.tobytes()+json.dumps(header,sort_keys=True).encode()).hexdigest()
                checks[phase+'_input_exact']=key==read(path/f'forecast_{phase}.json')['request_key']
    return dict(tag=job['tag'],status=q['status'],checks=checks,pass_all=all(checks.values()),
        trace_sha256=q['trace_sha256'],forecasts=forecasts)

def main():
    cfg=read(CONFIG/'study_v1.json');reg=read(BASE/'REGISTRATION.json');learn=read(BASE/'LEARNING_REGISTRATION.json');frozen=read(BASE/'MODEL_FREEZE.json')
    checks=dict(main_protocol=sha(CONFIG/'study_v1.json')==reg['protocol_sha256'],
        development_manifest=sha(CONFIG/'development_v1.json')==reg['development_sha256'],
        confirmation_manifest=sha(CONFIG/'confirmation_v1.json')==reg['confirmation_sha256'],
        physical_sources=all(sha(ROOT/p)==h for p,h in reg['physical_sources'].items()),
        learning_sources=all(sha(ROOT/p)==h for p,h in learn['sources'].items()),
        learning_data=sha(BASE/'development_data.npz')==learn['data_sha256'] and sha(BASE/'development_data.json')==learn['metadata_sha256'],
        learning_freeze=sha(BASE/'LEARNING_REGISTRATION.json')==frozen['learning_registration_sha256'],
        checkpoints=all(sha(ROOT/f['checkpoint'])==f['sha256'] for f in frozen['fits']),
        fits=len(frozen['fits'])==len(learn['arms'])*3)
    fits=[]
    for f in frozen['fits']:
        r=read((ROOT/f['checkpoint']).parent/'receipt.json')
        fits.append(dict(arm=f['arm'],seed=f['seed'],updates=r['updates'],reload_exact=r['checkpoint_reload_exact']))
    checks['fixed_endpoint_reload']=all(r['updates']==600 and r['reload_exact'] for r in fits)
    with ProcessPoolExecutor(max_workers=4) as pool:references=list(pool.map(one,cfg['jobs']))
    checks['all_assignments']=len(references)==1152 and all(r['pass_all'] for r in references)
    for stage in ['development','confirmation']:
        data=read(BASE/f'{stage}_data.json');s=data['summary']
        checks[stage+'_data_complete']=s['assigned']==s['completed']
        checks[stage+'_public_matching']=s['policy_mismatches']==0 and s['invalid_information']==0
        checks[stage+'_measured_prefix']=s['pulse_prefixes_without_measured_braking']==0
    attempts=[]
    for p in (SSD/'logs').glob('attempts_sync*.jsonl'):
        attempts.extend(json.loads(line) for line in p.read_text().splitlines() if line.strip())
    confirmations=[a for a in attempts if any(a['tag']==j['tag'] and j['split']=='confirmation' for j in cfg['jobs'])]
    checks['freeze_before_confirmation']=bool(confirmations) and min(a['started'] for a in confirmations)>frozen['frozen_time_unix']
    record=dict(pass_all=all(checks.values()),checks=checks,references=references,fits=fits,
        assigned_references=1152,physics_ticks=1152*1400,prospective_forecasts=sum(len(r['forecasts']) for r in references),
        public_input_replays=144*2,
        scope='Hashes, complete coverage, policy-request and observation-delivery replay, command barriers, counterfactual prefix matching, post-final-tick review, exact public-input reconstruction. Does not claim replay of NativeTracker internal actuator state or numerical timestep convergence.',
        model_freeze_sha256=sha(BASE/'MODEL_FREEZE.json'))
    write(BASE/'CLOSURE_VERIFICATION.json',record)
    print('Closure verification',record['pass_all'],checks,flush=True)
    assert record['pass_all'],'Review named closure checks; never relabel invalid evidence as supported'

if __name__=='__main__':main()
