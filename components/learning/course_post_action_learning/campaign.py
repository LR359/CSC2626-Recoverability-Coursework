"""Stage gates for full Mission 17; confirmation never runs before frozen fits."""
import argparse,subprocess,sys,time,copy
from .common import ROOT,BASE,CONFIG,read,write,sha,verify,immutable,trace
from .physical import assigned

def run(module,*args,python='.venv-m07/bin/python'):
    subprocess.run([str(ROOT/python),'-u','-m','course_post_action_learning.'+module]+list(args),cwd=str(ROOT),check=True)

def preflight():
    from course_post_action.analyze import timing_audit,prefix_hash
    from course_successor_learning.prefix_validity import inspect_anchor
    from course_successor_students.aggregation import prefix_flags
    jobs=assigned('preflight');states={};pairs={};ticks=0;records=[]
    for j in jobs:
        p=BASE/'runs'/j['tag'];prov=read(p/'provenance.json');rows=trace(p);r=read(p/'reference.json');q=r['original_query_s'];ev=prov['replay']['event'];end=ev['time_s']
        assert len(rows)==1400 and max(prov['replay']['maximum_errors'].values())<=1e-9;ticks+=len(rows)
        digest=prefix_hash(rows,end);key=j['mission17']['profile']
        if key in states:assert states[key]==digest
        else:states[key]=digest
        pair=j['timing_pilot']['plan'];early=prefix_hash(rows,q+1.)
        if pair in pairs:assert pairs[pair]==early
        else:pairs[pair]=early
        timing=timing_audit(rows,ev,q);flags=prefix_flags(inspect_anchor(p),end)
        if j['timing_condition']=='post_action':assert timing['post_action_pass'] and flags['physical_valid'] and flags['safety_valid']
        records.append(dict(tag=j['tag'],timing=timing,prefix=flags,status=r['status'],contact=r['ego_contact']))
    immutable(BASE/'PREFLIGHT_VERIFICATION.json',dict(pass_=True,assigned=len(jobs),replayed_ticks=ticks,states=len(states),pairs=len(pairs),records=records))
    print('PHYSICAL PREFLIGHT PASS',len(jobs),ticks,flush=True)

def freeze_learning():
    assert read(BASE/'INTERFACE_PREFLIGHT.json')['pass_'] and read(BASE/'PREFLIGHT_VERIFICATION.json')['pass_']
    assert read(BASE/'LIVE_INPUT_CONTRACT.json')['pass_']
    assert (BASE/'train_data.json').exists() and (BASE/'validation_data.json').exists()
    files=list((ROOT/'course_post_action_learning').glob('*.py'))
    immutable(BASE/'LEARNING_FREEZE.json',dict(protocol_sha256=sha(CONFIG),sources={str(p.relative_to(ROOT)):sha(p) for p in sorted(files)},
        data={s:{k:sha(BASE/(s+'_'+k)) for k in ['data.json','data.npz','controllers.pkl','students.npz']} for s in ['train','validation']},
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),checkpoint='600 fixed updates; no confirmation collected',gpu='RTX 5090 CUDA'))

def verify_learning():
    f=read(BASE/'LEARNING_FREEZE.json')
    assert sha(CONFIG)==f['protocol_sha256']
    for n,h in f['sources'].items():assert sha(ROOT/n)==h,n
    for s,files in f['data'].items():
        for k,h in files.items():assert sha(BASE/(s+'_'+k))==h

def train_all():
    verify_learning();cfg=read(CONFIG)
    # Six isolated fits share the 5090; seeds/data/update streams remain local.
    # This uses spare CPU capacity for detached controllers and batches neural
    # rollouts on CUDA. No comparison is selected by runtime or accuracy.
    queue=[(a,z) for a in cfg['learning']['arms'] for z in cfg['learning']['seeds']
           if not (BASE/'models'/('%s_seed%d'%(a,z))/'RESULTS.json').exists()]
    active=[];failed=[]
    while queue or active:
        while queue and len(active)<6 and not failed:
            arm,seed=queue.pop(0)
            h=(BASE/'logs'/('fit_%s_seed%d.log'%(arm,seed))).open('a')
            process=subprocess.Popen([str(ROOT/'.venv-m07/bin/python'),'-u','-m','course_post_action_learning.learning','--arm',arm,'--seed',str(seed)],cwd=str(ROOT),stdout=h,stderr=subprocess.STDOUT)
            active.append((arm,seed,process,h))
        remaining=[]
        for arm,seed,process,h in active:
            code=process.poll()
            if code is None:remaining.append((arm,seed,process,h))
            else:
                h.close()
                if code:failed.append(dict(arm=arm,seed=seed,code=code))
        active=remaining
        if failed and not active:raise RuntimeError('Incomplete fits retained: '+str(failed))
        if active:time.sleep(2)
    run('students','teach');run('students','fit')

def freeze_confirmation():
    verify_learning();cfg=read(CONFIG);assert len(read(BASE/'STUDENTS_COMPLETE.json')['fits'])==12
    checkpoints={}
    for arm in cfg['learning']['arms']:
        for seed in cfg['learning']['seeds']:
            p=BASE/'models'/('%s_seed%d'%(arm,seed))/'model.pt';checkpoints[str(p.relative_to(BASE))]=sha(p)
    for teacher in cfg['student']['teachers']:
        for seed in cfg['student']['seeds']:
            for name in ['student.pt','student_numpy.npz']:
                p=BASE/'students'/('%s_seed%d'%(teacher,seed))/name;checkpoints[str(p.relative_to(BASE))]=sha(p)
    assert not any((BASE/'runs'/j['tag']/'reference.json').exists() for j in assigned('confirmation'))
    immutable(BASE/'CONFIRMATION_FREEZE.json',dict(checkpoints=checkpoints,source_freeze_sha256=sha(BASE/'LEARNING_FREEZE.json'),protocol_sha256=sha(CONFIG),
        analysis_sha256=sha(ROOT/'course_post_action_learning/analysis.py'),inference_sha256=sha(ROOT/'course_post_action_learning/inference.py')))

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['preflight','development','fit','confirmation','students','demos','close']);a=p.parse_args();verify()
    if a.phase in ['confirmation','students','demos','close']:
        verify_learning()
        if (BASE/'CONFIRMATION_FREEZE.json').exists():
            for name,digest in read(BASE/'CONFIRMATION_FREEZE.json')['checkpoints'].items():assert sha(BASE/name)==digest,name
    if a.phase=='preflight':preflight()
    elif a.phase=='development':
        assert read(BASE/'PREFLIGHT_VERIFICATION.json')['pass_']
        run('physical','--stage','development',python='.venv/bin/python')
        for split in ['train','validation']:
            if not (BASE/(split+'_data.json')).exists():run('data',split)
    elif a.phase=='fit':
        run('audit');freeze_learning();train_all()
    elif a.phase=='confirmation':
        if not (BASE/'CONFIRMATION_FREEZE.json').exists():freeze_confirmation()
        run('physical','--stage','confirmation',python='.venv/bin/python')
        if not (BASE/'confirmation_data.json').exists():run('data','confirmation')
    elif a.phase=='students':
        run('students','assign');run('physical','--stage','students',python='.venv/bin/python')
    elif a.phase=='demos':
        run('demos','assign');run('physical','--stage','demos',python='.venv/bin/python');run('demos','verify')
    elif a.phase=='close':
        if not (BASE/'RESULTS.json').exists():run('analysis')
        print('ANALYSIS_READY: waiting for agent visual inspection and evidence interpretation',flush=True)
        while not all((BASE/name).exists() for name in ['VISUAL_VERIFICATION.json','INTERPRETATION.md','DEMO_SUMMARY.json']):time.sleep(10)
        assert read(BASE/'VISUAL_VERIFICATION.json')['pass_']
        if not (BASE/'RELEASE.json').exists():run('release')
if __name__=='__main__':main()
