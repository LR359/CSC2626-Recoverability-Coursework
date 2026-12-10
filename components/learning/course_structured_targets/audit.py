import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from .common import ROOT,BASE,OLD,CONFIG,read,write,sha,verify
from .decompose import run_profile,summarize

def freeze():
    from course_decision_value.common import verify as verify_old
    verify_old();assert not (BASE/'REGISTRATION.json').exists()
    original=read(OLD/'REGISTRATION.json')
    sources=dict(original['sources'])
    for p in (ROOT/'course_structured_targets').glob('*.py'):sources[str(p.relative_to(ROOT))]=sha(p)
    evidence={str((OLD/n).relative_to(ROOT)):sha(OLD/n) for n in ['RESULTS.json','LIBRARY_DIAGNOSTIC.json','REGISTRATION.json']}
    for job in read(OLD/'JOBS.json'):
        for n in ['initial.json','contacts.json']:
            p=OLD/'runs'/job['tag']/n;evidence[str(p.relative_to(ROOT))]=sha(p)
    write(BASE/'REGISTRATION.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),config_sha256=sha(CONFIG),sources=sources,evidence=evidence,
        scope='Registered before computing decomposed targets. Source Mission 19 results have already been inspected; no fresh confirmation claim. All diagnostic thresholds fixed before TRAIN analysis.'))
    (BASE/'profiles').mkdir(exist_ok=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','train','validation']);a=p.parse_args()
    if a.stage=='freeze':freeze();return
    cfg=verify()
    if a.stage=='validation':assert (BASE/'TRAIN_RESULTS.json').exists(), 'TRAIN must be analyzed first'
    source=read(OLD/'RESULTS.json');profiles=[p for p in source['profiles'] if p['split']==a.stage]
    with ProcessPoolExecutor(max_workers=4) as pool:result=list(pool.map(run_profile,profiles))
    summary=summarize(result,cfg)
    write(BASE/(a.stage.upper()+'_RESULTS.json'),summary)
    print('SUMMARY', {k:v for k,v in summary.items() if k!='pairs'},flush=True)
    if a.stage=='validation':
        train=read(BASE/'TRAIN_RESULTS.json');diag=read(OLD/'LIBRARY_DIAGNOSTIC.json')['committed_interval_envelope_diagnostic']
        hold_exact=all(all(p['shared_postdecision_hold_exact'].values()) for p in diag['rows'])
        assert hold_exact
        go=train['information_gate'] and summary['information_gate']
        write(BASE/'RESULTS.json',dict(complete=True,source_profiles=36,source_executions=432,registration_sha256=sha(BASE/'REGISTRATION.json'),
            train={k:v for k,v in train.items() if k!='pairs'},validation={k:v for k,v in summary.items() if k!='pairs'},
            committed_intervals_exact=hold_exact,decision='GO_FRESH_HEADROOM_PILOT' if go else 'NO_GO_TARGET_INFORMATION',
            learning_authorized_by_result=False,scope='Offline decomposition of previously inspected development data. No new drives or learned improvement.'))

if __name__=='__main__':main()
