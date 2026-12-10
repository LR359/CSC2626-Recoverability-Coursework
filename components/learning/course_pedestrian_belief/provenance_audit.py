"""Verify archived sources and prospective forecast timing without changing outcomes."""
import hashlib
from course_pedestrian_belief.common import *
from course_pedestrian_belief.audit import load

def main():
    cfg=read(CONFIG/'study_v1.json');archives={};rows=[]
    for j in cfg['jobs']:
        p=BASE/'B04/runs'/j['tag'];source=read(p/'source.json');record=read(p/'source_archive.json')
        key=hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()
        assert key==record['sha256']
        shared={n:h for n,h in cfg['source_sha256'].items() if n in source}
        assert all(source[n]==h for n,h in shared.items()),j['tag']
        if key not in archives:
            folder=Path(record['path']);checks={name:sha(folder/name)==h for name,h in source.items()}
            assert all(checks.values()),key
            archives[key]=dict(files=len(checks),pass_all=True)
        timing=[]
        if j['split']=='confirmation':
            trace=load(p)
            for phase,field in [('cue','original_cue_s'),('query','query_time_s')]:
                f=read(p/f'forecast_{phase}.json');sample=next(r for r in trace if r['public_policy'][field] is not None)
                checks=dict(sample_time=f['sample_time_s']==sample['time_s'],pre_frame=f['pre_frame']==sample['pre_frame'],
                    inference_before_record=f['inference']['ended_unix']<=f['recorded_unix'],
                    forecast_before_complete_outcome=f['recorded_unix']<=(p/'result.json').stat().st_mtime)
                assert all(checks.values()),(j['tag'],phase,checks)
                timing.append(dict(phase=phase,checks=checks,sample_time_s=f['sample_time_s'],pre_frame=f['pre_frame']))
        rows.append(dict(tag=j['tag'],source_archive=key,registered_source_hashes_checked=len(shared),forecast_timing=timing))
    write(BASE/'SOURCE_AND_TIMING_VERIFICATION.json',dict(pass_all=True,assigned=len(rows),archives=archives,records=rows,
        registered_dependencies_not_in_native_snapshot=sorted(set(cfg['source_sha256'])-set(source)),
        scope='All archived file bytes verified and registered snapshot-source intersections checked. The additional synchronized-client dependency is checked by the registration/closure audit. Per-run public sample time/frame and wall-clock forecast-before-result ordering verified. Source call order establishes submission before the next physics tick; these receipts are not an external wall-clock attestation.'))
    print('Verified source archives and per-run prospective timing',len(rows),len(archives))

if __name__=='__main__':main()
