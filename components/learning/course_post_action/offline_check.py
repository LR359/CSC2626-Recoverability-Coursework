"""Verify compact evidence arithmetic and identities without CARLA or raw traces."""
import collections
import hashlib
import json
from pathlib import Path


def main():
    root=Path(__file__).resolve().parent.parent
    base=root/'reports/course_post_action_v1'
    def read(p):return json.loads(p.read_text())
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    r=read(base/'RESULTS.json');reg=read(base/'REGISTRATION.json')
    assert r['registration_sha256']==sha(base/'REGISTRATION.json')
    assert reg['jobs_sha256']==sha(base/'JOBS.json')
    assert reg['protocol_sha256']==sha(root/'configs/course_post_action/pilot_v1.json')
    for p,h in reg['sources'].items():assert sha(root/p)==h,p
    counts={c:collections.Counter() for c in ['early','post_action']}
    tags=set()
    for profile in r['records']:
        own=collections.Counter()
        for o in profile['outcomes']:
            path=base/'compact_runs'/o['tag']
            if not path.exists():path=base/'runs'/o['tag']
            ref=read(path/'reference.json');prov=read(path/'provenance.json')
            assert o['tag'] not in tags;tags.add(o['tag'])
            assert o['reference_sha256']==sha(path/'reference.json')==prov['reference_sha256']
            assert prov['job_sha256']==sha(path/'job.json')
            assert o['margin']==ref['margin']==min(ref['components'].values())
            assert o['components']==ref['components'] and o['physical_status']==ref['status']
            assert o['progress_m']==ref['progress_m'] and o['contact']==ref['ego_contact']
            valid=bool(ref['resolved'] and o['aligned'] and profile['prefix']['physical_valid']
                and profile['prefix']['safety_valid'] and prov['initial_acceleration_max']<=20.)
            status=('SUPPORTED' if ref['margin']>=0 else 'REFUTED') if valid else 'UNRESOLVED'
            assert o['status']==status
            assert prov['replay']['pass_'] and prov['replay']['frames']==1400
            assert prov['replay']['trace_sha256']==prov['trace_sha256']
            own[status]+=1;counts[profile['condition']][status]+=1
        assert dict(own)==profile['counts']
        assert profile['informative']==(own['SUPPORTED']>0 and own['REFUTED']>0)
    assert len(tags)==r['assigned']==96
    assert {k:dict(v) for k,v in counts.items()}==r['condition_counts']
    assert sha(base/'pilot_histories.npz')==r['arrays_sha256']
    assert sha(root/'course_post_action/analyze.py')==r['analysis_source_sha256']
    v=read(base/'INTERFACE_VERIFICATION.json')
    assert v['pass_'] and not v['trained'] and v['profiles']==16
    assert v['source_sha256']==sha(root/'course_post_action/interface.py')
    assert v['data_sha256']==sha(base/'pilot_data.json')
    data=read(base/'pilot_data.json')
    assert data['arrays_sha256']==sha(base/'pilot_data.npz')
    receipt=dict(pass_=True,assignments=len(tags),condition_counts={k:dict(v) for k,v in counts.items()},
        mechanical_gate=r['mechanical_gate'],learning_readiness_gate=r['learning_readiness_gate'],
        scope='Recomputed compact status/count arithmetic and file identities. Raw trajectory hashes retained; full replay requires the external SSD archive.')
    print(json.dumps(receipt,indent=2))
    return receipt

if __name__=='__main__':main()
