"""Full delivered geometry/controller-prefix audit, beyond encoded feature checks.

Exact equality is sufficient for this release gate. A mismatch is retained for
diagnosis, never relaxed automatically using candidate outcomes.
"""
import collections
import gzip
import hashlib
import json
from pathlib import Path

from .course_core_preflight import REPORT,read,write,sha
from .course_pedestrian_bank_v1 import OUT as BANK,REG as BANK_REG,verify

OUT=BANK/'full_input_audit_v1'


def canonical(value):
    if isinstance(value,dict):return {k:canonical(v) for k,v in value.items() if k!='id'}
    if isinstance(value,list):return [canonical(v) for v in value]
    return value


def digest_update(h,value):
    h.update(json.dumps(canonical(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode())


def audit(job):
    path=BANK/'B04/runs'/job['tag'];receipt=read(path/'bank_provenance.json')
    assert sha(path/'trace.jsonl.gz')==receipt['trace_sha256']
    assert sha(path/'controller_state.json.gz')==receipt['controller_state_sha256']
    with gzip.open(str(path/'controller_state.json.gz'),'rt') as stream:controller=json.load(stream)
    records=controller['records'][controller['warmup_records']:];q=receipt['query_s']
    public=hashlib.sha256();physical=hashlib.sha256();ticks=0
    digest_update(public,controller['constants']);digest_update(physical,controller['constants'])
    with gzip.open(str(path/'trace.jsonl.gz'),'rt') as stream:
        for i,line in enumerate(stream):
            row=json.loads(line);t=row['time_s']
            if q is None or t>q+1.e-8:break
            record=records[i];own=dict(time_s=t,ego=row['actors']['ego'],controller_memory=record['before'])
            digest_update(physical,own)
            digest_update(public,dict(own,observations=row['observations'],delivery=row['observation_delivery'],
                                      red_light=row['public_policy']['red_light_observed']))
            if t<q-1.e-8:
                applied=row['commands']['ego']['applied'];digest_update(public,applied);digest_update(physical,applied)
            ticks+=1
    return dict(tag=job['tag'],base_group=job['group']['id'],condition=job['condition']['id'],world=job['world']['id'],
        policy=job['policy']['id'],query_s=q,ticks_including_query=ticks,
        public_history_sha256=public.hexdigest() if ticks else None,physical_ego_prefix_sha256=physical.hexdigest() if ticks else None,
        provenance_sha256=sha(path/'bank_provenance.json'),scope='IDs excluded; full ego geometry, delivered tracks/masks via packet membership, delivery clocks, red-light state, prior controls, carried controller memory and calibration retained. No hidden other-actor geometry.')


def main():
    cfg,jobs=verify();reg=OUT/'REGISTRATION.json'
    if not reg.exists():
        write(reg,dict(status='REGISTERED_FULL_PUBLIC_INPUT_INTERSECTION',
            sources={str(p):sha(p) for p in [Path(__file__),BANK_REG]},
            rule='Intersect the existing feature-history gate with exact complete delivered-input agreement; do not restore rejected entries.',
            timing_rule='Equal complete ego/control prefixes across early/late, compared within the same hidden world.',
            prior_information='Some TRAIN outcomes already available; no confirmation executed or inspected. Check uses inputs only.',scientific_fit_credit=0))
    for name,digest in read(reg)['sources'].items():assert sha(name)==digest
    records=[]
    for j in jobs:
        if not (BANK/'B04/runs'/j['tag']/'bank_provenance.json').exists():continue
        target=OUT/'runs'/str(j['tag']+'.json')
        if target.exists():
            r=read(target);assert r['provenance_sha256']==sha(BANK/'B04/runs'/j['tag']/'bank_provenance.json')
        else:r=audit(j);write(target,r)
        records.append(r)
    contexts=collections.defaultdict(list)
    for r in records:contexts[(r['base_group'],r['condition'])].append(r)
    checks=[]
    for (group,condition),rows in sorted(contexts.items()):
        hashes={r['public_history_sha256'] for r in rows};complete=len(rows)==36
        checks.append(dict(group=group,condition=condition,completed=len(rows),assigned=36,
            complete=complete,exact_among_available=len(hashes)==1 and None not in hashes,
            full_input_common_world_gate=complete and len(hashes)==1 and None not in hashes))
    timing=[]
    for group in cfg['groups']:
        for world in cfg['worlds']:
            rows=[r for r in records if r['base_group']==group['id'] and r['world']==world['id'] and r['policy']=='nominal']
            if len(rows)==2:
                h={r['physical_ego_prefix_sha256'] for r in rows}
                timing.append(dict(group=group['id'],world=world['id'],exact_physical_prefix=len(h)==1 and None not in h))
    result=dict(status='IN_PROGRESS' if len(records)<len(jobs) else 'ALL_ASSIGNED_INPUTS_AUDITED',
        assignments=len(jobs),completed_audits=len(records),contexts=checks,timing=timing,
        registration_sha256=sha(reg),scientific_fit_credit=0,confirmation_locked=True)
    write(REPORT/'COURSE_PEDESTRIAN_FULL_INPUT_AUDIT_V1.json',result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
