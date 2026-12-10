"""Account actual attempts/fits and deduplicate complete-search artifacts."""
import json,collections,hashlib
from .common import BASE,ROOT,write,digest

def run():
    events=[json.loads(l) for l in (BASE/'attempts.jsonl').read_text().splitlines()];by=collections.defaultdict(list)
    for e in events:by[e['id']].append(e)
    incomplete=[]
    for tag,ee in by.items():
        assert sum(e['status']=='STARTED' for e in ee)<=1,tag
        if not any(e['status'] in ['COMPLETE','FAILED'] for e in ee):incomplete.append(tag)
    assert not incomplete,incomplete
    assert len(by)<=12000
    fits=[json.loads(l) for l in (BASE/'learning/fits.jsonl').read_text().splitlines()];starts=[f for f in fits if f['status']=='STARTED'];ends=[f for f in fits if f['status']=='COMPLETE'];assert len(starts)==len(ends)==6
    assert len({f['fit_id'] for f in starts})==6
    records=[];copies=[];seen={};totals=collections.Counter()
    for folder in ['search','comparison','comparison_h1','live_plans']:
        for p in sorted((BASE/folder).glob('*.json')):
            if p.name.endswith('_response.json'):continue # Same call, not another rollout budget.
            raw=p.read_bytes();r=json.loads(raw)
            # Per-seed arm tables mirror the separately persisted U/PU calls.
            # Verify their correspondence, but never count them a second time.
            if not r.get('model_rollouts'):
                for arm,record in r.get('arms',{}).items():
                    source=p.parent/(r['lineage']+'_'+arm+'_seed%d.json'%r['seed'])
                    actual=json.loads(source.read_text());assert actual['model_rollouts']==record['model_rollouts'] and actual['wall_seconds']==record['wall_seconds']
                continue
            h=r.get('full_record_sha256',hashlib.sha256(raw).hexdigest())
            if h in seen:copies.append(dict(copy=str(p.relative_to(ROOT)),original=seen[h],sha256=h));continue
            seen[h]=str(p.relative_to(ROOT))
            n=r['model_rollouts'];assert n==3072
            totals[folder]+=n;records.append(dict(path=str(p.relative_to(ROOT)),original_record_sha256=h,model_rollouts=n,seconds=r['wall_seconds']))
    # The first exposed-development pilot is known to have run 3,072 rollouts,
    # but its full JSON was overwritten. Physical shortlist evidence survives.
    missing=3072
    result=dict(passed=True,unique_physical_attempts=len(by),physical_ceiling=12000,physical_status_counts=dict(collections.Counter(ee[-1]['status'] for ee in by.values())),failed_attempts=[k for k,v in by.items() if any(e['status']=='FAILED' for e in v)],legacy_external_attempts=[k for k,v in by.items() if not any(e['status']=='STARTED' for e in v)],neural_fits_started=len(starts),neural_fits_completed=len(ends),fit_ceiling=6,primary_fits=3,superseded_fits=3,complete_search_rollouts_by_directory=dict(totals),persisted_unique_complete_search_rollouts=sum(totals.values()),known_overwritten_pilot_rollouts=missing,accounted_complete_search_rollouts=sum(totals.values())+missing,duplicate_artifact_copies=copies,complete_search_records=records,scope='Counts include superseded generations and deadline-overrun searches. Model rollout means a complete candidate trajectory, not a simulation step. Small development-only model probes are not reconstructed as complete-search calls. Physical attempt and fit accounting is exhaustive; overwritten pilot metadata is explicitly disclosed.')
    write(BASE/'budget_audit.json',result);print('BUDGET_AUDIT',len(by),len(starts),result['accounted_complete_search_rollouts'],flush=True)

if __name__=='__main__':run()
