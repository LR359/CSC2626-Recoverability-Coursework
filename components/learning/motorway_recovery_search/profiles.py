"""One registered input history for every coordinate of a recovery profile."""
import json,csv
from .common import ROOT,BASE,write,resolve_run
from .archive import build
from .history_scope import qualify

def run():
    manifest=json.loads((ROOT/'configs/mission13/frozen_manifest.json').read_text());inputs={l['id']:resolve_run(l['worlds'][0]['id']+'_reference_B') for l in manifest['lineages']};archive=build();rows=[]
    for p in archive['parents']:
        tags=[e['run'] for e in p['evidence']];present=all((BASE/'runs'/t/'outcome.json').exists() for t in tags)
        check=qualify([inputs[p['lineage']]]+tags) if present else None
        aligned=bool(check and check['qualified']);status=p['status'] if aligned else 'UNKNOWN'
        rows.append(dict(lineage=p['lineage'],split=p['split'],panel=p['panel'],coordinate=p['coordinate'],scope=p['scope'],family=p['descriptor']['family'],status=status,controller_history_status=p['status'],physical_world_status=p['physical_world_status'],registered_input_run=inputs[p['lineage']],input_history_qualified=aligned,r_pi=p['r_pi'] if aligned else None,r_pi_upper_bound=p['r_pi_upper_bound'] if aligned else None,unknown_worlds=sum(p['unknown_mask']),required_worlds=p['required_worlds'],descriptor=p['descriptor'],runs=tags))
    write(BASE/'registered_input_profiles.json',dict(scope='All profile coordinates conditioned on the same registered first-world reference-B cue history. Both own-world and registered-input history gates must pass. Unmatched executions retain their raw outcome but provide no bound or label at this input.',rows=rows,counts={s:sum(r['status']==s for r in rows) for s in ['SUPPORTED','REFUTED','UNKNOWN']}))
    with (BASE/'recovery_profiles.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
        for r in rows:writer.writerow(dict(r,descriptor=json.dumps(r['descriptor'],sort_keys=True),runs=json.dumps(r['runs'])))
    print('REGISTERED_PROFILES',len(rows),sum(r['input_history_qualified'] for r in rows),flush=True)
    return rows

if __name__=='__main__':run()
