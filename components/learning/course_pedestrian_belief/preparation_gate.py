"""Complete preparation gate, including outcome-independent engineering checks."""
import shutil
from .common import *

def main():
    data=read(BASE/'preparation_vehicle_data.json');s=data['summary'];rs=data['references']
    cfg=read(CONFIG/'preparation_vehicle_v1.json')
    contrast=any('SUPPORTED' in p['status'] and 'REFUTED' in p['status'] for p in data['profiles'])
    mode_change=False
    for j in cfg['jobs']:
        a=next((r for r in rs if r['tag']==j['tag']),None)
        other=next((k for k in cfg['jobs'] if all(k[v]==j[v] for v in ['group','delay','prefix','horizon','response']) and k['mode']!=j['mode']),None)
        b=next((r for r in rs if other and r['tag']==other['tag']),None)
        if a and b and a['construction_valid'] and b['construction_valid'] and a['status']!=b['status']:mode_change=True
    barriers=[]
    for j in cfg['jobs']:
        p=BASE/'B04/runs'/j['tag']/'command_barrier.json'
        if p.exists():barriers.append(read(p))
    checks=dict(complete=s['completed']==s['assigned']==144,
        counterfactual_histories=s['policy_mismatches']==0,
        information_semantics=s['invalid_information']==0,
        hidden_and_distinguished=s['indistinguishable']>0 and s['distinguished']>0,
        measured_prefix_response=s['pulse_prefixes_without_measured_braking']==0,
        response_contrast=contrast,mode_dependent_outcome=mode_change,
        checked_vehicle_commands=len(barriers)==144 and all(r['pending']==0 and r['extra_ticks']==0 and r['commands']>0 for r in barriers),
        cuda_smoke=(BASE/'CUDA_SMOKE.json').exists())
    nbytes=sum((BASE/'B04/runs'/j['tag']/'trace.jsonl.gz').stat().st_size for j in cfg['jobs'] if (BASE/'B04/runs'/j['tag']/'trace.jsonl.gz').exists())
    wall=sum(read(BASE/'B04/runs'/j['tag']/'result.json').get('wall_seconds',0) for j in cfg['jobs'] if (BASE/'B04/runs'/j['tag']/'result.json').exists())
    record=dict(pass_all=all(checks.values()),checks=checks,summary=s,
        source_sha256=sha(__file__),preparation_manifest_sha256=sha(CONFIG/'preparation_vehicle_v1.json'),
        data_sha256=sha(BASE/'preparation_vehicle_data.json'),
        resource_estimate=dict(measured_compressed_trace_bytes=nbytes,
            main_trace_estimate_bytes=nbytes*8,main_trajectory_job_seconds_estimate=wall*8,
            free_ssd_bytes=shutil.disk_usage(SSD).free,free_root_bytes=shutil.disk_usage(ROOT).free,
            caveat='Trajectory job time excludes independent road review, server reloads, training and media; not campaign elapsed time.'),
        prior_scope='Original 144 executions and failed all-command synchronization attempt retained; no main data or fitted result used to repair synchronization.')
    immutable(BASE/'PREPARATION_GATE.json',record);print(json.dumps(record,indent=2))
    assert record['pass_all'],'Preparation gate does not permit main collection'

if __name__=='__main__':main()
