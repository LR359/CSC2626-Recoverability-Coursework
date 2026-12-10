"""Check release denominators, frozen implementations, resources and media package."""
import json,collections,shutil,time,subprocess,re
from .common import BASE,read,write,sha,CAPS
from .campaign import data_hashes
def main():
 m=read(BASE/'acquisition_manifest.json');assert len(m['parents'])==960 and len(m['transfer'])==240;assert data_hashes()==m['data_source_hashes'];records=0
 for p in m['parents']+m['transfer']:
  g=read(BASE/'matrices'/(p['id']+'.json'));assert g['complete'] and g['valid'] and g['initial_audit']['match'];assert len(g['records'])==6*len(p['worlds']);assert all(r['valid'] and r['complete'] for r in g['records']);records+=len(g['records'])
 assert len(list((BASE/'successors').glob('*.json')))==120
 for p in (BASE/'successors').glob('*.json'):assert read(p)['complete']
 fits=[json.loads(l) for l in (BASE/'fits.jsonl').read_text().splitlines()];counts=collections.Counter(r['kind'] for r in fits);assert counts['primary']==18 and counts['ablation']==9 and counts['student']<=9 and counts['on_policy']==2
 for p in (BASE/'models').glob('*/complete.json'):
  r=read(p);assert sha(p.parent/'best.pt')==r['checkpoint_sha256'];assert r['updates']<=15000 and r['parameters']<5000000
 for p in (BASE/'students').glob('*/complete.json'):
  r=read(p);assert sha(p.parent/'best.pt')==r['checkpoint_sha256'] and r['updates']<=10000
 unlock=read(BASE/'test_unlock.json')
 for path,expected in unlock['frozen_artifacts'].items():assert sha(path)==expected,path
 for name,expected in unlock['implementation'].items():assert sha('research_selection.engine/'+name+'.py')==expected,name
 assert read(BASE/'evaluation/extended_metrics_complete.json')['complete']
 interface=read(BASE/'evaluation/deployment_input_audit.json');assert interface['all_initial_histories_match'] and interface['all_compared_critic_scores_agree']
 on=read(BASE/'on_policy/fitting_complete.json');assert len(on['fits'])==2 and all(r['updates']==on['extra_updates_each'] for r in on['fits'])
 attempts=[json.loads(l) for l in (BASE/'attempts.jsonl').read_text().splitlines()];spent=collections.Counter(r['kind'] for r in attempts);assert len(attempts)<=40000 and all(spent[k]<=v for k,v in CAPS.items());assert len({r['id'] for r in attempts})==len(attempts);assert all(r['free_bytes']>=50*2**30 for r in attempts);assert shutil.disk_usage(BASE).free>=50*2**30
 assert read(BASE/'preservation_verification.json')['passed'];assert read(BASE/'runtime/controller_replay_audit.json')['passed'];assert read(BASE/'runtime/live_interface_qualification_final.json')['passed'];assert read(BASE/'runtime/cross_python_bridge_qualification.json')['passed'];assert len(read(BASE/'runtime/endpoint_qualification_complete.json')['receipts'])==8
 assert int(re.search(r'(\d+) passed',(BASE/'runtime/unit_tests_final.log').read_text()).group(1))>=153;live=read(BASE/'evaluation/live_outcomes.json');ones=[r for r in live['rows'] if r['protocol']=='one_shot'];events=[r for r in live['rows'] if r['protocol']=='events'];assert len({r['parent'] for r in ones})==24;assert len({r['parent'] for r in events})>=12;assert len({r['system'] for r in live['rows']})<=28;assert all(r['initial_match'] for r in live['rows'])
 gallery=read(BASE/'gallery_plan.json');assert {c['id'] for c in gallery['clips']}>=set(f+'_'+v for f in ['SF01','SF02','SF03','SF04'] for v in 'ABCDE')
 for c in gallery['clips']:
  g=read(BASE/'gallery'/(c['id']+'.json'));assert g['complete'] and g['initial_audit']['match'];assert all(r['valid'] and r['complete'] for r in g['records'])
 result=subprocess.run(['.venv-learning/bin/python',str(BASE/'portable/verify_artifacts.py'),'--root',str(BASE/'portable'),'--media'],capture_output=True,text=True);write(BASE/'portable_verification.json',dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr));assert result.returncode==0,result.stderr
 write(BASE/'release_verified.json',dict(passed=True,time=time.time(),main_parents=960,transfer_parents=240,main_transfer_world_executions=records,successor_parents=120,fit_counts=dict(counts),attempts=len(attempts),attempt_allocations=dict(spent),live_groups=len(live['rows']),live_systems=len({r['system'] for r in live['rows']}),gallery=read(BASE/'gallery/manifest.json'),historical_files_verified=read(BASE/'preservation_verification.json')['files'],free_gib=shutil.disk_usage(BASE).free/2**30,portable_archive_sha256=sha(BASE/'mission06_portable.zip')));print('RELEASE VERIFIED',flush=True)
if __name__=='__main__':main()
