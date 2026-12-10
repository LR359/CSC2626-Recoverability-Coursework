from pathlib import Path
import json,sys,subprocess,hashlib,os
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
def invoke(*args):return subprocess.run([sys.executable,'-B',*map(str,args)],capture_output=True,text=True,cwd=ROOT)
def test_corrected_split_and_train_only_normalizer():
 f=ROOT/'examples/real_frozen_mini/provenance';runs=json.loads((f/'candidate_runs.json').read_text());groups={};byid={r['run_id']:r for r in runs}
 for r in runs:groups.setdefault(r['component_id'],set()).add(r['split_candidate'])
 assert all(len(v)==1 for v in groups.values())
 norm=json.loads((f/'normalization_v1/archive.json').read_text());assert len(norm['training_runs'])>10000
 assert all(byid[r]['split_candidate']=='train' for r in norm['training_runs'])
 assert set(norm['training_runs'])==set(json.loads((f/'training_runs/archive.json').read_text()))
 # Cross-case parent/descendant groups are genuinely present, including RC12/18 and RC19.
 cross={}
 for r in runs:cross.setdefault(r['component_id'],set()).add(r['run_id'].split(':')[1])
 assert any({'RC12','RC18'}<=v for v in cross.values())
 assert any('RC19' in v and len(v)>1 for v in cross.values())
def test_no_vacuous_checker(tmp_path):
 r=invoke(ROOT/'components/policy_search/tools/check_all.py','--root',tmp_path,'--expected-count','1');assert r.returncode!=0 and 'population mismatch' in r.stdout

def test_empty_index_rejected(tmp_path):
 s=tmp_path/'status.json';s.write_text('{}');r=invoke(ROOT/'components/policy_search/tools/index_runs.py','--root',tmp_path,'--output',tmp_path/'out','--status-manifest',s,'--new-collection');assert r.returncode!=0 and 'No runs found' in r.stderr

def test_unknown_normalizes_copy_and_legacy_rejects(tmp_path):
 src=tmp_path/'raw';d=src/'rc01/carla/new/runs/unknown';d.mkdir(parents=True);original=json.dumps(dict(label='UNRESOLVED',constraints=None,reason='missing world',pass_rule_id='victor-v1'));(d/'summary.json').write_text(original)
 dest=tmp_path/'compat';r=invoke(ROOT/'components/policy_search/tools/unify_runs.py','--root',src,'--output',dest,'--unresolved','unknown-v1');assert r.returncode==0,r.stderr
 assert (d/'summary.json').read_text()==original
 side=json.loads((dest/'rc01/carla/new/runs/unknown/learning_compatibility.json').read_text());assert side['source_status']=='UNRESOLVED' and not side['margin_valid'] and not side['classification_valid']
 r=invoke(ROOT/'components/policy_search/tools/unify_runs.py','--root',src,'--output',tmp_path/'reject');assert r.returncode!=0

def test_output_protection(tmp_path):
 r=invoke(ROOT/'scripts/coursework.py','build','--input',tmp_path,'--output',tmp_path);assert r.returncode!=0 and 'fresh' in r.stderr

def test_selected_assets_bound_to_schema():
 f=ROOT/'examples';manifest=json.loads((f/'ASSET_HASHES.json').read_text())
 for path,digest in manifest.items():assert hashlib.sha256((f/path).read_bytes()).hexdigest()==digest,path

def test_selection_budget_and_outcome_separation():
 sys.path.insert(0,str(ROOT/'components/learning'));from course_post_action_learning.selection import proposals,checked
 actions=['L','R','X','B'];choices=proposals(actions,np.array([.2,.1,-.1,0]),np.array([3,2,1,0]));assert choices==['L','R','B']
 outcomes=[dict(action=a,qualified=True,status='SUPPORTED' if a=='B' else 'REFUTED',progress_m=1,reference_sha256=a) for a in actions]
 result=checked(dict(outcomes=outcomes),choices);assert result['checks']==3 and result['selected']=='B'
 outcomes[0]['status']='SUPPORTED';assert proposals(actions,np.array([.2,.1,-.1,0]),np.array([3,2,1,0]))==choices

def test_degree_conversion():
 sys.path.insert(0,str(ROOT/'components/learning'));from course_mission22_full.observations import wrap_radians
 np.testing.assert_allclose(wrap_radians(np.array([0,90,180])),[0,np.pi/2,np.pi])

def test_shared_source_index_processor(tmp_path):
 import shutil
 source=ROOT/'examples/synthetic_contract/input/results_search';dest=tmp_path/'results_search';shutil.copytree(source,dest);shutil.rmtree(dest/'summary')
 status=tmp_path/'status.json';status.write_text(json.dumps({'rc01':{'superseded':['old_batch']}}))
 result=invoke(ROOT/'components/policy_search/tools/index_runs.py','--root',dest,'--output',dest/'summary','--status-manifest',status);assert result.returncode==0,result.stderr
 sys.path.insert(0,str(ROOT/'components/data_processing'))
 from wmdata.build import build
 from wmdata.validate import validate
 from wmdata.io import load_runs,load_profiles
 output=tmp_path/'dataset';build(None,None,output,rcx_root=str(dest));assert not validate(output)
 runs=load_runs(output);profiles=load_profiles(output);assert len(runs)==13 and sum(r['has_sequence'] for r in runs)==10
 assert sum(r['superseded'] for r in runs)==1
 assert {'supported','refuted','unresolved'}<={e['status'] for p in profiles for e in p['entries']}
