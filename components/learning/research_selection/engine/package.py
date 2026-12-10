"""Build a portable, hashed evidence bundle with complete parent alternatives."""
import shutil,zipfile,json,sys,time
from pathlib import Path
from .common import BASE,read,write,sha,snapshot

VERIFY_SCRIPT='''#!/usr/bin/env python3
import json,hashlib,argparse,subprocess
from pathlib import Path
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(2**20),b''):h.update(block)
 return h.hexdigest()
a=argparse.ArgumentParser();a.add_argument('--root',default='.');a.add_argument('--media',action='store_true');args=a.parse_args();root=Path(args.root);manifest=json.loads((root/'artifact_manifest.json').read_text());bad=[]
for name,expected in manifest['files'].items():
 p=root/name
 if not p.is_file() or digest(p)!=expected:bad.append(name)
assert not bad,bad
base=root/'reports/mission06';families={}
for p in (base/'matrices').glob('*.json'):
 g=json.loads(p.read_text());parent=g['parent'];families[parent['family']]=families.get(parent['family'],0)+1
 assert g['complete'] and len(g['records'])==6*len(parent['worlds'])
 assert {(r['policy'],r['world']) for r in g['records']}=={(i,w) for i in range(6) for w in parent['worlds']}
assert len(families)==4 and min(families.values())>=2,families
if args.media:
 plan=json.loads((base/'gallery_plan.json').read_text())
 for c in plan['clips']:
  g=json.loads((base/'gallery'/(c['id']+'.json')).read_text())
  for r in g['records']:
   video=root/r['run']/'carla_rgb.mp4';metadata=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',str(video)]))['streams'][0]
   assert int(metadata['nb_read_frames'])==r['frames'],(r['attempt'],metadata,r['frames'])
   assert (metadata['width'],metadata['height'])==(960,540)
print('VERIFIED',len(manifest['files']),'files; complete parent counts',families)
'''

def main():
 assert (BASE/'reports_generated.json').exists();assert read(BASE/'preservation_verification.json')['passed'];revision=snapshot('release');m=read(BASE/'acquisition_manifest.json');parents={p['id']:p for p in m['parents']};selected=[]
 for family in ['SF01','SF02','SF03','SF04']:
  for variant in ['A','B']:selected.append(next(pid for pid in m['live'] if parents[pid]['family']==family and parents[pid]['variant']==variant))
 # Add a complete unresolved parent if the preselected examples do not contain one.
 outcomes=[json.loads(l) for l in (BASE/'evaluation/world_outcomes.jsonl').read_text().splitlines()];unknown=[r['parent'] for r in outcomes if r['status']=='UNRESOLVED' and r['parent'] in parents]
 if unknown and not any(pid in unknown for pid in selected):selected.append(sorted(unknown)[0])
 root=BASE/'portable';root.mkdir(exist_ok=True);dest=root/BASE;dest.mkdir(parents=True,exist_ok=True)
 def copy(path):
  target=root/path;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
 with zipfile.ZipFile(BASE/'sources'/revision/'source.zip') as archive:archive.extractall(root)
 for path in BASE.glob('*.md'):copy(path)
 for path in BASE.glob('*addendum*.json'):copy(path)
 for name in ['CLAIM_LEDGER.csv','attempts.jsonl','fits.jsonl','acquisition_manifest.json','acquisition_freeze.json','freeze_gate.json','site_candidates.json','test_unlock.json','learning_protocol.json','feature_freeze.json','forecast_adapter_freeze.json','evidence_v2_freeze.json','sample_stream_addendum.json','successor_protocol_addendum.json','evaluation_diagnostic_freeze.json','training_readiness.json','training_completed.json','training_input_manifest.json','calibration.json','teacher_selection.json','live_plan.json','gallery_plan.json','preservation_verification.json','resource_summary.json','experiments_completed.json']:
  copy(BASE/name)
 for folder in ['evaluation','teachers','figures','gallery','models','students','on_policy','inputs','site_plots']:
  for path in (BASE/folder).rglob('*'):
   if path.is_file() and 'seed99' not in str(path) and path.name!='resume.pt':copy(path)
 copy(BASE/'runtime_manifest.json')
 for path in (BASE/'runtime').glob('*'):
  if path.is_file() and (path.suffix=='.json' or path.name in ['unit_tests_final.log','forecast_adapter_tests.log','information_boundary_tests.log']):copy(path)
 for path in (BASE/'environment').glob('*'):
  if path.is_file():copy(path)
 run_ids=set();source_ids={revision}
 for pid in selected:
  path=BASE/'matrices'/(pid+'.json');copy(path);run_ids.update(r['attempt'] for r in read(path)['records'])
 for clip in read(BASE/'gallery_plan.json')['clips']:run_ids.update(r['attempt'] for r in read(BASE/'gallery'/(clip['id']+'.json'))['records'])
 examples=read(BASE/'evaluation/mechanism_examples.json')
 for row in examples['timing_sweeps']:run_ids.update(r['attempt'] for r in row['records'])
 for row in examples['secondary']:
  for key in ['counterexample','same_world_supported_alternative']:
   if row.get(key):run_ids.add(row[key]['attempt'])
 for attempt in sorted(run_ids):
  run=BASE/'runs'/attempt
  for path in run.rglob('*'):
   if path.is_file():copy(path)
  source_ids.add(read(run/'request.json')['source_revision'])
 for folder in ['models','students']:
  for receipt in (dest/folder).glob('*/complete.json'):source_ids.add(read(receipt)['source_revision'])
 for source in source_ids:
  for name in ['manifest.json','source.zip']:copy(BASE/'sources'/source/name)
 template=read(BASE/'runtime/worker0.json');write(dest/'runtime_template.json',template)
 write(dest/'portable_selection.json',dict(parents=selected,runs=sorted(run_ids),scope='At least two full parents per family, all six policies and required worlds, plus complete scored gallery runs. Unresolved example added when available.'))
 (root/'verify_artifacts.py').write_text(VERIFY_SCRIPT)
 (root/'README.md').write_text('''# Mission 06 portable evidence

Open `reports/mission06/gallery/index.html` for all 20 scenario variants, protected waits and event-driven student recordings. The gallery runs are fresh scored CARLA recordings. The named research reports, tables, figures and trained checkpoints are under `reports/mission06/`.

## Verify without CARLA

Run from this directory:

```sh
python3 verify_artifacts.py
python3 verify_artifacts.py --media
```

The second command also requires ffprobe and checks every video frame count and image dimensions. Hash verification uses Python's standard library. To recompute the packaged finite-world labels from full traces, use a Python environment with the recorded numpy/shapely dependencies:

```sh
python -m research_selection.engine.portable_summary
```

## Reexecute one complete reference parent

The original campaign used an existing CARLA 0.9.15 installation, ScenarioRunner, a Python 3.7 CARLA environment, and a separate Python 3.13/PyTorch environment. Exact package inventories are in `reports/mission06/environment/`. Simulator binaries are not bundled. Configure a compatible existing installation and run the following with its CARLA Python interpreter, substituting a parent from `portable_selection.json`:

```sh
python -m research_selection.engine.reexecute --parent PARENT_ID --carla-root /path/to/CARLA_0.9.15 --scenario-runner /path/to/scenario_runner --port 22900 --output reports/new_reexecution
```

The command creates a new owned server and new evidence directory, executes all six policies in every required world, and stops that server. It refuses to write inside the original Mission 6 evidence. Physical replay is distinct from recomputing labels on cached traces; hardware/runtime changes can change the experiment.

The package includes complete alternatives for at least two main parents per family and all gallery recordings. Full local campaign evidence remains in the original repository; the portable subset is not a random performance sample. Performance denominators come from the complete exported tables, not this selected subset.
''')
 files={str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name!='artifact_manifest.json'};write(root/'artifact_manifest.json',dict(files=files,source_revision=revision,parents=selected,created=time.time()))
 archive=BASE/'mission06_portable.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
  for p in sorted(root.rglob('*')):
   if p.is_file():z.write(p,str(p.relative_to(root)),compress_type=zipfile.ZIP_STORED if p.suffix in ['.mp4','.gz','.zip'] else zipfile.ZIP_DEFLATED)
 write(BASE/'portable_package.json',dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,files=len(files),parents=selected,source_revision=revision));print('PORTABLE PACKAGE',archive,archive.stat().st_size,flush=True)
if __name__=='__main__':main()
