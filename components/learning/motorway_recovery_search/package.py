"""Portable analysis core with complete selected world parents and honest volumes."""
import json,zipfile,hashlib,io,shutil
from pathlib import Path
from .common import ROOT,BASE,write,open_trace,digest,resolve_run
from .archive import build
from .presentation import media_jobs
def package():
 closure=json.loads((BASE/'completion_checks.json').read_text());assert closure['executions_complete']
 summary=json.loads((BASE/'summary.json').read_text());assert summary['main_reference_outcomes']==1152
 archive=build();dest=ROOT/'artifacts/mission13';dest.mkdir(parents=True,exist_ok=True);selected=[];seen=set();budget=285*1024**2;used=0
 def size(run):
  p=BASE/'runs'/run;meta=p/'trace_storage.json'
  if meta.exists():return json.loads(meta.read_text())['gzip_bytes']
  if (p/'trace.jsonl.gz').exists():return (p/'trace.jsonl.gz').stat().st_size
  # A conservative DEFLATE-size estimate if a newly repacked trace has not yet
  # acquired offload metadata. Parent selection is whole-world-group only.
  return int(next(p.glob('trace.jsonl.*')).stat().st_size*1.8)
 def add(parent):
  nonlocal used
  new=[r for r in parent['runs'] if r not in seen];cost=sum(size(r) for r in new)
  if used+cost>budget:return False
  selected.append(parent);seen.update(new);used+=cost;return True
 for job in media_jobs():
  p=BASE/'runs'/job['tag'];assert (p/'outcome.json').exists();add(dict(id=job['tag'],scope='independent media replay of recorded held-out proposal' if job.get('source_live_run') else 'single declared anchor condition',runs=[job['tag']]))
 for job in json.loads((ROOT/'configs/mission13/final_anchor_fine.json').read_text()):
  add(dict(id=job['tag'],scope='independent 10 ms anchor confirmation, all eleven NPCs',runs=[job['tag']]))
 # Include the observed primary learned failure and every sibling world, as
 # well as a separate learned parent. Never substitute its media replay.
 m=json.loads((ROOT/'configs/mission13/frozen_manifest.json').read_text())
 failure_lineage=next(l for l in m['lineages'] if l['id']=='m13_test_031')
 failure_runs=[resolve_run(w['id']+'_live_P_seed2') for w in failure_lineage['worlds']]
 assert all((BASE/'runs'/r/'outcome.json').exists() for r in failure_runs)
 assert add(dict(id='m13_test_031_live_P_seed2',scope='Actual fresh learned collision counterexample with complete sibling worlds',runs=failure_runs))
 for l in m['lineages']:
  if l['split']=='test' and len(l['worlds'])==3:
   rr=[resolve_run(w['id']+'_live_P_seed0') for w in l['worlds']]
   if all((BASE/'runs'/r/'outcome.json').exists() for r in rr):add(dict(id=l['id']+'_live_P_seed0',scope='fresh learned proposal complete-world parent (including failures/fallbacks)',runs=rr));break
 for family in ['B','F','R','BR','L','RA']:
  parents=[p for p in archive['parents'] if p['status']=='SUPPORTED' and p['descriptor']['family']==family and p['required_worlds']==3]
  if parents:
   p=next((p for p in parents if p['scope']=='locally_optimized'),parents[0]);add(dict(id=p['lineage']+'_'+p['coordinate'],scope='complete compatible-world parent',runs=[x['run'] for x in p['evidence']]))
 files={}
 def include(p):
  if p.is_file():files[str(p.relative_to(ROOT))]=p
 for folder in ['motorway_recovery_search','configs/mission13','configs/video_replica_1034','research/specifications/13_envelope_constrained_search','video_replica_1034']:
  for p in (ROOT/folder).rglob('*'):
   if p.suffix in ['.py','.md','.json','.yaml','.txt','.c'] and '__pycache__' not in p.parts:include(p)
 include(ROOT/'tests/unit/test_mission13.py')
 for name in ['research_selection/__init__.py','research_selection/engine/__init__.py','research_selection/engine/geometry.py']:include(ROOT/name)
 for p in (ROOT/'reports/video_replica_1034/runs/v6_sharper_4k').glob('*'):
  if p.suffix in ['.json','.jsonl','.csv','.gz']:include(p)
 pdf=ROOT/'research/papers/vehicle_envelope_and_policy_search.pdf'
 if pdf.exists():files['reports/mission13/source/Recoverability_Vehicle_Envelope_and_Policy_Search_v2.pdf']=pdf
 for p in BASE.rglob('*'):
  relative=p.relative_to(BASE)
  if not p.is_file() or 'runtime' in relative.parts or p.name in ['WORK_IN_PROGRESS.json','planner_service.json','planner_service_launch.json']:continue
  if relative.parts[0]=='runs':
   if p.name in ['job.json','outcome.json','execution.json','error.json','live_selection.json','trace_storage.json','behavior_signature.json'] or p.parent.name in seen and p.suffix in ['.json','.ass']:include(p)
  elif p.suffix in ['.md','.json','.jsonl','.csv','.png','.pdf','.pt','.html','.txt','.yaml'] and p.name not in ['work.sqlite3']:include(p)
 # Whole search candidate arrays stay in declared optional provenance volumes;
 # core includes histories, shortlists, seeds, budgets, and physical outcomes.
 transforms={}
 for name,p in list(files.items()):
  if any('/'+folder+'/' in name for folder in ['search','comparison','comparison_h1','live_plans']) and p.suffix=='.json':
   record=json.loads(p.read_text())
   if 'candidates' in record:
    record['candidate_records_in_source_file']=len(record.pop('candidates'));record['full_candidate_source_sha256']=digest(p);transforms[name]=json.dumps(record,indent=2).encode()
 core=dest/'mission13_analysis_core.zip';manifest=dict(schema='mission13.portable.v1',selected_complete_parents=selected,files={},external_volumes=dict(media='mission13_media.zip',complete_unselected_traces='Repository/shared-volume trace_volumes.jsonl; not claimed to be inside core',all_model_rollouts='Source search/comparison/live_plans records; selected summaries included'),scope='All outcome metadata plus complete raw selected parents; no missing required world inside selected parents')
 with zipfile.ZipFile(core,'w',zipfile.ZIP_DEFLATED,compresslevel=9,allowZip64=True) as z:
  for name,p in sorted(files.items()):
   data=transforms.get(name)
   if data is None:data=p.read_bytes()
   z.writestr(name,data);manifest['files'][name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
  for run in sorted(seen):
   name='reports/mission13/runs/'+run+'/trace.jsonl';h=hashlib.sha256();size_bytes=0
   with open_trace(BASE/'runs'/run/'trace.jsonl.gz','rb') as src,z.open(name,'w',force_zip64=True) as target:
    while True:
     data=src.read(1024*1024)
     if not data:break
     target.write(data);h.update(data);size_bytes+=len(data)
   manifest['files'][name]=dict(bytes=size_bytes,sha256=h.hexdigest())
  z.writestr('CORE_MANIFEST.json',json.dumps(manifest,indent=2))
 assert core.stat().st_size<512000000,'Core exceeds conservative 512 MB upload target; reduce selected complete parents, never partial worlds'
 media_files=[ROOT/'reports/video_replica_1034/v6/preview_1080p.mp4',BASE/'source/original_dashcam.mp4']
 for job in media_jobs():
  for view in ['dashcam','overhead']:media_files.append(BASE/'runs'/job['tag']/(view+'_hud.mp4'))
 media_manifest={};media=dest/'mission13_media.zip'
 with zipfile.ZipFile(media,'w',zipfile.ZIP_STORED,allowZip64=True) as z:
  for p in media_files:
   assert p.exists();name=str(p.relative_to(ROOT));z.write(p,name);media_manifest[name]=dict(bytes=p.stat().st_size,sha256=digest(p))
  z.writestr('MEDIA_MANIFEST.json',json.dumps(media_manifest,indent=2))
 write(dest/'release_manifest.json',dict(core=dict(path=str(core.relative_to(ROOT)),bytes=core.stat().st_size,sha256=digest(core)),media=dict(path=str(media.relative_to(ROOT)),bytes=media.stat().st_size,sha256=digest(media)),selected_complete_parents=selected));print('PACKAGED',core.stat().st_size,media.stat().st_size,flush=True)
if __name__=='__main__':package()
