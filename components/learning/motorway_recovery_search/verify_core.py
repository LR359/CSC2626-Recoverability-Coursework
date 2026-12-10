"""Portable ZIP/root verifier. Hashes and outcome gates need only Python stdlib.
With an extracted core, --recompute additionally runs complete selected-parent
swept geometry/envelope evaluation (NumPy + Shapely, no CARLA server required).
"""
import sys,json,zipfile,hashlib,math,tempfile,shutil
from pathlib import Path
def classification(o):
 fail=bool(o['ego_contacts']) or any(v<0 for v in o['margins'].values()) or not o['terminal_pass']
 status='REFUTED' if fail else ('UNRESOLVED' if o['margins']['envelope']<o['measurement_uncertainty_mps2'] else 'SUPPORTED')
 return 'INVALID_SCENE' if o['scene_quality_failures'] else status
def main(path,recompute=False):
 p=Path(path);z=zipfile.ZipFile(p) if p.is_file() else None
 def read(name):return z.read(name) if z else (p/name).read_bytes()
 manifest=json.loads(read('CORE_MANIFEST.json'));assert manifest['selected_complete_parents']
 for name,meta in manifest['files'].items():
  assert not name.startswith('/') and '..' not in Path(name).parts
  data=read(name);assert len(data)==meta['bytes'] and hashlib.sha256(data).hexdigest()==meta['sha256'],name
 outcomes={}
 for name in manifest['files']:
  if name.endswith('/outcome.json'):
   o=json.loads(read(name));assert classification(o)==o['status'],name;outcomes[Path(name).parent.name]=o
 for parent in manifest['selected_complete_parents']:
  for run in parent['runs']:
   assert 'reports/mission13/runs/'+run+'/trace.jsonl' in manifest['files'],run
   assert run in outcomes
 if recompute:
  temporary=tempfile.TemporaryDirectory(prefix='mission13_core_verify_') if z else None
  root=Path(temporary.name) if temporary else p
  try:
   if z:
    for name in manifest['files']:
     if (name.startswith(('motorway_recovery_search/','research_selection/')) and name.endswith('.py')) or name=='configs/mission13/route.json':z.extract(name,str(root))
   sys.path.insert(0,str(root.resolve()))
   from motorway_recovery_search.evaluate import evaluate
   for parent in manifest['selected_complete_parents']:
    for run in parent['runs']:
     prefix='reports/mission13/runs/'+run+'/'
     if z:
      for name in manifest['files']:
       if name.startswith(prefix):z.extract(name,str(root))
     result=evaluate(root/prefix,write_output=False);old=outcomes[run];assert result['status']==old['status'],run
     for key,value in result['margins'].items():assert abs(value-old['margins'][key])<1e-6,(run,key,value,old['margins'][key])
     if z:shutil.rmtree(str(root/prefix))
  finally:
   if temporary:temporary.cleanup()
 result=dict(verified=True,files=len(manifest['files']),outcomes_reclassified=len(outcomes),selected_complete_parents=len(manifest['selected_complete_parents']),selected_geometry_recomputed=bool(recompute),media='Separate declared volume; absence is not a core-file success claim')
 print(json.dumps(result,indent=2))
 if '--output' in sys.argv:Path(sys.argv[sys.argv.index('--output')+1]).write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else '.', '--recompute' in sys.argv)
