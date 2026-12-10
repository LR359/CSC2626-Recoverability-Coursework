"""Verified offload of completed lossless traces to the user-authorized volume."""
import json,time,shutil,os
from pathlib import Path
from .common import BASE,write,digest
DEST=Path('/media/alfa-265k/ShareVolume/Recoverability_Project_Mission13_2026_11_04')
def run():
 DEST.mkdir(exist_ok=True);moved=[]
 while True:
  for p in sorted((BASE/'runs').glob('m13_*/trace.jsonl.*')):
   if p.suffix not in ['.xz','.zst'] or p.is_symlink() or not (p.parent/'trace_storage.json').exists():continue
   if shutil.disk_usage(str(DEST)).free<6*1024**3:break
   out=DEST/p.parent.name/p.name;out.parent.mkdir(exist_ok=True);temporary=out.with_suffix(out.suffix+'.partial');expected=digest(p);shutil.copy2(str(p),str(temporary));assert digest(temporary)==expected;temporary.replace(out);link=p.with_suffix(p.suffix+'.link');link.symlink_to(out);link.replace(p)
   entry=dict(repo_relative=str(p.relative_to(BASE)),volume_path=str(out),sha256=expected,bytes=out.stat().st_size);moved.append(entry)
   with (BASE/'trace_volumes.jsonl').open('a') as f:f.write(json.dumps(entry)+'\n')
  if moved:print('VERIFIED_OFFLOAD',len(moved),'total_this_process',flush=True);moved=[]
  if (BASE/'STORAGE_FINISHED').exists():break
  time.sleep(10)
if __name__=='__main__':run()
