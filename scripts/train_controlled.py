#!/usr/bin/env python3
"""Train the actual controlled motorway predictor on frozen accepted input files."""
from pathlib import Path
import argparse,json,hashlib,shutil,subprocess,sys,os
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--check-inputs',action='store_true');p.add_argument('--arm',default='equal_label_causal');p.add_argument('--seed',type=int,choices=[17,29,43],default=17);a=p.parse_args()
 source=a.data_root.resolve();out=a.output.resolve();manifest=json.loads((ROOT/'configs/motorway_external_assets.json').read_text())
 for name,row in manifest.items():
  f=source/name
  if not f.is_file():p.error('Missing accepted controlled input: '+name)
  if hashlib.sha256(f.read_bytes()).hexdigest()!=row['sha256']:p.error('Changed frozen input: '+name)
 if out.exists() or source in out.parents or out in source.parents:p.error('Fresh output outside input tree required')
 cfg=json.loads((ROOT/'configs/original/course_post_action_learning/study_v1.json').read_text());assert a.arm in cfg['learning']['arms']
 # This preserves original source/hash gates, including registration-only dependencies.
 shutil.copytree(ROOT/'components/learning',out)
 shutil.copytree(ROOT/'configs/original',out/'configs')
 base=out/'reports/course_post_action_learning_v1';base.mkdir(parents=True)
 for name in manifest:
  target=base/name;target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(source/name)
 env=os.environ.copy();env['PYTHONPATH']=str(out);env['PYTHONDONTWRITEBYTECODE']='1'
 if a.check_inputs:
  subprocess.run([sys.executable,'-B','-c','from course_post_action_learning.common import verify; from course_post_action_learning.campaign import verify_learning; verify(); verify_learning(); print("PASS: original source/config/data gates")'],cwd=out,env=env,check=True);return
 subprocess.run([sys.executable,'-B','-m','course_post_action_learning.learning','--arm',a.arm,'--seed',str(a.seed)],cwd=out,env=env,check=True)
if __name__=='__main__':main()
