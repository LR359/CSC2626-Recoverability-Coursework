#!/usr/bin/env python3
"""Coursework front door; each subprocess has an explicit component environment."""
from pathlib import Path
import argparse,os,sys,subprocess,tempfile,json
ROOT=Path(__file__).resolve().parents[1]
def run(args,component=None):
 env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1';env.pop('PYTHONPATH',None)
 if component:env['PYTHONPATH']=str(ROOT/'components'/component)
 return subprocess.run([sys.executable,'-B',*map(str,args)],cwd=ROOT,env=env,check=True)
def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
 sub.add_parser('quickstart');t=sub.add_parser('test');t.add_argument('--suite',choices=['integration','all'],default='integration')
 d=sub.add_parser('demo');d.add_argument('--study',choices=['archive','motorway'],default='archive');d.add_argument('--mode',choices=['replay'],default='replay')
 r=sub.add_parser('reproduce');r.add_argument('--study',choices=['archive','controlled','all'],default='all');r.add_argument('--from',dest='source',choices=['saved-predictions'],default='saved-predictions')
 t=sub.add_parser('train');t.add_argument('--study',choices=['synthetic','archive'],required=True);t.add_argument('--data-root',type=Path);t.add_argument('--config',type=Path);t.add_argument('--output',type=Path);t.add_argument('--arm',default='T');t.add_argument('--seed',type=int,default=11)
 e=sub.add_parser('evaluate');e.add_argument('--study',choices=['archive','motorway'],default='archive');e.add_argument('--config');e.add_argument('--data-root',type=Path)
 b=sub.add_parser('build');b.add_argument('--input',type=Path,required=True);b.add_argument('--output',type=Path,required=True)
 c=sub.add_parser('collect');c.add_argument('--component',choices=['policy-search'],default='policy-search');c.add_argument('--case',default='rc01');c.add_argument('--config',type=Path,required=True)
 a=p.parse_args()
 if a.command=='quickstart':
  run(['-m','wmdata.smoke'],'data_processing');run(['-m','pytest','components/policy_search/tests','-q','-p','no:cacheprovider'],'policy_search');run(['-m','pytest','tests/integration','-q','-p','no:cacheprovider']);return
 if a.command=='test':run(['-m','pytest','tests/integration' if a.suite=='integration' else 'tests','-q','-p','no:cacheprovider']);return
 if a.command=='reproduce':run([ROOT/'results/coursework/scripts/reproduce_statistics.py']);return
 if a.command=='build':
  src=a.input.resolve();out=a.output.resolve()
  if out.exists() or out==src or src in out.parents or out in src.parents or ROOT/'examples' in out.parents:p.error('Output must be fresh, separate from input and frozen examples')
  run(['-m','wmdata.build','--rcx-root',src,'--out',out],'data_processing');return
 if a.command=='collect':
  if not a.config.is_file():p.error('Collection config is missing; see docs/REPRODUCING.md for the native CARLA command and required environment')
  cfg=json.loads(a.config.read_text());env=os.environ.copy();env.pop('PYTHONPATH',None)
  candidates=Path(cfg['candidates']).expanduser().resolve();output=Path(cfg['output']).expanduser().resolve()
  if not candidates.is_file():p.error('Missing native candidate file: '+str(candidates)+'; first run the component surrogate search in a separate process')
  if output.exists() or candidates.parent==output:p.error('CARLA collection requires a fresh separate output')
  if a.case not in ['rc01','rc03','rc04','rc05','rc06','rc09','rc13']:p.error('This native front door supports Engine A; use the documented Engine B carla_verify select/run entry points')
  try:__import__('carla')
  except ImportError:p.error('Native collection requires CARLA 0.9.15/Python 3.10 and a running server. Offline tests are not native verification.')
  env.update(RC_SUBSTEP='0.002',RC_BRAKE_SCALE='3.0',RC_BRAKE_CAP_MAX='0.85')
  subprocess.run([sys.executable,'-B','tools/verify_carla.py','--case',a.case,'--cands',str(candidates),'--out',str(output),'--port',str(cfg.get('port',2000))],cwd=ROOT/'components/policy_search',env=env,check=True);return
 # Only deliberate bridges combine learner and processor namespaces.
 sys.path[:0]=[str(ROOT/'components/learning'),str(ROOT/'components/data_processing')]
 from release_learning import synthetic,frozen,motorway
 if a.command in ['demo','evaluate']:
  if getattr(a,'data_root',None):p.error('Frozen mini evaluation reads only bundled assets; full evaluation uses scripts/train_archive.py --evaluate and its verified external cache')
  return frozen() if a.study=='archive' else motorway()
 if a.study=='synthetic':
  with tempfile.TemporaryDirectory(prefix='coursework_synthetic_') as d:
   from wmdata.smoke import run as smoke
   summary=smoke(d);assert not summary['validator_problems'];return synthetic(Path(d)/'wm_dataset_smoke')
 if not a.data_root or not a.config or not a.output:p.error('Full archive training requires --data-root (corrected cache and schedules), --config and fresh --output; see docs/DATA.md')
 run([ROOT/'scripts/train_archive.py','--data-root',a.data_root.resolve(),'--config',a.config.resolve(),'--output',a.output.resolve(),'--arm',a.arm,'--seed',a.seed],'learning')
if __name__=='__main__':
 try:main()
 except (ValueError,FileNotFoundError,AssertionError) as e:sys.exit(f'ERROR: {e}')
