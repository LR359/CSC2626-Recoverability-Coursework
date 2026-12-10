"""Reexecute a packaged reference parent in a new, isolated evidence namespace."""
import argparse,copy,time,os
from pathlib import Path

def main():
 from . import common
 a=argparse.ArgumentParser();a.add_argument('--parent',required=True);a.add_argument('--carla-root',required=True);a.add_argument('--scenario-runner',required=True);a.add_argument('--port',type=int,default=22900);a.add_argument('--output',required=True);args=a.parse_args()
 original=common.BASE;group=common.read(original/'matrices'/(args.parent+'.json'));sites=common.read(original/'site_candidates.json');template=common.read(original/'runtime_template.json');destination=Path(args.output)
 assert original.resolve() not in [destination.resolve()]+list(destination.resolve().parents),'Reexecution cannot modify the original Mission 6 evidence'
 destination.mkdir(parents=True,exist_ok=False);common.BASE=destination
 template.update(carla_root=str(Path(args.carla_root).resolve()),scenario_runner=str(Path(args.scenario_runner).resolve()),port=args.port,traffic_manager_port=args.port+100,server_userdir=str((destination/'owned_server').resolve()),calibration_file=str(destination/'runtime/worker0_calibration.json'))
 common.write(destination/'runtime/worker0.json',template);common.write(destination/'site_candidates.json',sites)
 from .runner import run
 from .evidence_v2 import rescore
 from .evidence import aggregate
 from .audit import compare_initial
 from .runtime import stop
 p=group['parent'];site=next(s for s in sites if s['id']==p['site_id']);result=dict(parent=p,records=[],complete=False)
 try:
  for pi in range(6):
   for world in p['worlds']:
    result['records'].append(rescore(run(p,site,pi,world,kind='repeats_and_matching')));common.write(destination/'matrix.json',result)
  result['initial_audit']=compare_initial([r['run'] for r in result['records']]);result['statuses']=[aggregate(p['worlds'],[r for r in result['records'] if r['policy']==i]) for i in range(6)];result['complete']=True;common.write(destination/'matrix.json',result)
 finally:stop(0)
 print('Reexecution saved to',destination)
if __name__=='__main__':main()
