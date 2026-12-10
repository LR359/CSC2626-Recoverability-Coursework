"""Development-only SF02 timing scan after transfer/successor workers have exited."""
import time
from .common import BASE,read,write
def main():
 while not (BASE/'post_acquisition_completed.json').exists():time.sleep(10)
 assert not read(BASE/'post_acquisition_completed.json')['failures']
 from .runtime import config
 from recovery_benchmark.carla_adapter.runtime import bootstrap,connect
 r=config(5);bootstrap(r);c=connect(r,owned=True);assert not any(a.type_id.startswith(('vehicle.','sensor.')) for a in c.get_world().get_actors())
 from . import families
 from .development import parent
 from .campaign import MAIN_SITES
 from .runner import run
 from .evidence_v2 import rescore
 p=parent('SF02','C','K',430);p['parameters'].update(phase_m=35.,actor_speed=8.);site=next(s for s in read(BASE/'site_candidates.json') if s['id']==MAIN_SITES['SF02'][0]);original=families.library;records=[]
 try:
  for delay in [0.,2.,6.,12.,20.,28.]:
   def library(public,transfer=False,delay=delay):
    values=original(public,transfer);values[2]=dict(values[2],delay=delay);return values
   families.library=library;r=rescore(run(p,site,2,'cruise',worker=5));records.append(dict(family='SF02',delay_s=delay,result=r));write(BASE/'development_merge_timing_window.json',records);print('MERGE WINDOW',delay,r['status'],flush=True)
 finally:families.library=original
 write(BASE/'runtime/merge_window_complete.json',dict(complete=True,attempts=[x['result']['attempt'] for x in records]))
if __name__=='__main__':main()
