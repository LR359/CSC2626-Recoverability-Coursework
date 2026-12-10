"""One owned worker initially; upstream runtime lifecycle reused without source edits."""
import json,time,subprocess
from pathlib import Path
from .common import BASE,write,read,reserve,snapshot

def config(w=0):return read(BASE/'runtime'/('worker%d.json'%w))
def setup():
 original=read('reports/mission05/runtime/worker0.json')
 write(BASE/'runtime/worker0.json',dict(original,port=22300,traffic_manager_port=22400,server_userdir=str(Path('.runtime/carla_m06_w0').absolute()),calibration_file=str(BASE/'runtime/worker0_calibration.json')))
def reused():
 import recovery_dynamics.runtime as r
 r.BASE=BASE;r.reserve=lambda purpose:reserve('integrity',dict(purpose=purpose));r.snapshot=snapshot;return r
def start(w=0):
 attempt=reserve('integrity',dict(purpose='owned server startup',worker=w));reused().start(w);write(BASE/'runtime'/('worker%d_start_receipt.json'%w),dict(attempt=attempt,time=time.time()))
def boot_map(name,w=0):
 from recovery_benchmark.carla_adapter.runtime import connect
 import psutil
 r=config(w)
 owned=[p for p in psutil.process_iter(['cmdline']) if '-userdir='+r['server_userdir'] in (p.info['cmdline'] or []) and any('CarlaUE4-Linux-Shipping' in a for a in (p.info['cmdline'] or []))]
 if owned:
  c=connect(r,owned=True)
  if c.get_world().get_map().name.endswith('/'+name):return c
  assert not any(a.type_id.startswith(('vehicle.','sensor.')) for a in c.get_world().get_actors())
  stop(w)
 attempt=reserve('integrity',dict(purpose='fresh process map startup; live reload crashes this installed engine',map=name,worker=w))
 binary=Path(r['carla_root'])/'CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping'
 args=[str(binary),'/Game/Carla/Maps/'+name,'-RenderOffScreen','-nosound','-quality-level=Low','-carla-rpc-port='+str(r['port']),'-carla-streaming-port='+str(r['port']+1),'-carla-secondary-port='+str(r['port']+2),'-userdir='+r['server_userdir'],'-abslog='+str((BASE/'runtime'/(attempt+'_engine.log')).absolute())]
 with (BASE/'runtime'/(attempt+'_stdout.log')).open('w') as f:proc=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 write(BASE/'runtime'/(attempt+'_start.json'),dict(pid=proc.pid,args=args,time=time.time()))
 deadline=time.time()+120
 while True:
  try:c=connect(r,owned=True);break
  except Exception:
   if proc.poll() is not None or time.time()>deadline:raise
   time.sleep(1)
 c.set_timeout(120);world=c.get_world()
 if not world.get_map().name.endswith('/'+name):world=c.load_world(name)
 assert world.get_map().name.endswith('/'+name),world.get_map().name
 st=world.get_settings();st.no_rendering_mode=True;st.synchronous_mode=False;world.apply_settings(st);world.wait_for_tick(30)
 return c
def qualify(w=0):return reused().qualify(w)
def stop(w=0):
 import psutil
 r=config(w);owned=[p for p in psutil.process_iter(['cmdline']) if '-userdir='+r['server_userdir'] in (p.info['cmdline'] or []) and any('CarlaUE4-Linux-Shipping' in a for a in (p.info['cmdline'] or []))]
 p=BASE/'runtime'/('worker%d_stopped.json'%w)
 if p.exists():p.rename(p.with_name('worker%d_stopped_%d.json'%(w,time.time_ns())))
 if not owned:
  write(p,dict(time=time.time(),pid=-1,already_stopped=True,actor_clean=True));return
 return reused().stop(w)
def smoke(w=0):
 from recovery_benchmark.carla_adapter.runner import run_episode
 from recovery_benchmark.carla_adapter.catalogue_cases import definitions
 from learning_pilot.parallel import compact
 records=[]
 for case in ['RC01','RC03','RC10','RC20']:
  for i,d in enumerate(definitions(case,config(w))):
   attempt=reserve('integrity',dict(purpose='historical smoke',case=case,cell=i));d['output_root']=str(BASE/'regression_runs');res=run_episode(config(w),case,'mission06_smoke_%d'%i,definition=d);records.append(dict(attempt=attempt,result=res));write(BASE/'runtime/regression_smoke.json',records);compact(Path(res['run_directory']));assert res['execution_validity']=='VALID',res
 print('REGRESSION SMOKE',len(records),flush=True)
if __name__=='__main__':
 import sys
 if sys.argv[1]=='map':boot_map(sys.argv[2])
 else:globals()[sys.argv[1]](*([int(sys.argv[2])] if len(sys.argv)>2 else []))
