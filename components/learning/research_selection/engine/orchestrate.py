"""Bounded four-worker acquisition with cohort barriers; never inspect test outcomes."""
import subprocess,time,sys,shutil
from .common import BASE,read,write

def gate(cohort,wait=False):
 m=read(BASE/'acquisition_manifest.json');ps=[p for p in m['parents'] if p['cohort']<=cohort]
 while True:
  gs=[read(BASE/'matrices'/(p['id']+'.json')) for p in ps if (BASE/'matrices'/(p['id']+'.json')).exists()]
  complete=sum(g.get('complete',False) for g in gs)
  if complete==len(ps):break
  if not wait:raise RuntimeError('Incomplete cohort %d: %d/%d'%(cohort,complete,len(ps)))
  time.sleep(5)
 invalid=[g['parent']['id'] for g in gs if not g['valid']];receipt=dict(cohort=cohort,parents=len(gs),complete=complete,invalid=invalid,free_gib=shutil.disk_usage(BASE).free/2**30,test_outcomes_inspected=False,time=time.time());write(BASE/('cohort%d_gate.json'%cohort),receipt);assert not invalid,invalid;return receipt

def main():
 gate(32,True)
 for cohort in [128,384,960]:
  jobs=[]
  for w,family in enumerate(['SF01','SF02','SF03','SF04']):
   log=(BASE/'runtime'/('acquisition_%d_%s.log'%(cohort,family))).open('a');p=subprocess.Popen([sys.executable,'-m','research_selection.engine.campaign','run','--worker',str(w),'--family',family,'--cohort',str(cohort)],stdout=log,stderr=subprocess.STDOUT);jobs.append((p,log,family))
  failures=[]
  for p,log,family in jobs:
   status=p.wait();log.close()
   if status:failures.append(dict(family=family,exit=status))
  write(BASE/'runtime'/('cohort%d_processes.json'%cohort),dict(failures=failures,time=time.time()));assert not failures,failures
  receipt=gate(cohort);print('COHORT COMPLETE',receipt,flush=True)
if __name__=='__main__':main()
