"""Release preparation continues only after all frozen experiments finish."""
import time,subprocess,os
from .common import BASE,read,write
def command(interpreter,module):
 with (BASE/'runtime'/(module+'_release.log')).open('a') as log:r=subprocess.run([interpreter,'-m','research_selection.engine.'+module],stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2'))
 assert r.returncode==0,(module,r.returncode)
def main():
 while not (BASE/'experiments_completed.json').exists():time.sleep(10)
 for worker in [4,5,6,7]:
  with (BASE/'runtime'/('worker%d_final_stop.log'%worker)).open('a') as log:r=subprocess.run(['.venv/bin/python','-m','research_selection.engine.runtime','stop',str(worker)],stdout=log,stderr=subprocess.STDOUT);assert r.returncode==0
 command('.venv/bin/python','endpoint_qualification')
 command('.venv/bin/python','controller_audit')
 command('.venv/bin/python','verify_preservation')
 with (BASE/'runtime/unit_tests_final.log').open('w') as log:r=subprocess.run(['.venv-learning/bin/python','-m','pytest','tests/unit','-q'],stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2'));assert r.returncode==0
 for module in ['audit_results','extended_metrics','report','package','verify_release']:command('.venv-learning/bin/python',module)
 write(BASE/'release_pipeline_completed.json',dict(time=time.time(),complete=True));print('MISSION 06 RELEASE PIPELINE COMPLETE',flush=True)
if __name__=='__main__':main()
