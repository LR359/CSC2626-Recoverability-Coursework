"""Dependent checked validation collection after successful acquisition closure."""
import subprocess,time,os
from .common import ROOT,BASE

def main():
 unit='course-student-repair-validation.service'
 while not (BASE/'VALIDATION_ACQUISITION_COMPLETE.json').exists():
  state=subprocess.check_output(['systemctl','--user','show',unit,'-p','ActiveState','--value'],text=True).strip()
  assert state in ['active','activating'],'Acquisition stopped before completion: '+state
  time.sleep(10)
 while subprocess.check_output(['systemctl','--user','show',unit,'-p','ActiveState','--value'],text=True).strip()=='active':time.sleep(2)
 assert subprocess.check_output(['systemctl','--user','show',unit,'-p','Result','--value'],text=True).strip()=='success'
 env=dict(os.environ,PYTHONPATH=str(ROOT))
 for label,python,module,args in [
  ('validation_proposals','.venv-m07/bin/python','course_student_repair.validation',['propose']),
  ('validation_checks','.venv/bin/python','course_student_repair.physical',['validation_checks']),
  ('validation_processing','.venv-m07/bin/python','course_student_repair.validation',['process'])]:
  print(label,flush=True)
  with (BASE/'logs'/(label+'.log')).open('a') as h:subprocess.run([str(ROOT/python),'-u','-m',module]+args,cwd=ROOT,env=env,stdout=h,stderr=subprocess.STDOUT,check=True)
 print('COMPLETE checked learner-state validation',flush=True)
if __name__=='__main__':main()
