"""One-shot completion of the fixed-budget student and aggregation experiment."""
import os
import subprocess
import sys
from course_successor_learning.common import ROOT,read,write
from .core_data import BASE


def main():
    logs=BASE/'logs';logs.mkdir(exist_ok=True)
    py=str(ROOT/'.venv-m07/bin/python');carla=str(ROOT/'.venv/bin/python')
    def run(label,module,args,done):
        if (BASE/done).exists():return
        print(label,flush=True)
        with (logs/(label+'.log')).open('a') as log:
            subprocess.run([py,'-u','-m',module]+args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        assert (BASE/done).exists()
    def collect(phase):
        print('COLLECT',phase,flush=True);handles=[];processes=[]
        try:
            for worker in [0,1]:
                log=(logs/('%s_worker%d.log'%(phase,worker))).open('a');handles.append(log)
                processes.append(subprocess.Popen([carla,'-u','-m','course_successor_students.physical_v2',phase,'--worker',str(worker)],
                    cwd=ROOT,stdout=log,stderr=subprocess.STDOUT))
            codes=[p.wait() for p in processes]
            assert all(c==0 for c in codes),(phase,codes)
        finally:
            for handle in handles:handle.close()
        jobs=read(BASE/(phase.upper()+'_V2_JOBS.json'))
        assert all((BASE/'runs'/j['tag']/'student_provenance.json').exists() for j in jobs)
        write(BASE/(phase.upper()+'_COLLECTION_COMPLETE.json'),dict(phase=phase,assigned=len(jobs),complete=True))
    run('core_fixed_training','course_successor_students.train_fixed',['core'],'CORE_FIXED_STUDENTS.json')
    collect('core')
    run('pre_fixed_training','course_successor_students.train_fixed',['pre'],'PRE_FIXED_STUDENTS.json')
    collect('acquisition')
    run('aggregation_proposals','course_successor_students.aggregation',['propose'],'AGGREGATION_PROPOSALS.json')
    collect('checks')
    run('aggregation_processing','course_successor_students.aggregation',['process'],'AGGREGATION_DATASET.json')
    run('post_fixed_training','course_successor_students.train_fixed',['post'],'POST_FIXED_STUDENTS.json')
    collect('pretest');collect('posttest')
    run('final_analysis','course_successor_students.results',[],'RESULTS_V2.json')
    print('COMPLETE registered core and matched one-round aggregation execution.',flush=True)


if __name__=='__main__':
    main();sys.stdout.flush();sys.stderr.flush();os._exit(0)
