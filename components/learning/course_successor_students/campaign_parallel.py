"""Finish the same registered campaign with four disjoint physical workers."""
import os
import subprocess
import sys
from course_successor_learning.common import ROOT, read
from .core_data import BASE


def main():
    # Handoff is allowed only once the original collectors have completed.
    for phase in ['core', 'acquisition']:
        jobs = read(BASE / (phase.upper() + '_V2_JOBS.json'))
        assert all((BASE / 'runs' / j['tag'] / 'student_provenance.json').exists() for j in jobs)
    py = str(ROOT / '.venv-m07/bin/python')
    carla = str(ROOT / '.venv/bin/python')

    def run(label, module, args, done, physical=False):
        if (BASE / done).exists():
            return
        print(label, flush=True)
        with (BASE / 'logs' / (label + '.log')).open('a') as handle:
            subprocess.run([carla if physical else py, '-u', '-m', module] + args,
                           cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)
        assert (BASE / done).exists()

    for phase in ['core', 'acquisition']:
        run(phase + '_four_worker_close', 'course_successor_students.parallel_collect', [phase],
            phase.upper() + '_COLLECTION_COMPLETE.json', True)
    run('aggregation_proposals', 'course_successor_students.aggregation', ['propose'], 'AGGREGATION_PROPOSALS.json')
    run('checks_four_workers', 'course_successor_students.parallel_collect', ['checks'], 'CHECKS_COLLECTION_COMPLETE.json', True)
    run('aggregation_processing', 'course_successor_students.aggregation', ['process'], 'AGGREGATION_DATASET.json')
    run('post_fixed_training', 'course_successor_students.train_fixed', ['post'], 'POST_FIXED_STUDENTS.json')
    for phase in ['pretest', 'posttest']:
        run(phase + '_four_workers', 'course_successor_students.parallel_collect', [phase],
            phase.upper() + '_COLLECTION_COMPLETE.json', True)
    run('final_analysis', 'course_successor_students.results', [], 'RESULTS_V2.json')
    print('COMPLETE registered core and matched one-round aggregation execution.', flush=True)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
