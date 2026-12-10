"""Four disjoint scheduling shards around the unchanged frozen physical executor."""
import argparse
import os
import subprocess
import sys
from course_successor_learning.common import ROOT, read, write, sha
from .core_data import BASE
from .core_execute import configure, storage_gate
from .physical_v2 import assignments, execute, verify, PHASES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=PHASES)
    parser.add_argument('--worker', type=int, choices=range(4))
    parser.add_argument('--one')
    parser.add_argument('--runtime', choices=['start', 'stop'])
    args = parser.parse_args()
    command = [str(ROOT / '.venv/bin/python'), '-u', '-m', __package__ + '.parallel_collect', args.phase]
    logs = BASE / 'logs'
    if args.worker is None:
        jobs = assignments(args.phase)
        receipt = BASE / (args.phase.upper() + '_FOUR_WORKER_SCHEDULING.json')
        value = dict(source_sha256=sha(__file__), job_manifest_sha256=sha(BASE / (args.phase.upper() + '_V2_JOBS.json')),
                     workers=4, batch_size=6, ports=[29710, 29720, 29730, 29740],
                     scope='Disjoint batches; frozen jobs, execute function, checkpoints and qualification unchanged.')
        if receipt.exists():
            assert read(receipt) == value
        else:
            write(receipt, value)
        handles = []
        processes = []
        try:
            for worker in range(4):
                handle = (logs / ('%s_parallel_worker%d.log' % (args.phase, worker))).open('a')
                handles.append(handle)
                processes.append(subprocess.Popen(command + ['--worker', str(worker)], cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT))
            codes = [p.wait() for p in processes]
            assert all(code == 0 for code in codes), codes
        finally:
            for handle in handles:
                handle.close()
        assert all((BASE / 'runs' / j['tag'] / 'student_provenance.json').exists() for j in jobs)
        write(BASE / (args.phase.upper() + '_COLLECTION_COMPLETE.json'), dict(phase=args.phase, assigned=len(jobs), complete=True))
        return
    runtime = configure(args.worker)
    if args.runtime == 'stop':
        runtime.stop()
        return
    verify(args.phase)
    storage_gate()
    if args.runtime == 'start':
        runtime.start()
        return
    jobs = assignments(args.phase)
    if args.one:
        execute(next(j for j in jobs if j['tag'] == args.one))
        return
    child = command + ['--worker', str(args.worker)]
    try:
        for offset in range(0, len(jobs), 6):
            if (offset // 6) % 4 != args.worker:
                continue
            batch = jobs[offset:offset + 6]
            if all((BASE / 'runs' / j['tag'] / 'student_provenance.json').exists() for j in batch):
                continue
            with (logs / ('%s_parallel_runtime%d.log' % (args.phase, args.worker))).open('a') as handle:
                for operation in ['stop', 'start']:
                    subprocess.run(child + ['--runtime', operation], stdout=handle, stderr=subprocess.STDOUT, check=True)
            for job in batch:
                if (BASE / 'runs' / job['tag'] / 'student_provenance.json').exists():
                    continue
                with (logs / (job['tag'] + '.log')).open('a') as handle:
                    subprocess.run(child + ['--one', job['tag']], stdout=handle, stderr=subprocess.STDOUT, check=True)
                print('COMPLETE', job['tag'], flush=True)
    finally:
        runtime.stop()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
