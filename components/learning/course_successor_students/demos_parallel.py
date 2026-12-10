"""Two owned rendering slots for the already registered demonstration cases."""
import argparse
import os
import subprocess
import sys
from course_successor_learning.common import ROOT, read, write, sha
from .core_data import BASE
from .core_execute import configure
from .demos_v2 import register, execute


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=int, choices=[0, 1])
    parser.add_argument('--one')
    parser.add_argument('--runtime', choices=['start', 'stop'])
    args = parser.parse_args()
    command = [str(ROOT / '.venv/bin/python'), '-u', '-m', __package__ + '.demos_parallel']
    logs = BASE / 'logs'
    if args.worker is None:
        assert read(BASE / 'RESULTS_V2.json')['complete']
        sources = register()
        receipt = dict(source_sha256=sha(__file__), slots=[2, 3], sources=sources,
            selection_registration_sha256=sha(BASE / 'EXTENSION_DEMO_REGISTRATION.json'),
            scope='Rendering schedule only; all ten registered illustrations retained.')
        path = BASE / 'DEMO_PARALLEL_SCHEDULING.json'
        if path.exists():
            assert read(path) == receipt
        else:
            write(path, receipt)
        handles = []
        processes = []
        try:
            for worker in [0, 1]:
                log = (logs / ('demo_parallel_worker%d.log' % worker)).open('a')
                handles.append(log)
                processes.append(subprocess.Popen(command + ['--worker', str(worker)], cwd=ROOT,
                                                  stdout=log, stderr=subprocess.STDOUT))
            codes = [p.wait() for p in processes]
            assert all(code == 0 for code in codes), codes
        finally:
            for handle in handles:
                handle.close()
        assert all(read(BASE / 'runs' / ('demo_' + source) / 'DEMO_VERIFICATION.json')['repeat_pass'] for source in sources)
        print('COMPLETE ten registered native-camera demonstrations', flush=True)
        return
    runtime = configure(args.worker + 2)
    if args.runtime == 'stop':
        runtime.stop()
        return
    assert read(BASE / 'RESULTS_V2.json')['complete']
    if args.runtime == 'start':
        runtime.start()
        return
    if args.one:
        execute(args.one)
        return
    child = command + ['--worker', str(args.worker)]
    try:
        for index, source in enumerate(register()):
            if index % 2 != args.worker:
                continue
            if (BASE / 'runs' / ('demo_' + source) / 'DEMO_VERIFICATION.json').exists():
                continue
            with (logs / ('demo_capture_worker%d.log' % args.worker)).open('a') as log:
                for operation in ['stop', 'start']:
                    subprocess.run(child + ['--runtime', operation], stdout=log, stderr=subprocess.STDOUT, check=True)
                subprocess.run(child + ['--one', source], stdout=log, stderr=subprocess.STDOUT, check=True)
            print('CAPTURED', source, flush=True)
    finally:
        runtime.stop()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
